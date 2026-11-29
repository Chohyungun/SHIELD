package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.contract.AdmissionOutcome
import org.nova508.ondevice.s1.contract.BlockedRecord
import org.nova508.ondevice.s1.contract.CState
import org.nova508.ondevice.s1.contract.CallEnvelope
import org.nova508.ondevice.s1.contract.ContextCell
import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.RequestBuilder
import org.nova508.ondevice.s1.contract.S1Pins
import org.nova508.ondevice.s1.contract.SnapshotDeriver
import org.nova508.ondevice.s1.explain.ArtifactFolder
import org.nova508.ondevice.s1.explain.ArtifactSink
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.KnowledgeAdapterPort
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.explain.RetrievalCapture
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.pipeline.Receipt
import org.nova508.ondevice.s1.pipeline.RecordSealer
import org.nova508.ondevice.s1.pipeline.RecordStore
import org.nova508.ondevice.s1.pipeline.TemplateFallback
import org.nova508.ondevice.s1.stub.SealedStubGenerator
import org.nova508.ondevice.s1.stub.StubSet
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

/** 요청 context 고르기(검증 규칙): stub 목록 프리셋(목록 바이트 그대로 → `context_sha256` 일치) 또는 직접 입력(기본 사례로 간다). */
sealed class ContextChoice {
    data class Preset(val presetId: String) : ContextChoice()
    data class Direct(val cells: Map<String, ContextCell>) : ContextChoice()
}

/** 분석 한 건의 입력. [storedBody] 는 큐에 저장된 본문 바이트(`event_bodies_v02` 꼴, delivery 없음) — snapshot 의 원천이다. */
class AnalysisInput(
    val eventId: String,
    val storedBody: ByteArray,
    val context: ContextChoice,
    val requestId: String,
    val parentRequestId: String? = null,
)

/** 실행 환경(Android 는 DB · 시계 · 기기 판별을, JVM 시험은 가짜를 넣는다). */
class PipelineEnv(
    val session: S1Session.Enabled,
    val store: RecordStore,
    /** 레코드 `created_at` · 영수증 시각(`YYYY-MM-DDTHH:MM:SS.ffffffZ`, [S1Clock.format]). */
    val clock: () -> String,
    /** `jvm_test` / `android_emulator` / `android_device` — 단계마다 갈리고 합산하지 않는다(미니스펙 §14). */
    val platform: String,
    val executionLocation: String,
    /** 영수증 사건 원천 표지([S1Pipeline.REPLAY_SOURCE] 등). */
    val eventSource: String?,
    val freeBytes: () -> Long,
    val cancel: CancelToken = CancelToken.NEVER,
)

/** 분석 결과(화면 · 세션 기록이 쓴다). */
sealed class AnalysisOutcome {
    abstract val requestId: String

    /** 레코드 없이 끝난 C 진단(공간 부족 · stub 선택 0/2+ · 봉투 신원 거부 · 저장 실패). 화면은 "설명 차단". */
    class Diagnostic(override val requestId: String, val code: String, val stage: String, val detail: String) : AnalysisOutcome()

    /** 레코드를 만들어 봉인을 시도했다. [saved] 는 readback 통과 영수증이 있을 때만 참이다. */
    class Recorded(
        override val requestId: String,
        val caseId: String?,
        val terminalState: String,
        val fallbackSignal: String,
        /** admission 거부(`admission_error`) 또는 시도의 첫 오류. 없으면 null. */
        val firstError: JObj?,
        val draft: JObj?,
        /** analyze 안에서 실제로 나온 조회 결과(근거 항목 표시용). 조회 전에 끝났으면 null. */
        val retrieval: JObj?,
        val fallback: TemplateFallback.Result?,
        val recordSha256: String,
        val saved: Boolean,
        val storageFailure: RecordSealer.ReadbackFailure? = null,
    ) : AnalysisOutcome()
}

/** 레코드 `created_at` 형식(레코드 v0.2 `_calendar`: ASCII, 마이크로초 6자리, `Z`). */
object S1Clock {
    private val FORMAT = DateTimeFormatter.ofPattern("uuuu-MM-dd'T'HH:mm:ss.SSSSSS'Z'").withZone(ZoneOffset.UTC)
    fun format(at: Instant): String = FORMAT.format(at)
}

/** 공간 가드(검증 규칙: 256 MiB, 제안값이며 측정에서 나온 수가 아니다). 부족하면 분석을 건너뛰고 검출 · 사건 저장은 계속한다. */
object SpaceGuard {
    const val MIN_FREE_BYTES = 256L * 1024 * 1024
    const val LOW_SPACE = "S1C_STORE_LOW_SPACE"
    fun allows(freeBytes: Long): Boolean = freeBytes >= MIN_FREE_BYTES
}

/** analyze 의 기록 묶음을 메모리에 받는다(L `AttemptJournal`: 요청 묶음 재사용 · 같은 이름 두 번 쓰기 금지). 봉인 때 blob 으로 옮긴다. */
class JournalSink : ArtifactSink {
    val folders = LinkedHashMap<String, LinkedHashMap<String, ByteArray>>()
    override fun begin(requestId: String): ArtifactFolder {
        check(requestId !in folders) { "folder exists: $requestId" }
        val f = LinkedHashMap<String, ByteArray>()
        folders[requestId] = f
        return ArtifactFolder { name, raw ->
            check(name !in f) { "file exists: $name" }
            f[name] = raw.copyOf()
        }
    }
}

/**
 * 사건 하나의 S1 분석(미니스펙 §10): 저장 본문 → snapshot → 요청(context 프리셋 · 직접) → stub 선택 → 봉투 → admission v0.2 →
 * analyze(조회 → prompt → 봉인 stub → strict) → 레코드 → 봉인(예약 → blob → 검사 → 한 트랜잭션) → readback 영수증 →
 * (`template_requested` 이면) C 서식 · fallback 영수증.
 * - 공간 가드 미달 · stub 0/2+ 매칭 · 봉투 신원(4 · 5 · 6단계) 거부는 레코드 없이 C 진단이다(검증 규칙 수정 2, L 설계 §2.5).
 * - snapshot 파생 실패와 그 밖의 admission 거부는 blocked 레코드(L 규칙표)를 봉인한다.
 * 판정은 모두 이식 함수가 한다. 이 함수는 순서와 연결만 맡는다.
 */
object S1Pipeline {
    /** 재생 검출기 사건의 영수증 표지(검증 규칙). */
    const val REPLAY_SOURCE = "[합성] 재생 검출기"
    const val TASK = "report"

    fun contextCells(stubs: StubSet, choice: ContextChoice): Map<String, ContextCell> = when (choice) {
        is ContextChoice.Direct -> choice.cells
        is ContextChoice.Preset -> {
            val preset = stubs.presets.firstOrNull { (it["preset_id"] as JStr).value == choice.presetId }
                ?: throw S1CFailure(PRESET_UNKNOWN, choice.presetId)
            val ctx = preset["request_context"] as JObj
            require(ctx.keys == RequestCheck.CONTEXT) { "preset context keys" }
            ctx.members.associate { (k, v) ->
                v as JObj
                k to ContextCell((v["value"] as? JStr)?.value, (v["origin"] as JStr).value)
            }
        }
    }

    const val PRESET_UNKNOWN = "S1C_CONTEXT_PRESET_UNKNOWN"

    fun run(input: AnalysisInput, env: PipelineEnv): AnalysisOutcome {
        val s = env.session
        val rid = input.requestId
        if (!SpaceGuard.allows(env.freeBytes())) return AnalysisOutcome.Diagnostic(rid, SpaceGuard.LOW_SPACE, "store", "free space under ${SpaceGuard.MIN_FREE_BYTES} bytes")
        val used = if (env.store.requestIdKnown(rid)) setOf(rid) else emptySet()
        // 조합(로더 · 코어 · 기록판)은 세션의 것 하나만 쓴다. 아래 어느 단계도 다른 조합으로 다시 부르지 않는다.
        val contract = s.contract
        val sealer = RecordSealer(env.store, env.clock, s.recordSchemas, contract.activeRecord, env.eventSource)
        val createdAt = env.clock()
        val state = CState(rid, input.parentRequestId, input.eventId, createdAt, env.platform, env.executionLocation, contract.validatorSha256)

        // 1. snapshot. 실패하면 봉투 전 blocked 레코드(세 Ref not_built).
        val snapshot = try {
            SnapshotDeriver.derive(input.storedBody, ClassMapArg.E01, S1Pins.CLASS_MAP_NAME)
        } catch (e: StrictFailure) {
            val blocked = BlockedRecord.build(state, input.storedBody, contract.pins(NO_CASE), ClassMapArg.E01, null, emptyMap(), used, s.callSchema,
                requestArtifactId = null, snapshotArtifactId = null, edition = contract.edition)
            return sealBlocked(rid, input, blocked, sealer, null)
        }
        // 2. 요청과 stub 선택. 0 · 2개 이상 매칭은 core 를 부르지 않고 레코드도 만들지 않는다.
        val request = RequestBuilder.build(
            requestId = rid, snapshotRaw = snapshot, task = TASK, question = s.stubs.question,
            context = contextCells(s.stubs, input.context),
            bundleManifestSha256 = S1Pins.BUNDLE_MANIFEST_SHA256, approvalPolicyRef = S1Pins.APPROVAL_POLICY_REF,
            generationConfigSha256 = S1Pins.POLICY_SHA256,
        )
        val selection = StubSet.select(s.stubs.doc, StubSet.plainRead(request))
        val caseId = selection.caseId ?: return AnalysisOutcome.Diagnostic(
            rid, if (selection.diagnostic == "ambiguous") S1C.STUB_CASE_AMBIGUOUS else S1C.STUB_CASE_NONE, "stub_selector", "stub case ${selection.diagnostic}",
        )
        // 3. 봉투와 admission v0.2.
        val pins = contract.pins(caseId)
        val call = CallEnvelope.build(rid, input.parentRequestId, input.storedBody, request, snapshot, pins)
        val artifacts = CallEnvelope.artifacts(input.storedBody, request, snapshot)
        when (val o = CallEnvelope.evaluate(call, artifacts, pins.asJson(), ClassMapArg.E01, used, s.callSchema, contract.edition)) {
            is AdmissionOutcome.Rejected -> {
                if (o.identity) return AnalysisOutcome.Diagnostic(rid, o.failure.code, o.failure.stage, "envelope identity step ${o.step}: ${o.failure.reason}")
                val blocked = BlockedRecord.build(state, input.storedBody, pins, ClassMapArg.E01, call, artifacts, used, s.callSchema,
                    requestArtifactId = CallEnvelope.artifactId("request"), snapshotArtifactId = CallEnvelope.artifactId("snapshot"), edition = contract.edition)
                return sealBlocked(rid, input, blocked, sealer, caseId)
            }
            is AdmissionOutcome.Accepted -> Unit
        }
        // 4. analyze(봉인 stub).
        val case = s.stubs.case(caseId)
        val raw = (case["raw_output"] as? JObj)?.let { s.raw[(it["path"] as JStr).value] }
        val capture = RetrievalCapture()
        val sink = JournalSink()
        val result = contract.analyze(
            rid, request, snapshot, s.policy, s.policySha256, sink, SealedStubGenerator(case, raw, capture), StubSet.counter(case),
            s.support, env.cancel, input.parentRequestId, capture,
        )
        val written = sink.folders[rid] ?: LinkedHashMap()
        // 5. 레코드 · 봉인 · readback.
        val a = LocalRecord.attemptRefs(rid, call, artifacts, written, result.attempt)
        val reasons = LocalRecord.REF_NAMES.filter { a.refs[it] == null }.associateWith { LocalRecord.NOT_PRODUCED }
        val record = LocalRecord.build(
            LocalRecord.Fields(
                requestId = rid, parentRequestId = input.parentRequestId, eventId = input.eventId, eventBody = a.eventBody,
                serverBodySha256 = null, createdAt = createdAt, platform = env.platform, executionLocation = env.executionLocation,
                validatorArtifactSha256 = contract.validatorSha256, pins = pins, terminalState = a.terminalState, admissionError = null,
                fallbackSignal = a.fallbackSignal, refs = a.refs, reasons = reasons,
            ),
            contract.edition,
        )
        val saved = when (val r = seal(rid, input, record, a.bytes, sealer)) {
            is Sealed.Failed -> return AnalysisOutcome.Diagnostic(rid, r.code, "store", r.detail)
            is Sealed.Done -> r
        }
        // 6. 서식 대체(L6): 시도는 바꾸지 않고 fallback 영수증에만 묶는다.
        val fallback = if (a.fallbackSignal == "template_requested" && saved.readbackPass) {
            val f = contract.template(
                result.attempt, request, snapshot, ClassMapArg.E01, written["RETRIEVAL.json"], s.policy, s.policySha256, s.support,
            )
            // 영수증을 쓰지 못하면 서식을 내보이지 않는다(서식은 영수증과 함께일 때만 화면에 나온다).
            if (fallbackReceipt(env, rid, f)) f else null
        } else {
            null
        }
        val errors = result.attempt["errors"] as org.nova508.ondevice.s1.json.JArr
        return AnalysisOutcome.Recorded(
            rid, caseId, a.terminalState, a.fallbackSignal, errors.items.firstOrNull() as JObj?,
            (result.attempt["draft"] as? JObj), capture.result, fallback, saved.recordSha256, saved.readbackPass, saved.failure,
        )
    }

    /** blocked 레코드의 fixture_pin case_id 자리(봉투 전 실패에는 선택된 사례가 없다). C 표지이며 L 사례 ID 가 아니다. */
    const val NO_CASE = "SYN-no-case-before-envelope"

    private fun sealBlocked(rid: String, input: AnalysisInput, b: BlockedRecord.Outcome, sealer: RecordSealer, caseId: String?): AnalysisOutcome = when (b) {
        is BlockedRecord.Outcome.NoRecord -> AnalysisOutcome.Diagnostic(rid, b.code, b.stage, "no record")
        is BlockedRecord.Outcome.Record -> {
            val r = org.nova508.ondevice.s1.explain.LJson.read(b.bytes) as JObj
            when (val saved = seal(rid, input, b.bytes, b.checkArtifacts, sealer)) {
                is Sealed.Failed -> AnalysisOutcome.Diagnostic(rid, saved.code, "store", saved.detail)
                is Sealed.Done -> AnalysisOutcome.Recorded(
                    rid, caseId, "blocked", "blocked", r["admission_error"] as? JObj, null, null, null, saved.recordSha256, saved.readbackPass, saved.failure,
                )
            }
        }
    }

    private sealed class Sealed {
        class Done(val recordSha256: String, val readbackPass: Boolean, val failure: RecordSealer.ReadbackFailure? = null) : Sealed()
        class Failed(val code: String, val detail: String) : Sealed()
    }

    /** 봉인 → readback. 저장 계열 실패(S1C_STORE_*)는 [Sealed.Failed]. 레코드 검사 실패(StrictFailure)는 C 결함이라 그대로 던진다. */
    private fun seal(rid: String, input: AnalysisInput, record: ByteArray, artifacts: Map<String, ByteArray>, sealer: RecordSealer): Sealed = try {
        when (val o = sealer.seal(rid, input.eventId, input.parentRequestId, createdAtOf(record), record, artifacts)) {
            is RecordSealer.Outcome.Saved -> Sealed.Done(o.recordSha256, true)
            is RecordSealer.Outcome.NotConfirmed -> Sealed.Done(Hex.sha256(record), false, o.failure)
        }
    } catch (e: S1CFailure) {
        Sealed.Failed(e.code, e.detail)
    }

    private fun createdAtOf(record: ByteArray): String =
        ((org.nova508.ondevice.s1.explain.LJson.read(record) as JObj)["created_at"] as JStr).value

    /** fallback 영수증: 서식 · 서식 VALIDATION · 검증에 쓴 조회 · 영수증 본문을 blob 으로 두고 영수증 행에 영수증 본문 sha 를 적는다. */
    private fun fallbackReceipt(env: PipelineEnv, rid: String, f: TemplateFallback.Result): Boolean = try {
        for (b in listOf(f.templateBytes, f.validationBytes, f.retrievalBytes, f.receiptBytes)) {
            if (env.store.putBlob(b) != Hex.sha256(b)) throw S1CFailure(S1C.STORE_PERSIST, "fallback blob sha mismatch")
        }
        val seq = (env.store.receipts(rid).maxOfOrNull { it.sequence } ?: 0) + 1
        env.store.appendReceipt(
            Receipt(
                rid, seq, "fallback", if (f.valid) "pass" else "fail", "fallback_receipt", Hex.sha256(f.receiptBytes), f.receiptBytes.size.toLong(),
                null, (f.firstError?.get("code") as? JStr)?.value, env.clock(), env.eventSource,
                listOf(f.validationBytes, f.templateBytes, f.retrievalBytes).associate { Hex.sha256(it) to it.size.toLong() },
            ),
        )
        true
    } catch (e: Exception) {
        false
    }

    /** 화면 근거 표: 조회 항목(handle · entry_id · kind · applicability). */
    fun evidenceRows(retrieval: JObj?): List<Map<String, String>> {
        val items = (retrieval?.get("items") as? org.nova508.ondevice.s1.json.JArr)?.items ?: return emptyList()
        return items.map { e ->
            e as JObj
            listOf("handle", "entry_id", "kind", "applicability").associateWith { k -> text(e[k]) }
        }
    }

    private fun text(v: JsonValue?): String = when (v) {
        null, is JNull -> "-"
        is JStr -> v.value
        else -> KnowledgeAdapterPort.encoded(v).toString(Charsets.UTF_8)
    }
}

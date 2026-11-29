package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.contract.RecordSchemas
import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.ContextCell
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.pipeline.Receipt
import org.nova508.ondevice.s1.pipeline.RecordStore

/**
 * 분석 화면 한 건의 표시 상태(검증 규칙, 미니스펙 §11). Android `AnalysisActivity` 는 이 값을 그리기만 한다.
 * 화면 문자열은 사건 · 레코드 바이트에 들어가지 않는다. 배지는 catalog 문장에 끼워 넣지 않는 별도 UI 요소다.
 */
data class ScreenState(
    /** 상단 고정 표지. 지우거나 접을 수 없다. */
    val badge: String,
    val explanation: String,
    val code: String?,
    val stage: String?,
    /** "저장 완료" 는 readback 통과 영수증이 있을 때만이다. */
    val storage: String,
    /** E01 고정 문구(원인 미상 · 조치 보류) — 설명이 보일 때만. */
    val e01Note: String?,
    /** 재생 검출기 표지와 precision 주석(재생 사건일 때). */
    val detectorNote: String?,
)

object Screen {
    const val BADGE = "[합성 · synthetic_stub]"

    const val DONE = "설명 완료"
    const val TEMPLATE = "서식 대체"
    const val BLOCKED = "설명 차단"
    const val FAILED_HOLD = "합성 설명 검증 실패 · 보류"
    const val CANCELLED = "취소됨"
    const val DEFERRED = "보류(defer)"

    const val SAVED = "저장 완료"
    const val SAVING = "저장 중"
    const val UNCONFIRMED = "저장 확인 불가"
    const val NOT_STORED = "레코드 없음"

    const val E01_NOTE = "원인 미상 · 조치 보류"
    const val REPLAY_NOTE = "${S1Pipeline.REPLAY_SOURCE} — 사건 model.precision 'fp32' 는 enum 을 채우는 값이며 의미가 없다(모델 없음)"

    /** 저장 표시: 영수증만 본다(분석 결과의 플래그를 믿지 않는다). */
    fun storage(receipts: List<Receipt>): String {
        val latest = receipts.filter { it.operation == "readback" }.maxByOrNull { it.sequence }
        return when {
        latest?.result == "pass" -> SAVED
        latest != null -> UNCONFIRMED
        receipts.any { it.operation == "persist" } -> SAVING
        else -> SAVING
        }
    }

    /** 설명 상태 분류(라이브 결과 · 저장 레코드 공통). 서식은 fallback 영수증이 통과이고 서식 검증이 유효일 때만이다. */
    fun explanation(signal: String, terminal: String, hasDraft: Boolean, templateValid: Boolean): String = when {
        signal == "blocked" -> BLOCKED
        signal == "none" && terminal == "completed" && hasDraft -> DONE
        signal == "template_requested" && templateValid -> TEMPLATE
        signal == "defer" && terminal == "cancelled" -> CANCELLED
        signal == "defer" -> DEFERRED
        else -> FAILED_HOLD
    }

    private fun state(explanation: String, error: JObj?, receipts: List<Receipt>, replay: Boolean): ScreenState {
        val shown = explanation == DONE || explanation == TEMPLATE
        return ScreenState(
            BADGE, explanation,
            if (explanation == DONE) null else (error?.get("code") as? JStr)?.value,
            if (explanation == DONE) null else (error?.get("stage") as? JStr)?.value,
            storage(receipts), if (shown) E01_NOTE else null, if (replay) REPLAY_NOTE else null,
        )
    }

    fun of(outcome: AnalysisOutcome, receipts: List<Receipt>, replay: Boolean): ScreenState {
        if (outcome is AnalysisOutcome.Diagnostic) {
            return ScreenState(BADGE, BLOCKED, outcome.code, outcome.stage, NOT_STORED, null, if (replay) REPLAY_NOTE else null)
        }
        outcome as AnalysisOutcome.Recorded
        val fallbackPass = receipts.any { it.operation == "fallback" && it.result == "pass" }
        val e = explanation(outcome.fallbackSignal, outcome.terminalState, outcome.draft != null, fallbackPass && outcome.fallback?.valid == true)
        val displayed = state(e, outcome.firstError, receipts, replay)
        return outcome.storageFailure?.let { displayed.copy(storage = UNCONFIRMED, code = it.code, stage = "store") } ?: displayed
    }

    /** 설명 문장(섹션 · 본문 · 근거 · 한계 코드). 서식 대체면 서식 초안을 쓴다. */
    fun statements(outcome: AnalysisOutcome.Recorded): List<Map<String, String>> {
        val draft = outcome.draft ?: outcome.fallback?.takeIf { it.valid }?.draft ?: return emptyList()
        return statementRows(draft, null)
    }

    /**
     * 문장 행. 검증된 초안(`evidence_refs` · `limitations`)과 저장된 서식 raw(`evidence_handles` · `limitation_codes`, handle 은
     * [retrieval] 항목의 entry_id/kind 로 푼다) 둘 다 받는다. 화면 문자열은 레코드 바이트에 들어가지 않는다.
     */
    fun statementRows(doc: JObj, retrieval: JObj?): List<Map<String, String>> {
        val list = doc["statements"] as? JArr ?: return emptyList()
        val byHandle = (retrieval?.get("items") as? JArr)?.items?.associate { e ->
            e as JObj
            ((e["handle"] as? JStr)?.value ?: "-") to listOf("entry_id", "kind").joinToString("/") { k -> (e[k] as? JStr)?.value ?: "-" }
        } ?: emptyMap()
        fun strs(v: Any?) = (v as? JArr)?.items?.map { (it as? JStr)?.value ?: "-" }
        return list.items.map { s ->
            s as JObj
            val evidence = (s["evidence_refs"] as? JArr)?.items?.map { e ->
                e as JObj
                listOf("entry_id", "kind", "relation").joinToString("/") { k -> (e[k] as? JStr)?.value ?: "-" }
            } ?: strs(s["evidence_handles"])?.map { h -> "$h=" + (byHandle[h] ?: "-") } ?: emptyList()
            mapOf(
                "section" to ((s["section"] as? JStr)?.value ?: "-"),
                "text" to ((s["text"] as? JStr)?.value ?: "-"),
                "evidence" to evidence.joinToString(", "),
                "limitations" to (strs(s["limitations"]) ?: strs(s["limitation_codes"]) ?: emptyList()).joinToString(","),
            )
        }
    }

    /** 저장된 시도 하나의 상세(재조회 화면). 레코드 · blob · 영수증만 읽는다(분석을 다시 돌리지 않는다). */
    class StoredView(
        val state: ScreenState,
        val statements: List<Map<String, String>>,
        val evidence: List<Map<String, String>>,
        /** 레코드 필드 · Ref 해시(이름, 값). */
        val fields: List<Pair<String, String>>,
    )

    fun stored(record: ByteArray, receipts: List<Receipt>, readBlob: (String) -> ByteArray?, replay: Boolean, schemas: RecordSchemas? = null): StoredView {
        val verified = StoredVerification.inspect(record, receipts, readBlob, schemas)
        return fromVerified(verified, receipts, replay)
    }

    private fun fromVerified(verified: StoredVerification.Snapshot, receipts: List<Receipt>, replay: Boolean): StoredView {
        if (verified.issues.isNotEmpty()) return verificationFailure(verified.issues, replay)
        return try { renderStored(verified.record, receipts, verified::read, replay) }
        catch (e: Exception) { verificationFailure(listOf(StoredVerification.Issue("render", "invalid verified display data: ${e.javaClass.simpleName}")), replay) }
    }

    class Opened(val view: StoredView, val receipts: List<Receipt>)

    /** 상세 진입의 현재 검증과 영수증 쓰기. 예외가 나도 봉인 레코드는 지우거나 고치지 않는다. */
    fun open(store: RecordStore, requestId: String, replay: Boolean, clock: () -> String): Opened = open(store, requestId, replay, null, clock)

    /** [schemas] 가 있으면 읽은 사본에 그 판의 계약 검사까지 한다(없으면 바이트 대조와 판 판별까지). */
    fun open(store: RecordStore, requestId: String, replay: Boolean, schemas: RecordSchemas?, clock: () -> String): Opened {
        val issues = ArrayList<StoredVerification.Issue>()
        val receipts = try { store.receipts(requestId) } catch (e: Exception) {
            issues += StoredVerification.Issue("receipts", "read ${e.javaClass.simpleName}"); emptyList()
        }
        val record = try { store.readRecord(requestId) } catch (e: Exception) {
            issues += StoredVerification.Issue("record", "readRecord ${e.javaClass.simpleName}"); null
        }
        if (record == null && issues.none { it.ref == "record" }) issues += StoredVerification.Issue("record", "missing record")
        val verified = record?.let { StoredVerification.inspect(it, receipts, store::readBlob, schemas) }
        issues += verified?.issues.orEmpty()
        val persist = receipts.filter { it.operation == "persist" && it.result == "pass" }.maxByOrNull { it.sequence }
        val first = issues.firstOrNull()
        val current = Receipt(requestId, (receipts.maxOfOrNull { it.sequence } ?: 0) + 1, "readback", if (first == null) "pass" else "fail",
            requestId, persist?.artifactSha256, persist?.artifactSize, first?.ref, if (first == null) null else "S1C_STORE_READBACK", clock(), if (replay) S1Pipeline.REPLAY_SOURCE else null)
        var written = false
        if (issues.none { it.ref == "receipts" }) try { store.appendReceipt(current); written = true }
        catch (e: Exception) { issues += StoredVerification.Issue("readback_receipt", "appendReceipt ${e.javaClass.simpleName}") }
        val history = if (written) receipts + current else receipts
        val view = if (issues.isNotEmpty()) verificationFailure(issues, replay) else fromVerified(requireNotNull(verified), history, replay)
        return Opened(view, history)
    }

    fun verificationFailure(issues: List<StoredVerification.Issue>, replay: Boolean): StoredView = StoredView(
        ScreenState(BADGE, FAILED_HOLD, "S1C_STORE_READBACK", "store", UNCONFIRMED, null, if (replay) REPLAY_NOTE else null),
        emptyList(), emptyList(), listOf("verification.current" to "fail") + issues.flatMap { listOf("verification.ref" to it.ref, "verification.reason" to it.reason) },
    )

    private fun renderStored(record: ByteArray, receipts: List<Receipt>, readBlob: (String) -> ByteArray?, replay: Boolean): StoredView {
        val r = LJson.read(record) as JObj
        fun str(o: JObj?, k: String) = (o?.get(k) as? JStr)?.value
        fun blob(sha: String?): JObj? = sha?.let(readBlob)?.let { runCatching { LJson.read(it) }.getOrNull() } as? JObj
        fun ref(name: String) = str(r[name] as? JObj, "sha256")
        val signal = str(r, "fallback_signal") ?: "-"
        val terminal = str(r, "terminal_state") ?: "-"
        // 생성 전제조건 실패 · 취소는 strict 전이라 VALIDATION이 없다. 첫 오류는 ATTEMPT에 남는다.
        val attempt = blob(ref("attempt"))
        val error = r["admission_error"] as? JObj ?: ((attempt?.get("errors") as? JArr)?.items?.firstOrNull() as? JObj)
        val draft = blob(ref("draft"))
        var retrieval = blob(ref("retrieval"))
        // 서식: 마지막 fallback 영수증 → 영수증 본문 → 서식 VALIDATION → 서식 raw · 검증에 쓴 조회.
        var template: JObj? = null
        var templateValid = false
        val fb = receipts.filter { it.operation == "fallback" }.maxByOrNull { it.sequence }
        if (signal == "template_requested" && fb != null && fb.result == "pass") {
            val body = blob(fb.artifactSha256)
            val tv = blob(str(body, "validation_sha256"))
            templateValid = (body?.get("valid") as? JBool)?.value == true && (tv?.get("valid") as? JBool)?.value == true
            if (templateValid) {
                template = blob(str(tv, "raw_output_sha256"))
                blob(str(tv, "retrieval_result_sha256"))?.let { retrieval = it }
            }
        }
        val e = explanation(signal, terminal, draft != null, templateValid && template != null)
        val statements = when (e) {
            DONE -> statementRows(draft!!, retrieval)
            TEMPLATE -> statementRows(template!!, retrieval)
            else -> emptyList()
        }
        val fields = ArrayList<Pair<String, String>>()
        fields += "verification.current" to "pass"
        for (k in listOf("request_id", "parent_request_id", "event_id", "created_at", "platform", "execution_location", "generator_mode", "terminal_state", "fallback_signal")) {
            fields += k to (str(r, k) ?: "null")
        }
        fields += "fixture_pin.case_id" to (str(r["fixture_pin"] as? JObj, "case_id") ?: "null")
        fields += "event_body" to (str(r["event_body"] as? JObj, "sha256") ?: "null")
        val snapshot = blob(ref("snapshot"))
        for (k in listOf("observations", "hold")) snapshot?.get(k)?.let {
            fields += "snapshot.$k" to org.nova508.ondevice.s1.json.CanonicalWriter.bytes(it, org.nova508.ondevice.s1.json.CanonicalWriter.Numbers.LEXEME).toString(Charsets.UTF_8)
        }
        for (k in LocalRecord.REF_NAMES) fields += k to (ref(k) ?: ("null · " + (str(r, "${k}_reason") ?: "-")))
        return StoredView(state(e, error, receipts, replay), statements, S1Pipeline.evidenceRows(retrieval), fields)
    }

    /** 직접 입력 칸 → context(빈 칸은 unknown, 값이 있으면 origin human — 언어모델 계약 규칙). 키는 계약의 6개 그대로. */
    fun directContext(typed: Map<String, String>): ContextChoice.Direct {
        require(typed.keys == RequestCheck.CONTEXT) { "context keys" }
        return ContextChoice.Direct(typed.mapValues { (_, v) -> v.trim().let { if (it.isEmpty()) ContextCell.UNKNOWN else ContextCell(it, "human") } })
    }
}

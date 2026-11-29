package org.nova508.ondevice.s1.app

import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.contract.ContractSchema
import org.nova508.ondevice.s1.contract.PhoneContract
import org.nova508.ondevice.s1.contract.RecordSchemas
import org.nova508.ondevice.s1.contract.S1Pins
import org.nova508.ondevice.s1.core_r2.KnowledgeAdapterR2
import org.nova508.ondevice.s1.core_r2.LoaderIdentityR2
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.KnowledgeAdapterPort
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.StrictJsonReader
import org.nova508.ondevice.s1.knowledge.BundlePins
import org.nova508.ondevice.s1.knowledge.BundleSource
import org.nova508.ondevice.s1.knowledge.KnowledgeError
import org.nova508.ondevice.s1.knowledge.KnowledgeV1
import org.nova508.ondevice.s1.stub.StubApp
import org.nova508.ondevice.s1.stub.StubSet

/** 세션 시작 검사 한 행. [result] 는 pass · fail · not_run. 실패 행만 code · stage · detail 이 있다. */
data class CheckRow(val id: String, val what: String, val result: String, val code: String?, val stage: String?, val detail: String?)

/** 세션 시작 검사 결과(미니스펙 §3-1 7). 실패하면 설명만 끈다 — 검출 · 사건 저장은 계속한다(R4). */
sealed class S1Session {
    abstract val rows: List<CheckRow>

    class Enabled(
        /** 이 세션의 로더 · 코어 · 기록판 조합(세션 동안 불변). */
        val contract: ActiveContract,
        val stubs: StubSet,
        /** 봉인 raw(`raw/<sha256>.bin`), 목록 검사가 sha · 크기를 이미 봤다. */
        val raw: Map<String, ByteArray>,
        val policy: ByteArray,
        val support: Set<SupportBinding>,
        val callSchema: ContractSchema,
        val recordSchema: ContractSchema,
        /** 레코드 v0.3 schema. 어느 조합의 세션이든 저장된 두 판을 읽을 수 있게 함께 둔다. */
        val recordSchemaV03: ContractSchema,
        /** 읽은 assets 합계 바이트(header `s1` 블록). */
        val assetBytes: Long,
        override val rows: List<CheckRow>,
    ) : S1Session() {
        val policySha256: String get() = S1Pins.POLICY_SHA256
        val recordSchemas: RecordSchemas get() = RecordSchemas(recordSchema, recordSchemaV03, callSchema)
    }

    class Disabled(val code: String, val stage: String, val detail: String, override val rows: List<CheckRow>) : S1Session()
}

/**
 * 세션 시작 검사(검증 규칙): assets 상한 → 계약 schema 사본 sha → D 묶음 적재(검토 판정 §1 의 묶음 pin) → L 어댑터 →
 * 맵 pin(맵 파일 sha · D manifest · 앱 상수 · 어댑터 맵) → L pin(L 단계 B 게이트 표) → stub 목록 검사(schema · 분할, stage `stub_set`).
 * 첫 실패에서 멈추고 나머지 행은 not_run 이다. 세션 안에서 다시 시도하지 않는다(미니스펙 §3-4) — 다음 세션이 처음부터 다시 본다.
 * 판정 코드는 정본 이식 함수가 낸 그대로(D `K_*`, 언어모델 계약 코드)이고, C 가드 · pin 은 C 진단(`S1C_*`)이다.
 */
object S1SessionCheck {
    const val CLASS_MAP_PIN = "S1C_CLASS_MAP_PIN"
    const val L_PIN = "S1C_L_PIN"

    /** 행 순서(보고 · header 표 고정). */
    val STEPS = listOf(
        "assets.knowledge" to "지식 모듈 앱 묶음 6파일 읽기(파일당 32 KiB · 합계 64 KiB)",
        "assets.llm" to "언어모델 앱 assets 31파일 읽기(파일당 128 KiB · 합계 256 KiB)",
        "assets.contracts" to "계약 schema 4개 읽기",
        "assets.class_map" to "맵 파일 읽기",
        "contracts.pin" to "계약 schema 사본 sha = 앱 상수",
        "knowledge.bundle" to "D 묶음 적재(manifest pin · 정책 · purpose · synthetic 허용)",
        "knowledge.adapter" to "L 지식 어댑터 from_validated",
        "class_map.pin" to "맵 파일 sha = 앱 상수 = D manifest class_map = 어댑터 맵",
        "l.pin" to "언어모델 앱 assets sha · app_constants pin = L 단계 B 게이트 표",
        "stub_set" to "stub 목록 schema · 프리셋 · 사례 분할 · raw sha",
    )

    /** 2단계 조합의 행: 로더 profile pin 읽기가 하나 더 있다. 나머지 행 이름 · 순서는 같다. */
    val STEPS_R2 = STEPS.flatMap { row ->
        if (row.first == "assets.class_map") listOf(row, "assets.profiles" to "D 로더 profile pin 읽기") else listOf(row)
    }

    fun steps(choice: ContractChoice) = if (choice == ContractChoice.R2) STEPS_R2 else STEPS

    const val LOADER_PIN = "S1C_LOADER_PIN"

    private class Stop(val code: String, val stage: String, val detail: String) : RuntimeException(detail)

    private fun pinFail(code: String, stage: String, detail: String): Nothing = throw Stop(code, stage, detail)

    /** 판정 · 진단 예외를 (code, stage, detail) 로. 그 밖의 예외는 C 진단 `S1C_SESSION_CHECK`(예상 밖 결함). */
    private fun stopOf(e: Throwable, defaultStage: String): Stop = when (e) {
        is Stop -> e
        is S1CFailure -> Stop(e.code, defaultStage, e.detail)
        is KnowledgeError -> Stop(e.code, "knowledge", e.detail)
        is StrictFailure -> Stop(e.code, e.stage, e.reason)
        else -> Stop("S1C_SESSION_CHECK", defaultStage, e.javaClass.simpleName)
    }

    /**
     * [choice] 는 세션 시작 때 한 번 정한다. 검사가 실패하면 세션을 끄고, 다른 조합으로 다시 시도하지 않는다.
     */
    fun run(source: AssetSource, choice: ContractChoice = ActiveContract.DEFAULT): S1Session {
        val rows = ArrayList<CheckRow>()
        val values = HashMap<String, Any>()
        var stopped: Stop? = null
        for ((id, what) in steps(choice)) {
            if (stopped != null) {
                rows += CheckRow(id, what, "not_run", null, null, null)
                continue
            }
            try {
                step(id, source, values, choice)
                rows += CheckRow(id, what, "pass", null, null, null)
            } catch (e: Throwable) {
                if (e is VirtualMachineError && e !is OutOfMemoryError) throw e
                val s = stopOf(e, id.substringBefore('.'))
                stopped = s
                rows += CheckRow(id, what, "fail", s.code, s.stage, s.detail)
            }
        }
        stopped?.let { return S1Session.Disabled(it.code, it.stage, it.detail, rows) }
        @Suppress("UNCHECKED_CAST")
        val groups = steps(choice).map { it.first }.filter { it.startsWith("assets.") }.map { values.getValue(it) as Map<String, ByteArray> }
        @Suppress("UNCHECKED_CAST")
        return S1Session.Enabled(
            contract = values.getValue("contract") as ActiveContract,
            stubs = values.getValue("stubs") as StubSet,
            raw = (values.getValue("assets.llm") as Map<String, ByteArray>).filterKeys { it.startsWith("raw/") },
            policy = (values.getValue("assets.llm") as Map<String, ByteArray>).getValue(S1Assets.POLICY),
            support = values.getValue("support") as Set<SupportBinding>,
            callSchema = values.getValue("callSchema") as ContractSchema,
            recordSchema = values.getValue("recordSchema") as ContractSchema,
            recordSchemaV03 = values.getValue("recordSchemaV03") as ContractSchema,
            assetBytes = groups.sumOf { g -> g.values.sumOf { it.size.toLong() } },
            rows = rows,
        )
    }

    @Suppress("UNCHECKED_CAST")
    private fun step(id: String, source: AssetSource, v: HashMap<String, Any>, choice: ContractChoice) {
        fun group(key: String) = v.getValue(key) as Map<String, ByteArray>
        when (id) {
            "assets.knowledge" -> v[id] = S1Assets.readGroup(source, S1Assets.KNOWLEDGE)
            "assets.llm" -> v[id] = S1Assets.readGroup(source, S1Assets.LLM)
            "assets.contracts" -> v[id] = S1Assets.readGroup(source, S1Assets.CONTRACTS)
            "assets.class_map" -> v[id] = S1Assets.readGroup(source, S1Assets.CLASS_MAP)
            "assets.profiles" -> v[id] = S1Assets.readGroup(source, S1Assets.PROFILES)
            "contracts.pin" -> {
                val c = group("assets.contracts")
                fun schema(name: String, file: String) =
                    ContractSchema.load(name, c[file] ?: pinFail("S1C_COPY_INTEGRITY", "contracts", "$file missing"))
                v["callSchema"] = schema("phone_call", S1Assets.CALL_SCHEMA)
                v["recordSchema"] = schema("analysis_local_record", S1Assets.RECORD_SCHEMA)
                v["recordSchemaV03"] = schema("analysis_local_record_v03", S1Assets.RECORD_SCHEMA_V03)
                v["stubSchema"] = schema("stub_set", S1Assets.STUB_SET_SCHEMA)
            }
            "knowledge.bundle" -> {
                val bundle = MapBundleSource(group("assets.knowledge"))
                val pins = BundlePins(S1Pins.BUNDLE_MANIFEST_SHA256, S1Pins.APPROVAL_POLICY_REF, S1Pins.PURPOSE, true)
                when (choice) {
                    ContractChoice.LEGACY -> v["kb"] = KnowledgeV1.load(bundle, pins)
                    ContractChoice.R2 -> {
                        // 로더 v2 는 앱 상수의 profile pin · 배포 커밋으로만 연다. pin 이 맞지 않으면 묶음을 읽지 않는다.
                        val pin = group("assets.profiles")[S1Assets.LOADER_PROFILE_PIN] ?: pinFail(LOADER_PIN, "knowledge", "loader profile pin missing")
                        val loader = LoaderIdentityR2(pin, S1Pins.LOADER_PROFILE_PIN_SHA256, S1Pins.LOADER_RELEASE_COMMIT)
                        v["loader"] = loader
                        v["kb"] = loader.load(bundle, pins)
                    }
                }
            }
            "knowledge.adapter" -> {
                val kb = v.getValue("kb") as KnowledgeV1
                v["contract"] = when (choice) {
                    ContractChoice.LEGACY -> ActiveContract.Legacy(
                        KnowledgeAdapterPort.fromValidated(kb, S1Pins.BUNDLE_MANIFEST_SHA256, S1Pins.APPROVAL_POLICY_REF),
                    )
                    ContractChoice.R2 -> ActiveContract.R2(
                        KnowledgeAdapterR2.fromValidated(kb, S1Pins.BUNDLE_MANIFEST_SHA256, S1Pins.APPROVAL_POLICY_REF, v.getValue("loader") as LoaderIdentityR2),
                    )
                }
            }
            "class_map.pin" -> {
                val file = group("assets.class_map")[S1Assets.CLASS_MAP_FILE] ?: pinFail(CLASS_MAP_PIN, "class_map", "map file missing")
                val app = ClassMaps.E01_SCRATCH_NC1_V1
                if (Hex.sha256(file) != S1Pins.CLASS_MAP_FILE_SHA256) pinFail(CLASS_MAP_PIN, "class_map", "map file sha differs from the pin")
                if (app.fileSha256 != S1Pins.CLASS_MAP_FILE_SHA256 || app.version != S1Pins.CLASS_MAP_NAME) {
                    pinFail(CLASS_MAP_PIN, "class_map", "app map constant differs from the pin")
                }
                val manifest = (v.getValue("kb") as KnowledgeV1).manifest["class_map"] as? JObj
                    ?: pinFail(CLASS_MAP_PIN, "class_map", "bundle manifest has no class_map")
                if (!PhoneContract.equal(JObj(manifest.members.filter { it.first in setOf("name", "file_sha256") }), S1Pins.classMapPin)) {
                    pinFail(CLASS_MAP_PIN, "class_map", "bundle manifest class_map differs from the pin")
                }
                val contract = v.getValue("contract") as ActiveContract
                if (contract.classMap().entries != ClassMapArg.E01.entries ||
                    app.categoryIds.withIndex().associate { (i, c) -> i.toBigInteger() to c.toBigInteger() } != ClassMapArg.E01.entries
                ) {
                    pinFail(CLASS_MAP_PIN, "class_map", "index → category rows differ")
                }
            }
            "l.pin" -> {
                val l = group("assets.llm")
                fun file(name: String) = l[name] ?: pinFail(L_PIN, "l_pin", "$name missing")
                val contract = v.getValue("contract") as ActiveContract
                val constantsSha = if (choice == ContractChoice.R2) S1Pins.APP_CONSTANTS_SHA256_R2 else S1Pins.APP_CONSTANTS_SHA256
                for ((name, want) in listOf(
                    S1Assets.STUB_SET to S1Pins.STUB_SET_SHA256, S1Assets.APP_CONSTANTS to constantsSha,
                    S1Assets.POLICY to S1Pins.POLICY_SHA256, S1Assets.SUPPORT to S1Pins.SUPPORT_LEDGER_SHA256,
                )) {
                    if (Hex.sha256(file(name)) != want) pinFail(L_PIN, "l_pin", "$name sha differs from the gate table")
                }
                val support = (StrictJsonReader.read(file(S1Assets.SUPPORT)) as JArr).items.map { r ->
                    val t = (r as JArr).items.map { (it as JStr).value }
                    if (t.size != 5) pinFail(L_PIN, "l_pin", "support row width")
                    SupportBinding(t[0], t[1], t[2], t[3], t[4])
                }.toSet()
                if (contract.supportLedgerSha256(support) != S1Pins.SUPPORT_LEDGER_SHA256) {
                    pinFail(L_PIN, "l_pin", "support ledger hash differs from generation_pin")
                }
                v["support"] = support
                val constants = StrictJsonReader.read(file(S1Assets.APP_CONSTANTS)) as JObj
                val pins = constants["pins"] as? JObj ?: pinFail(L_PIN, "l_pin", "app_constants has no pins")
                val fixture = pins["fixture_pin"] as? JObj ?: pinFail(L_PIN, "l_pin", "no fixture_pin")
                val ok = PhoneContract.equal(pins["bundle_pin"], S1Pins.bundlePin) &&
                    PhoneContract.equal(pins["class_map_pin"], S1Pins.classMapPin) &&
                    PhoneContract.equal(pins["generation_pin"], S1Pins.generationPin) &&
                    PhoneContract.equal(pins["retrieval_pin"], S1Pins.retrievalPin(contract.retrievalConfigSha256)) &&
                    fixture.keys == setOf("manifest_sha256", "case_id") && fixture["case_id"] is JNull &&
                    (fixture["manifest_sha256"] as? JStr)?.value == S1Pins.STUB_SET_SHA256 &&
                    (constants["stub_set_sha256"] as? JStr)?.value == S1Pins.STUB_SET_SHA256 &&
                    (constants["profile"] as? JStr)?.value == S1Pins.STUB_PROFILE &&
                    PhoneContract.equal(constants["class_map_pin"], S1Pins.classMapPin)
                if (!ok) pinFail(L_PIN, "l_pin", "app_constants differs from the gate table")
                // retrieval_pin.config_sha256 = 이 어댑터의 조회 설정 해시(설정은 맵에만 따른다 — 빈 조회 한 번으로 얻는다).
                if (contract.probeRetrievalConfigSha256(PROBE_REQUEST_ID) != contract.retrievalConfigSha256) {
                    pinFail(L_PIN, "l_pin", "retrieval config hash differs from retrieval_pin")
                }
            }
            "stub_set" -> {
                val l = group("assets.llm")
                val raw = l.filterKeys { it.startsWith("raw/") }
                v["stubs"] = StubSet.check(
                    l.getValue(S1Assets.STUB_SET), raw, StubApp(S1Pins.STUB_SET_SHA256, S1Pins.STUB_PROFILE, S1Pins.classMapPin),
                    v.getValue("stubSchema") as ContractSchema,
                )
            }
            else -> error("unknown step $id")
        }
    }

    /** 조회 설정 해시를 얻는 빈 조회의 요청 ID(저장 · 전송하지 않는다). */
    const val PROBE_REQUEST_ID = "00000000-0000-4000-8000-000000000000"
}

/** assets 에서 읽은 바이트 위의 D 묶음 원천. APK assets 에는 심볼릭 링크가 없다(미니스펙 §3-2 1행). */
class MapBundleSource(private val files: Map<String, ByteArray>) : BundleSource {
    override fun hasSymlinkInPath() = false
    override fun isDirectory() = true
    override fun names(): Set<String> = files.keys
    override fun isRegularFile(name: String) = name in files
    override fun read(name: String): ByteArray = files.getValue(name)
}

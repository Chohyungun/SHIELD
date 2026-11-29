package org.nova508.ondevice.s1.stub

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.contract.ContractSchema
import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.PhoneContract
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.explain.ExplanationGenerator
import org.nova508.ondevice.s1.explain.GeneratorOutcome
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.TokenCounter
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue

/** 앱 상수(L `app_constants.json` 의 `stub_set_sha256` · `profile` · `class_map_pin`). assets 밖에서 들어온 값은 받지 않는다. */
class StubApp(val stubSetSha256: String, val profile: String, val classMapPin: JObj)

/**
 * 언어모델 앱 stub 목록 `nova508.llm.s1-stub-set.v0.1`(언어모델 5a4f1ae `llm/s1_phone_stub.py`, L 설계 §4 L1). 합성 전용 — 생성기는 봉인 raw
 * 를 돌려주거나 전제조건 실패를 낸다. 봉인 raw 를 조회 결과에 맞게 고쳐 쓰지 않고 모델을 부르지 않는다.
 *
 * [check] 는 세션 시작 검사(첫 실패만, stage `stub_set`)다: 목록 sha = 앱 상수 → 읽기 v1 → 정규 바이트 → 판본 → schema →
 * profile · 맵 pin = 앱 → 프리셋(6키 · context sha · 중복) → 사례(ID 중복 · guard 의 profile · 맵 pin · 빈 범위 · 근거 사례의
 * 프리셋 · context_missing · 봉인 raw · 조회 기대) → 봉인 raw 파일 sha · 크기 → 기본 사례가 (hold, context 누락) 마다 검출 수
 * 0..∞ 를 겹침 없이 나눔 → 근거 사례 키가 겹치지 않음.
 */
class StubSet private constructor(val doc: JObj) {
    val profile: String get() = (doc["profile"] as JStr).value
    val classMapPin: JObj get() = doc["class_map_pin"] as JObj
    val question: String get() = (doc["question"] as JStr).value
    val presets: List<JObj> get() = (doc["context_presets"] as JArr).items.map { it as JObj }
    val cases: List<JObj> get() = (doc["cases"] as JArr).items.map { it as JObj }

    fun case(caseId: String): JObj = cases.first { (it["case_id"] as JStr).value == caseId }

    /** 요청 시점 선택. 정확히 하나가 아니면 사례를 지어내지 않고 C 진단(검증 규칙 수정 2). */
    fun selectOrDiagnose(request: JObj): JObj {
        val s = select(doc, request)
        return when (s.diagnostic) {
            null -> case(s.caseId!!)
            "none" -> throw S1CFailure(S1C.STUB_CASE_NONE, "no stub case matches the request facts")
            else -> throw S1CFailure(S1C.STUB_CASE_AMBIGUOUS, "more than one stub case matches the request facts")
        }
    }

    /** 선택 결과: 사례 ID 또는 진단(`none` · `ambiguous`). */
    data class Selection(val caseId: String?, val diagnostic: String?)

    companion object {
        const val STAGE = "stub_set"
        const val PRECONDITION = "stub_case_precondition_failed"
        val CONTEXT_KEYS = listOf("coating_product", "depth_observation", "exposure", "inspection_area", "process_stage", "substrate")

        private fun fail(code: LCode, reason: String): Nothing = throw StrictFailure(code, reason, STAGE)

        private inline fun <T> restaged(action: () -> T): T = try {
            action()
        } catch (e: StrictFailure) {
            throw StrictFailure(e.code, e.reason, STAGE)
        }

        private fun eq(a: JsonValue?, b: JsonValue?) = LJson.exact(a ?: JNull, b ?: JNull)
        private fun long(v: JsonValue?): Long? = (v as? JNum)?.bigInteger()?.toLong()

        /** 6키 가운데 하나라도 없거나 값이 null 이면 누락. */
        fun contextMissing(context: JsonValue?): Boolean = CONTEXT_KEYS.any { k ->
            val cell = (context as? JObj)?.get(k)
            cell !is JObj || cell["value"] == null || cell["value"] is JNull
        }

        fun contextSha256(context: JsonValue): String = Hex.sha256(PhoneContract.canonicalBytes(context))

        /** 검사 없이 읽기(L `_plain(read_json(raw))`) — 선택기 층 · 요청 사실 읽기. */
        fun plainRead(raw: ByteArray): JObj = LocalRecord.plain(LJson.read(raw)) as JObj

        fun check(raw: ByteArray, files: Map<String, ByteArray>, app: StubApp, schema: ContractSchema): StubSet {
            if (Hex.sha256(raw) != app.stubSetSha256) fail(LCode.BUNDLE_HASH_MISMATCH, "stub list bytes differ from the app constant")
            val doc = restaged { LJson.read(raw) }
            if (!restaged { PhoneContract.canonicalBytes(doc) }.contentEquals(raw)) fail(LCode.INPUT_INVALID, "stub list bytes are not canonical")
            if (doc is JObj && !eq(doc["schema_version"], JStr(S1Versions.STUB_SET))) fail(LCode.UNSUPPORTED_VERSION, "unsupported stub list version")
            restaged { schema.validate(doc, STAGE) }
            val s = LocalRecord.plain(doc) as JObj
            if (!eq(s["profile"], JStr(app.profile)) || !eq(s["class_map_pin"], app.classMapPin)) {
                fail(LCode.INPUT_INVALID, "stub list profile/class map differs from the app")
            }
            val presets = LinkedHashMap<String, JObj>()
            for (p in (s["context_presets"] as JArr).items.map { it as JObj }) {
                if (presets.values.any { eq(it["preset_id"], p["preset_id"]) }) fail(LCode.INPUT_INVALID, "duplicate preset ID")
                val context = p["request_context"] as JObj
                if (context.keys != CONTEXT_KEYS.toSet()) fail(LCode.INPUT_INVALID, "preset must carry the 6 request context keys")
                val digest = (p["context_sha256"] as JStr).value
                if (contextSha256(context) != digest) fail(LCode.INPUT_INVALID, "preset context hash mismatch")
                if (digest in presets) fail(LCode.INPUT_INVALID, "duplicate preset context")
                presets[digest] = p
            }
            val cases = (s["cases"] as JArr).items.map { it as JObj }
            val ids = HashSet<String>()
            for (case in cases) {
                val g = case["guards"] as JObj
                if (!ids.add((case["case_id"] as JStr).value)) fail(LCode.INPUT_INVALID, "duplicate case ID")
                if (!eq(g["profile"], s["profile"]) || !eq(g["class_map_pin"], s["class_map_pin"])) {
                    fail(LCode.INPUT_INVALID, "case guard profile/class map differs from the list")
                }
                val high = long(g["detection_count_max"])
                if (high != null && high < long(g["detection_count_min"])!!) fail(LCode.INPUT_INVALID, "empty detection range")
                val digest = (g["context_sha256"] as? JStr)?.value
                if (digest != null) {
                    val preset = presets[digest] ?: fail(LCode.INPUT_INVALID, "grounded case without a listed preset")
                    if ((g["context_missing"] as JBool).value != contextMissing(preset["request_context"])) {
                        fail(LCode.INPUT_INVALID, "grounded case context_missing differs from its preset")
                    }
                    if (!eq(case["behavior"], JStr("sealed_raw")) || case["retrieval_expectation"] is JNull) {
                        fail(LCode.INPUT_INVALID, "grounded case needs sealed raw and retrieval expectation")
                    }
                } else if (case["retrieval_expectation"] !is JNull) {
                    fail(LCode.INPUT_INVALID, "base case cannot carry a retrieval expectation")
                }
            }
            for (case in cases) {
                val ref = case["raw_output"] as? JObj ?: continue
                val data = files[(ref["path"] as JStr).value]
                if (data == null || Hex.sha256(data) != (ref["sha256"] as JStr).value || data.size.toLong() != long(ref["size_bytes"])) {
                    fail(LCode.BUNDLE_HASH_MISMATCH, "sealed raw file mismatch: ${(case["case_id"] as JStr).value}")
                }
            }
            // (hold, context 누락, context sha) → [(min, max)]. max null = 위 끝 없음.
            val groups = LinkedHashMap<Triple<Boolean, Boolean, String?>, MutableList<Pair<Long, Long?>>>()
            for (case in cases) {
                val g = case["guards"] as JObj
                val key = Triple((g["hold_flag"] as JBool).value, (g["context_missing"] as JBool).value, (g["context_sha256"] as? JStr)?.value)
                groups.getOrPut(key) { ArrayList() }.add(long(g["detection_count_min"])!! to long(g["detection_count_max"]))
            }
            for (hold in listOf(false, true)) for (missing in listOf(false, true)) {
                if (!partition(sorted(groups[Triple(hold, missing, null)] ?: emptyList()))) {
                    fail(LCode.INPUT_INVALID, "base cases must partition detection counts")
                }
            }
            for ((key, ranges) in groups) {
                if (key.third != null && !disjoint(sorted(ranges))) fail(LCode.INPUT_INVALID, "grounded case keys overlap")
            }
            return StubSet(s)
        }

        private fun sorted(r: List<Pair<Long, Long?>>) = r.sortedWith(compareBy<Pair<Long, Long?>>({ it.first }, { it.second ?: Long.MAX_VALUE }))

        /** 0 부터 빈틈 · 겹침 없이 이어져 위 끝이 열린 것으로 끝남. */
        private fun partition(ranges: List<Pair<Long, Long?>>): Boolean {
            var next: Long? = 0
            for ((low, high) in ranges) {
                if (next == null || low != next) return false
                next = high?.plus(1)
            }
            return ranges.isNotEmpty() && next == null
        }

        private fun disjoint(ranges: List<Pair<Long, Long?>>): Boolean {
            var end: Long? = -1
            for ((low, high) in ranges) {
                if (end == null || low <= end) return false
                end = high
            }
            return true
        }

        /**
         * L `select_case`: guard 와 요청 사실(검출 수 · hold · context 누락 · context sha)만 본다. 기대값은 쓰지 않는다.
         * 요청 context 의 sha 와 같은 근거 사례가 기본 사례보다 먼저다. 정확히 하나가 아니면 진단.
         */
        fun select(stubSet: JObj, request: JObj): Selection {
            val n = (request["observations"] as JArr).items.size.toLong()
            val hold = ((request["hold"] as JObj)["flag"] as JBool).value
            val missing = contextMissing(request["context"])
            val digest = contextSha256(request["context"]!!)
            fun fits(g: JObj): Boolean {
                val high = long(g["detection_count_max"])
                val gd = (g["context_sha256"] as? JStr)?.value
                return eq(g["profile"], stubSet["profile"]) && eq(g["class_map_pin"], stubSet["class_map_pin"]) &&
                    long(g["detection_count_min"])!! <= n && (high == null || n <= high) &&
                    (g["hold_flag"] as JBool).value == hold && (g["context_missing"] as JBool).value == missing &&
                    (gd == null || gd == digest)
            }
            val hits = (stubSet["cases"] as JArr).items.map { it as JObj }.filter { fits(it["guards"] as JObj) }
            val grounded = hits.filter { (it["guards"] as JObj)["context_sha256"] !is JNull }
            val chosen = grounded.ifEmpty { hits.filter { (it["guards"] as JObj)["context_sha256"] is JNull } }
            return when (chosen.size) {
                1 -> Selection((chosen[0]["case_id"] as JStr).value, null)
                0 -> Selection(null, "none")
                else -> Selection(null, "ambiguous")
            }
        }

        fun retrievalRows(retrieval: JObj): JArr = JArr(
            (retrieval["items"] as JArr).items.map { e ->
                e as JObj
                J.obj(listOf("handle", "entry_id", "entry_sha256", "applicability").map { it to e[it]!! })
            },
        )

        /** L `counter(case)`: 주입 합성 카운터 — 입력 수, 그다음 출력 수. 모델 측정이 아니다. */
        fun counter(case: JObj): TokenCounter {
            val counts = case["synthetic_counts"] as JObj
            val values = ArrayDeque(listOf(long(counts["input"])!!.toInt(), long(counts["output"])!!.toInt()))
            return TokenCounter { values.removeFirst() }
        }

        /**
         * C 서식 대체 바이트(L 설계 §4 L6 조건 1, L `template_bytes`): observed/empty · cause_unknown · missing/confirm_context ·
         * action_hold, 검출 핸들 전부, 근거 핸들 없음, 등록 한계. catalog 문장을 바이트 그대로 쓴다(L 게이트 §2-4).
         */
        fun templateBytes(catalog: List<JObj>, n: Int, missing: Boolean): ByteArray {
            val handles = (0 until n).map { "d$it" }
            val rows = listOf(
                wireStatement(catalog, if (n > 0) "observed" else "empty", handles),
                wireStatement(catalog, "cause_unknown", emptyList()),
                wireStatement(catalog, if (missing) "missing_context" else "confirm_context", emptyList()),
                wireStatement(catalog, "action_hold", emptyList()),
            )
            return org.nova508.ondevice.s1.explain.KnowledgeAdapterPort.encoded(J.obj("statements" to JArr(rows)))
        }

        /** L `statement_adapter.wire_statement`(catalog 한 줄 → 응답 문장). */
        private fun wireStatement(catalog: List<JObj>, key: String, detections: List<String>): JObj {
            val row = catalog.firstOrNull { (it["key"] as JStr).value == key } ?: throw S1CFailure(S1C.UNSUPPORTED_VALUE, "catalog key $key")
            return J.obj(
                "section" to row["section"]!!, "assertion" to row["assertion"]!!, "text" to row["text"]!!,
                "detection_handles" to JArr(detections.map { JStr(it) }), "evidence_handles" to JArr(emptyList()),
                "limitation_codes" to row["limitations"]!!,
            )
        }
    }
}

/**
 * L `generator(case, raw, capture)`: 봉인 raw 를 그대로 돌려주거나 전제조건 실패(`INPUT_INVALID`/generation,
 * `stub_case_precondition_failed`). 근거 사례는 생성 단계에서 실제 조회 결과(handle · entry_id · entry_sha256 · applicability)가
 * 봉인 기대와 같을 때만 raw 를 낸다(L 설계 §4, G9). raw 의 sha · 크기는 세션 시작 검사가 이미 봤다.
 */
class SealedStubGenerator(
    private val case: JObj,
    private val raw: ByteArray?,
    private val capturedRetrieval: () -> JObj?,
) : ExplanationGenerator {
    constructor(case: JObj, raw: ByteArray?, capture: org.nova508.ondevice.s1.explain.RetrievalCapture) : this(case, raw, { capture.result })

    var calls: Int = 0
        private set

    override fun generate(prompt: String, cancel: CancelToken): GeneratorOutcome {
        calls++
        if ((case["behavior"] as? JStr)?.value != "sealed_raw" || raw == null) {
            throw StrictFailure(LCode.INPUT_INVALID, StubSet.PRECONDITION, "generation")
        }
        val expected = case["retrieval_expectation"]
        if (expected != null && expected !is JNull) {
            val got = capturedRetrieval()
            if (got == null || !LJson.exact(StubSet.retrievalRows(got), expected)) {
                throw StrictFailure(LCode.INPUT_INVALID, StubSet.PRECONDITION, "generation")
            }
        }
        return GeneratorOutcome.Output(raw, (case["finish_reason"] as JStr).value)
    }
}

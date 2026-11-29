package org.nova508.ondevice.s1.pipeline

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.explain.Analyze
import org.nova508.ondevice.s1.explain.BundleFacts
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.KnowledgeAdapterPort
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.explain.StatementCheck
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.explain.ValidatorIdentity
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.stub.StubSet

/**
 * C 서식 대체(fallback, 미니스펙 §9-4 · L 설계 §4 L6). 조건 넷:
 * 1. 서식 바이트는 L `template_bytes` 와 같은 `wire_statement` 구성(검출 핸들 전부 · 근거 없음 · 등록 한계)의 정규 직렬화다([StubSet.templateBytes]).
 * 2. 실패한 시도와 같은 request · 같은 조회 결과로 검증한다. 조회 전에 실패한 시도는 빈 조회 `{"items": []}` 로 검증하고 그 sha 를
 *    서식 VALIDATION 의 `retrieval_result_sha256` 에 남긴다.
 * 3. 서식 VALIDATION 은 실패한 시도의 ATTEMPT · 로컬 레코드에 넣지 않는다(레코드 불변). `storage_receipt_key`(= request_id)로 잇는
 *    C `fallback` 영수증에만 묶는다.
 * 4. 서식 성공은 `fallback_valid` 로만 센다. `first_output_valid` 는 바꾸지 않는다([Counts]).
 * 영수증 본문은 L `metrics` 가 받는 꼴 `{request_id, mode: "template", valid, validation_sha256}` 그대로다([checkReceipt]).
 * 서식 VALIDATION 의 키 집합은 시도 VALIDATION v2 와 같고, 서식에는 prompt 가 없어 `prompt_sha256` 은 null 이다(C 정의).
 */
object TemplateFallback {
    const val MODE = "template"
    val RECEIPT_KEYS = setOf("request_id", "mode", "valid", "validation_sha256")
    val EMPTY_RETRIEVAL: JObj = J.obj("items" to JArr(emptyList()))
    private val SHA = Regex("[a-f0-9]{64}")

    class Result(
        val receipt: JObj,
        /** 영수증 정규 바이트(`receipts.receipt` BLOB). */
        val receiptBytes: ByteArray,
        val templateBytes: ByteArray,
        val validationBytes: ByteArray,
        /** 검증에 쓴 조회 결과 바이트(실패 시도의 RETRIEVAL.json 또는 빈 조회). */
        val retrievalBytes: ByteArray,
        val draft: JObj?,
        val firstError: JObj?,
    ) {
        val valid: Boolean get() = (receipt["valid"] as JBool).value
    }

    /**
     * [attempt] 는 `template_requested` 인 실패 시도의 ATTEMPT. [retrievalRaw] 는 그 시도의 `RETRIEVAL.json` 바이트(조회 전 실패면 null).
     * 시도가 서식 대상이 아니거나 조회 바이트가 시도의 `retrieval_result_sha256` 과 다르면 [IllegalArgumentException](호출 결함).
     */
    fun produce(
        attempt: JObj,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        classMap: ClassMapArg,
        facts: BundleFacts,
        retrievalRaw: ByteArray?,
        policy: ByteArray,
        policySha256: String,
        support: Set<SupportBinding>,
    ): Result = produceWith(LEGACY, attempt, requestRaw, snapshotRaw, classMap, facts, retrievalRaw, policy, policySha256, support)

    /** 서식 재검증에 쓰는 코어 본문 한 벌(요청 검사 · 읽기 · 네 검사 · 정규 쓰기 · 지지표 · 검증기 식별값). 시도와 같은 코어의 것만 쓴다. */
    internal class Core(
        val request: (ByteArray, ByteArray, String, ClassMapArg, BundleFacts) -> JObj,
        val parse: (ByteArray) -> JsonValue,
        val validate: (ByteArray, JObj, JObj, List<JObj>, Set<SupportBinding>, MutableMap<String, String>) -> JObj,
        val encoded: (JsonValue) -> ByteArray,
        val supportLedger: (Set<SupportBinding>) -> JsonValue,
        val validatorSha256: String,
    )

    private val LEGACY = Core(
        request = RequestCheck::request,
        parse = LJson::parse,
        validate = { raw, req, retrieval, catalog, support, trace -> StatementCheck.validate(raw, req, retrieval, catalog, support, trace) },
        encoded = KnowledgeAdapterPort::encoded,
        supportLedger = Analyze::supportLedger,
        validatorSha256 = ValidatorIdentity.SHA256,
    )

    internal fun produceWith(
        core: Core,
        attempt: JObj,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        classMap: ClassMapArg,
        facts: BundleFacts,
        retrievalRaw: ByteArray?,
        policy: ByteArray,
        policySha256: String,
        support: Set<SupportBinding>,
    ): Result {
        require((attempt["fallback_signal"] as? JStr)?.value == "template_requested") { "attempt did not request the template" }
        require((attempt["first_output_valid"] as? JBool)?.value == false) { "valid first output needs no template" }
        val requestId = (attempt["request_id"] as JStr).value
        val recorded = attempt["retrieval_result_sha256"]
        val retrievalBytes = if (retrievalRaw == null) {
            require(recorded == null || recorded is JNull) { "attempt has a retrieval result; pass its bytes" }
            core.encoded(EMPTY_RETRIEVAL)
        } else {
            require(recorded is JStr && recorded.value == Hex.sha256(retrievalRaw)) { "retrieval bytes differ from the attempt" }
            retrievalRaw
        }
        require(Hex.sha256(policy) == policySha256) { "policy bytes differ from the pin" }
        val req = core.request(requestRaw, snapshotRaw, requestId, classMap, facts)
        val retrieval = core.parse(retrievalBytes) as JObj
        val catalog = ((core.parse(policy) as JObj)["catalog"] as JArr).items.map { it as JObj }
        val context = req["context"] as JObj
        val missing = context.members.any { (_, cell) -> (cell as JObj)["value"] is JNull }
        val n = (req["observations"] as JArr).items.size
        val template = StubSet.templateBytes(catalog, n, missing)
        val trace = LinkedHashMap<String, String>()
        var draft: JObj? = null
        var error: JObj? = null
        try {
            draft = core.validate(template, req, retrieval, catalog, support, trace)
        } catch (e: StrictFailure) {
            error = J.obj(
                "stage" to JStr(e.stage), "code" to JStr(e.code), "reason" to JStr(e.reason), "path" to JNull, "statement_ref" to JNull,
            )
        }
        val validation = core.encoded(
            J.obj(
                "schema" to JStr(S1Versions.VALIDATION),
                "canonicalization" to JStr(S1Versions.CANONICALIZATION),
                "validator_sha256" to JStr(core.validatorSha256),
                "request_id" to JStr(requestId),
                "input_sha256" to JStr(Hex.sha256(requestRaw)),
                "snapshot_sha256" to JStr(Hex.sha256(snapshotRaw)),
                "prompt_sha256" to JNull,
                "raw_output_sha256" to JStr(Hex.sha256(template)),
                "retrieval_result_sha256" to JStr(Hex.sha256(retrievalBytes)),
                "policy_sha256" to JStr(policySha256),
                "support_ledger_sha256" to JStr(Hex.sha256(core.encoded(core.supportLedger(support)))),
                "checks" to J.obj(trace.map { (k, v) -> k to JStr(v) }),
                "errors" to JArr(listOfNotNull(error)),
                "valid" to JBool(draft != null),
            ),
        )
        val receipt = J.obj(
            "request_id" to JStr(requestId), "mode" to JStr(MODE), "valid" to JBool(draft != null),
            "validation_sha256" to JStr(Hex.sha256(validation)),
        )
        return Result(receipt, core.encoded(receipt), template, validation, retrievalBytes, draft, error)
    }

    /** L `metrics`(statement_adapter.py:361-370)의 영수증 조건. 어긋나면 `TYPE_MISMATCH`("C 서식 검증 영수증 필요"). */
    fun checkReceipt(attempt: JObj, receipt: JsonValue?) {
        val ok = (attempt["fallback_signal"] as? JStr)?.value == "template_requested" &&
            receipt is JObj && receipt.keys == RECEIPT_KEYS &&
            LJson.exact(receipt["request_id"], attempt["request_id"]) &&
            (receipt["mode"] as? JStr)?.value == MODE &&
            receipt["valid"] is JBool &&
            (receipt["validation_sha256"] as? JStr)?.value?.let { SHA.matches(it) } == true
        if (!ok) fail(LCode.TYPE_MISMATCH, "C template validation receipt required")
    }

    /** L `metrics` 의 셈: 첫 출력 성공과 서식 성공을 따로 센다. */
    data class Counts(val firstOutputValid: Int, val templateRequested: Int, val templateDone: Int, val fallbackValid: Int)

    fun counts(attempts: List<JObj>, receipts: Map<String, JObj>): Counts {
        var first = 0
        var requested = 0
        var done = 0
        var valid = 0
        for (a in attempts) {
            if ((a["first_output_valid"] as JBool).value) first++
            if ((a["fallback_signal"] as? JStr)?.value == "template_requested") requested++
            val r = receipts[(a["request_id"] as JStr).value] ?: continue
            checkReceipt(a, r)
            done++
            if ((r["valid"] as JBool).value) valid++
        }
        return Counts(first, requested, done, valid)
    }
}

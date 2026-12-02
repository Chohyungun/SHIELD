package org.nova508.ondevice.s1.explain

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import java.math.BigInteger

/**
 * `analyze` 결과. [attempt] 는 ATTEMPT v2 객체, [validationBytes] 는 strict 를 시작했을 때만 있다.
 * [diagnostic] 은 앱의 예기치 않은 구현 오류를 가리키는 진단(예상 밖 구현 예외 · `S1C_*`)이며 정상 거부로 세지 않는다(미니스펙 §8-2).
 */
class AnalyzeResult(val attempt: JObj, val attemptBytes: ByteArray, val validationBytes: ByteArray?, val diagnostic: String?)

/**
 * 언어모델 b23d8dc `statement_adapter.analyze`(:74~:337) 이식 — A(요청 검사) → B(조회 · prompt · 한도 · 취소 · 생성) → C(strict)
 * 순서, ATTEMPT v2 · VALIDATION v2, 첫 실패 하나, fallback 규칙(취소 `defer` · 신뢰 입력 `template_requested` · 그 밖 `blocked`).
 * 키가 없는 것과 값이 null 인 것을 구분한다(`finish_reason` · `tokens.*`). 교차 언어 대조 전(L 2단계 runtime 사례 대기).
 *
 * L 과 다른 점: 생성기 예외 대신 [GeneratorOutcome] 을 받는다(이유 문자열은 Python 예외 이름을 쓴다). 예상 밖 구현 예외의
 * reason 은 Kotlin 예외 이름이라 언어 사이에 비교하지 않는다. `validator_sha256` 은 [ValidatorIdentity.SHA256] 이다.
 */
object Analyze {
    private val STAGE_NAMES = listOf("prompt", "validation", "query", "retrieval_config", "retrieval_result", "index", "knowledge_manifest")
    private val CHECKS = listOf("json", "schema", "references", "semantic_support")

    /** 생성 단계의 비정상 종료(L `Cancelled` · TimeoutError · MemoryError · InterruptedError · 그 밖). */
    private class Interruption(val code: String, val reason: String) : RuntimeException(code)

    private fun sha(b: ByteArray) = Hex.sha256(b)
    private fun encoded(v: JsonValue) = KnowledgeAdapterPort.encoded(v)

    /** 지지표 해시 원본: 5문자열 tuple 의 code point 사전순 목록. */
    fun supportLedger(support: Set<SupportBinding>): JArr {
        val rows = support.map { listOf(it.textSha256, it.entryId, it.entrySha256, it.section, it.assertion) }
            .sortedWith { a, b -> a.indices.map { PyText.compareCodePoints(a[it], b[it]) }.firstOrNull { it != 0 } ?: 0 }
        return JArr(rows.map { r -> JArr(r.map { JStr(it) }) })
    }

    fun analyze(
        requestId: String,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        kb: KnowledgeAdapterPort,
        policy: ByteArray,
        policySha256: String,
        sink: ArtifactSink,
        generator: ExplanationGenerator,
        tokenCounter: TokenCounter,
        support: Set<SupportBinding> = emptySet(),
        cancel: CancelToken = CancelToken.NEVER,
        parentRequestId: String? = null,
        capture: RetrievalCapture? = null,
    ): AnalyzeResult {
        if (parentRequestId != null) {
            LJson.identifier(JStr(parentRequestId))
            if (parentRequestId == requestId) fail(LCode.CROSS_REQUEST_REF, "retry needs a new request ID")
        }
        LJson.identifier(JStr(requestId))
        val folder = sink.begin(requestId)
        val record = LinkedHashMap<String, JsonValue>()
        val tokens = LinkedHashMap<String, JsonValue>()
        val checks = LinkedHashMap<String, String>()
        CHECKS.forEach { checks[it] = "not_run" }
        record["schema"] = JStr(S1Versions.ATTEMPT)
        record["request_id"] = JStr(requestId)
        record["parent_request_id"] = parentRequestId?.let { JStr(it) } ?: JNull
        record["generator_mode"] = JStr("synthetic_stub")
        record["generator_location"] = JStr("synthetic_local_stub")
        record["generation_state"] = JStr("failed")
        record["raw_output_sha256"] = JNull
        record["no_output_reason"] = JNull
        record["first_output_valid"] = JBool(false)
        record["raw_validity"] = JStr("not_assessed")
        record["draft"] = JNull
        record["fallback_signal"] = JStr("blocked")
        record["errors"] = JArr(emptyList())
        record["input_sha256"] = JStr(sha(requestRaw))
        record["snapshot_sha256"] = JStr(sha(snapshotRaw))
        record["policy_sha256"] = JStr(policySha256)
        record["support_ledger_sha256"] = JStr(sha(encoded(supportLedger(support))))
        record["timings"] = JNull
        record["memory"] = JNull
        record["measurement_reason"] = JStr("synthetic_not_device_measurement")
        record["token_counter_mode"] = JStr("injected_synthetic_counter_not_model_measurement")
        record["budget_status"] = JStr("proposal_not_resource_gate")
        record["validation_version"] = JNull
        for (name in STAGE_NAMES) {
            record["${name}_sha256"] = JNull
            record["${name}_reason"] = JStr("stage_not_run")
        }
        var trusted = false
        var validationStarted = false
        var diagnostic: String? = null
        try {
            if (sha(policy) != policySha256) fail(LCode.BUNDLE_HASH_MISMATCH, "policy source bytes hash mismatch")
            val pol = LJson.parse(policy) as JObj
            if ((pol["mode"] as? JStr)?.value != Policy.MODE) fail(LCode.UNSUPPORTED_VERSION, "no real model path")
            val req = RequestCheck.request(requestRaw, snapshotRaw, requestId, kb.classMap(), kb.facts)
            if ((req["generation_config_sha256"] as JStr).value != policySha256) fail(LCode.BUNDLE_HASH_MISMATCH, "generation config pin mismatch")
            trusted = true
            val reqContext = req["context"] as JObj
            val context = JObj(reqContext.members.mapNotNull { (k, v) -> ((v as JObj)["value"]!!).takeIf { it !is JNull }?.let { k to it } })
            val observations = (req["observations"] as JArr).items.map { it as JObj }
            val retrieval = kb.retrieve(
                requestId, observations.map { (it["category_id"] as JNum).bigInteger() }.toSet(), context,
                query = (req["question"] as JStr).value,
            )
            capture?.result = retrieval
            record["retrieval_result_sha256"] = JStr(sha(encoded(retrieval)))
            record["retrieval_result_reason"] = JNull
            record["knowledge_manifest_sha256"] = JStr(kb.manifestSha256)
            record["knowledge_manifest_reason"] = JNull
            for (name in listOf("query", "retrieval_config", "index")) {
                record["${name}_sha256"] = retrieval["${name}_sha256"]!!
                record["${name}_reason"] = retrieval["${name}_reason"] ?: JNull
            }
            folder.write("RETRIEVAL.json", encoded(retrieval))
            val items = (retrieval["items"] as JArr).items.map { it as JObj }
            val prompt = String(
                encoded(
                    J.obj(
                        "task" to JStr("synthetic_statement_stub"),
                        "question_as_data" to req["question"]!!,
                        "detection_handles" to JArr(observations.indices.map { JStr("d$it") }),
                        "missing_context" to JBool(context.size < 6),
                        "catalog" to pol["catalog"]!!,
                        "scope_questions_as_data" to JArr(
                            items.filter { (it["applicability"] as JStr).value == "unknown" }.map { e ->
                                J.obj(
                                    "handle" to e["handle"]!!,
                                    "scope_issues" to JArr((e["scope_issues"] as JArr).items.map { JObj((it as JObj).members.filter { m -> m.first != "entry_id" }) }),
                                    "limitation_codes" to JArr(listOf(JStr("scope_unknown"))),
                                )
                            },
                        ),
                        "evidence_as_data" to JArr(
                            items.filter { (it["applicability"] as JStr).value == "matched" }.map { e ->
                                J.obj(listOf("handle", "kind", "relation", "area", "applicability", "text").map { it to e[it]!! })
                            },
                        ),
                    ),
                ),
                Charsets.UTF_8,
            )
            val budget = pol["budget"] as JObj
            val count = tokenCounter.count(prompt)
            if (count < 0) fail(LCode.ADAPTER_FAILURE, "synthetic counter result error")
            tokens["input"] = J.int(count.toLong())
            if (BigInteger.valueOf(count.toLong()) > (budget["input_tokens"] as JNum).bigInteger()) {
                fail(LCode.TOKEN_BUDGET_EXCEEDED, "whole input over budget; no truncation", "preflight")
            }
            if (cancel.poll()) throw Interruption("CANCELLED", "Cancelled")
            val promptRaw = prompt.toByteArray(Charsets.UTF_8)
            folder.write("PROMPT.bin", promptRaw)
            record["prompt_sha256"] = JStr(sha(promptRaw))
            record["prompt_reason"] = JNull
            val raw: ByteArray
            val finish: String
            when (val outcome = generator.generate(prompt, cancel)) {
                is GeneratorOutcome.Output -> { raw = outcome.raw; finish = outcome.finish }
                GeneratorOutcome.Timeout -> throw Interruption("TIMEOUT", "TimeoutError")
                GeneratorOutcome.Oom -> throw Interruption("OOM", "MemoryError")
                GeneratorOutcome.Interrupted -> throw Interruption("INTERRUPTED", "InterruptedError")
                is GeneratorOutcome.Failure -> throw Interruption("ADAPTER_FAILURE", outcome.reason)
            }
            folder.write("RAW_OUTPUT.bin", raw)
            record["raw_output_sha256"] = JStr(sha(raw))
            record["finish_reason"] = JStr(finish)
            if (cancel.poll()) throw Interruption("CANCELLED", "Cancelled")
            val outCount = tokenCounter.count(String(raw, Charsets.UTF_8))
            if (outCount < 0) fail(LCode.ADAPTER_FAILURE, "synthetic output counter result error")
            tokens["output"] = J.int(outCount.toLong())
            if (finish == "length" ||
                BigInteger.valueOf(outCount.toLong()) > (budget["output_tokens"] as JNum).bigInteger() ||
                BigInteger.valueOf(count.toLong() + outCount.toLong()) > (budget["total_tokens"] as JNum).bigInteger()
            ) {
                fail(LCode.OUTPUT_TOKEN_LIMIT, "partial output not adopted", "generation")
            }
            if (finish != "stop") fail(LCode.INTERRUPTED, "incomplete output", "generation")
            validationStarted = true
            record["draft"] = StatementCheck.validate(raw, req, retrieval, (pol["catalog"] as JArr).items.map { it as JObj }, support, checks)
            record["first_output_valid"] = JBool(true)
            record["raw_validity"] = JStr("valid")
            record["generation_state"] = JStr("completed")
            record["fallback_signal"] = JStr("none")
        } catch (e: Exception) {
            val error: JObj = when (e) {
                is StrictFailure -> errorOf(e.stage, e.code, e.reason)
                is Interruption -> errorOf("generation", e.code, e.reason)
                is S1CFailure -> {
                    diagnostic = e.code
                    errorOf("generation", "ADAPTER_FAILURE", e.code)
                }
                else -> {
                    diagnostic = "${e.javaClass.name}: ${e.message}"
                    errorOf("generation", "ADAPTER_FAILURE", e.javaClass.simpleName)
                }
            }
            record["errors"] = JArr(listOf(error))
            val code = (error["code"] as JStr).value
            if (e is StrictFailure && record["raw_output_sha256"] !is JNull) record["raw_validity"] = JStr("invalid")
            record["fallback_signal"] = JStr(if (code == "CANCELLED") "defer" else if (trusted) "template_requested" else "blocked")
            if (code == "CANCELLED") record["generation_state"] = JStr("cancelled")
            if (record["raw_output_sha256"] is JNull) record["no_output_reason"] = JStr(code)
        }
        record["validation_checks"] = J.obj(checks.map { (k, v) -> k to JStr(v) })
        record["tokens"] = J.obj(tokens.map { (k, v) -> k to v })
        var validationRaw: ByteArray? = null
        if (validationStarted) {
            validationRaw = encoded(
                J.obj(
                    "schema" to JStr(S1Versions.VALIDATION),
                    "canonicalization" to JStr(S1Versions.CANONICALIZATION),
                    "validator_sha256" to JStr(ValidatorIdentity.SHA256),
                    "request_id" to JStr(requestId),
                    "input_sha256" to record.getValue("input_sha256"),
                    "snapshot_sha256" to record.getValue("snapshot_sha256"),
                    "prompt_sha256" to record.getValue("prompt_sha256"),
                    "raw_output_sha256" to record.getValue("raw_output_sha256"),
                    "retrieval_result_sha256" to record.getValue("retrieval_result_sha256"),
                    "policy_sha256" to JStr(policySha256),
                    "support_ledger_sha256" to record.getValue("support_ledger_sha256"),
                    "checks" to record.getValue("validation_checks"),
                    "errors" to record.getValue("errors"),
                    "valid" to record.getValue("first_output_valid"),
                ),
            )
            folder.write("VALIDATION.json", validationRaw)
            record["validation_version"] = JStr(S1Versions.VALIDATION)
            record["validation_sha256"] = JStr(sha(validationRaw))
            record["validation_reason"] = JNull
        }
        for (name in STAGE_NAMES) {
            val reason = record["${name}_reason"]
            if (reason is JStr && reason.value == "stage_not_run") {
                val first = ((record.getValue("errors") as JArr).items.first() as JObj)["code"] as JStr
                record["${name}_reason"] = JStr("stage_not_run:${first.value}")
            }
        }
        val attempt = J.obj(record.map { (k, v) -> k to v })
        val attemptRaw = encoded(attempt)
        folder.write("ATTEMPT.json", attemptRaw)
        return AnalyzeResult(attempt, attemptRaw, validationRaw, diagnostic)
    }

    private fun errorOf(stage: String, code: String, reason: String) = J.obj(
        "stage" to JStr(stage), "code" to JStr(code), "reason" to JStr(reason), "path" to JNull, "statement_ref" to JNull,
    )
}

package org.nova508.ondevice.s1.core_r2

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.explain.AnalyzeResult
import org.nova508.ondevice.s1.explain.ArtifactSink
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.explain.ExplanationGenerator
import org.nova508.ondevice.s1.explain.GeneratorOutcome
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.RetrievalCapture
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.explain.TokenCounter
import org.nova508.ondevice.s1.explain.fail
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
import java.nio.charset.CharacterCodingException
import java.util.concurrent.TimeoutException

/** 검증 본문 자리. 기본은 [StatementCheckR2.validate] 이고, 장애 주입 시험만 다른 본문을 넣는다. */
fun interface StatementValidatorR2 {
    fun validate(raw: ByteArray, req: JObj, retrieval: JObj, catalog: List<JObj>, support: Set<SupportBinding>, trace: MutableMap<String, String>): JObj
}

/**
 * 두 취소 관찰점(생성 호출 전 · 출력 뒤) 밖에서 던져진 취소 신호. 검증에 들어가기 전이면 `CANCELLED`/generation,
 * 들어간 뒤면 취소로 세지 않고 `ADAPTER_FAILURE`/validation 이다.
 */
class CancelledSignal : RuntimeException("Cancelled")

/**
 * 코어 r2 `statement_adapter_r2.analyze` 이식. 생성까지의 순서는 앞 판과 같다 — 입력 카운터 → 입력 예산 → 호출 전 취소 →
 * 생성 · RAW 저장 → 출력 뒤 취소 → 출력 카운터 → length · 출력 · 총량 한도 → finish → 검증.
 *
 * 앞 판과 다른 점(검증에 들어간 뒤의 종결 규칙):
 *  - 검증 안에서 난 모든 실패는 채택 실패다: `raw_validity=invalid` · `generation_state=failed` · `draft=null` · 서식 요청.
 *    오류는 첫 하나만 남기고, 네 검사는 앞은 passed · 실패 위치는 failed · 뒤는 not_run 으로 맞춘다.
 *  - 네 검사가 모두 passed 인데 그 뒤에 실패하면 이유는 정확히 [POSTCHECK_REASON] 이고 마지막 검사를 failed 로 둔다.
 *  - 이유 문자열의 외톨이 서로게이트만 `\uXXXX` 글자로 바꾼다([safeReason]). 원시 출력 · 해시 · 다른 문자열은 건드리지 않는다.
 *  - VALIDATION 직렬화는 최초 1회 + 실패용 재시도 1회다. 표현 오류만 재시도하고, 두 번째 실패는 그대로 전파한다.
 *  - 성공 상태는 VALIDATION 을 쓴 뒤에만 확정한다. VALIDATION · ATTEMPT 쓰기 실패는 전파한다(반환하지 않는다).
 *
 * JVM `Error` 는 검증에 들어간 뒤의 [OutOfMemoryError](`OOM`) · [StackOverflowError](`ADAPTER_FAILURE`)만 실패 기록으로 바꾼다.
 * 그 밖의 `Error` 는 다시 던진다. 실제 자원 고갈에서도 기록이 남는다고 보장하지 않는다.
 * 앞 판 본문([org.nova508.ondevice.s1.explain.Analyze])을 부르지 않는다. `validator_sha256` 은 [ValidatorIdentityR2.SHA256] 이다.
 */
object AnalyzeR2 {
    const val POSTCHECK_REASON = "검사 뒤 구성 실패"
    private const val POLICY_MODE = "synthetic_stub"
    private val STAGE_NAMES = listOf("prompt", "validation", "query", "retrieval_config", "retrieval_result", "index", "knowledge_manifest")
    private val CHECKS = listOf("json", "schema", "references", "semantic_support")

    /** 시험용 교체 자리. 앱 코드는 기본값만 쓴다. */
    internal class Seams(
        val validator: StatementValidatorR2 = StatementValidatorR2 { raw, req, retrieval, catalog, support, trace ->
            StatementCheckR2.validate(raw, req, retrieval, catalog, support, trace)
        },
        val encodeValidation: (JsonValue) -> ByteArray = { KnowledgeAdapterR2.encoded(it) },
    )

    /** 생성 단계의 비정상 종료(생성기 결과에서 온 것). */
    private class Interruption(val code: String, val reason: String) : RuntimeException(code)

    private fun sha(b: ByteArray) = Hex.sha256(b)
    private fun encoded(v: JsonValue) = KnowledgeAdapterR2.encoded(v)

    /** 지지표 해시 원본: 5문자열 tuple 의 code point 사전순 목록. */
    fun supportLedger(support: Set<SupportBinding>): JArr {
        val rows = support.map { listOf(it.textSha256, it.entryId, it.entrySha256, it.section, it.assertion) }
            .sortedWith { a, b -> a.indices.map { PyText.compareCodePoints(a[it], b[it]) }.firstOrNull { it != 0 } ?: 0 }
        return JArr(rows.map { r -> JArr(r.map { JStr(it) }) })
    }

    /** 외톨이 서로게이트 code unit 만 `\uXXXX`(소문자 16진 4자리) 글자로 바꾼다. 정상 쌍은 그대로, 빈 문자열은 `unspecified`. */
    fun safeReason(value: String): String {
        val out = StringBuilder(value.length)
        var i = 0
        while (i < value.length) {
            val c = value[i]
            if (Character.isHighSurrogate(c) && i + 1 < value.length && Character.isLowSurrogate(value[i + 1])) {
                out.append(c).append(value[i + 1])
                i += 2
                continue
            }
            if (Character.isSurrogate(c)) out.append("\\u").append(String.format("%04x", c.code)) else out.append(c)
            i++
        }
        return if (out.isEmpty()) "unspecified" else out.toString()
    }

    fun analyze(
        requestId: String,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        kb: KnowledgeAdapterR2,
        policy: ByteArray,
        policySha256: String,
        sink: ArtifactSink,
        generator: ExplanationGenerator,
        tokenCounter: TokenCounter,
        support: Set<SupportBinding> = emptySet(),
        cancel: CancelToken = CancelToken.NEVER,
        parentRequestId: String? = null,
        capture: RetrievalCapture? = null,
    ): AnalyzeResult = analyzeWith(
        requestId, requestRaw, snapshotRaw, kb, policy, policySha256, sink, generator, tokenCounter, support, cancel, parentRequestId, capture, Seams(),
    )

    internal fun analyzeWith(
        requestId: String,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        kb: KnowledgeAdapterR2,
        policy: ByteArray,
        policySha256: String,
        sink: ArtifactSink,
        generator: ExplanationGenerator,
        tokenCounter: TokenCounter,
        support: Set<SupportBinding>,
        cancel: CancelToken,
        parentRequestId: String?,
        capture: RetrievalCapture?,
        seams: Seams,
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
        var validationPassed = false
        var diagnostic: String? = null
        try {
            if (sha(policy) != policySha256) fail(LCode.BUNDLE_HASH_MISMATCH, "policy source bytes hash mismatch")
            val pol = LJsonR2.parse(policy) as JObj
            if ((pol["mode"] as? JStr)?.value != POLICY_MODE) fail(LCode.UNSUPPORTED_VERSION, "no real model path")
            val req = RequestCheckR2.request(requestRaw, snapshotRaw, requestId, kb.classMap(), kb.facts)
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
            record["draft"] = seams.validator.validate(raw, req, retrieval, (pol["catalog"] as JArr).items.map { it as JObj }, support, checks)
            validationPassed = true
        } catch (e: Throwable) {
            // 치명적 VM 오류를 정상 실패 기록으로 꾸미지 않는다. 검증에 들어간 뒤의 두 가지만 경계에서 다룬다.
            if (e is Error && !(validationStarted && (e is OutOfMemoryError || e is StackOverflowError))) throw e
            if (e is InterruptedException) Thread.currentThread().interrupt()
            val stage: String
            val code: String
            var reason: String
            when (e) {
                is StrictFailure -> { stage = e.stage; code = e.code; reason = e.reason }
                is Interruption -> { stage = if (validationStarted) "validation" else "generation"; code = e.code; reason = e.reason }
                else -> {
                    stage = if (validationStarted) "validation" else "generation"
                    code = when {
                        e is TimeoutException -> "TIMEOUT"
                        e is OutOfMemoryError -> "OOM"
                        e is InterruptedException -> "INTERRUPTED"
                        e is CancelledSignal && !validationStarted -> "CANCELLED"
                        else -> "ADAPTER_FAILURE"
                    }
                    reason = reasonName(e)
                    diagnostic = if (e is S1CFailure) e.code else "${e.javaClass.name}: ${e.message}"
                }
            }
            reason = safeReason(reason)
            if (validationStarted) {
                reason = failValidation(record, checks, reason)
            } else if (e is StrictFailure && record["raw_output_sha256"] !is JNull) {
                record["raw_validity"] = JStr("invalid")
            }
            record["errors"] = JArr(listOf(errorOf(stage, code, reason)))
            record["fallback_signal"] = JStr(if (code == "CANCELLED") "defer" else if (trusted) "template_requested" else "blocked")
            if (code == "CANCELLED") record["generation_state"] = JStr("cancelled")
            if (record["raw_output_sha256"] is JNull) record["no_output_reason"] = JStr(code)
        }
        record["tokens"] = J.obj(tokens.map { (k, v) -> k to v })
        var validationRaw: ByteArray? = null
        if (validationStarted) {
            validationRaw = try {
                seams.encodeValidation(validationDocument(record, checks, validationPassed))
            } catch (e: Throwable) {
                if (!isRepresentationFailure(e)) throw e
                validationPassed = false
                val first = (record.getValue("errors") as JArr).items.firstOrNull() as JObj?
                val stage = first?.let { (it["stage"] as JStr).value } ?: "validation"
                val code = first?.let { (it["code"] as JStr).value } ?: "ADAPTER_FAILURE"
                val reason = failValidation(record, checks, first?.let { (it["reason"] as JStr).value } ?: safeReason(reasonName(e)))
                record["errors"] = JArr(listOf(errorOf(stage, code, reason)))
                if (first == null) diagnostic = if (e is S1CFailure) e.code else "${e.javaClass.name}: ${e.message}"
                // 닫힌 검증 필드만으로 한 번 더 쓴다. 이 두 번째가 실패하면 삼키지 않는다.
                seams.encodeValidation(validationDocument(record, checks, false))
            }
            folder.write("VALIDATION.json", validationRaw)
            record["validation_version"] = JStr(S1Versions.VALIDATION)
            record["validation_sha256"] = JStr(sha(validationRaw))
            record["validation_reason"] = JNull
            if (validationPassed) {
                record["first_output_valid"] = JBool(true)
                record["raw_validity"] = JStr("valid")
                record["generation_state"] = JStr("completed")
                record["fallback_signal"] = JStr("none")
            }
        }
        record["validation_checks"] = J.obj(checks.map { (k, v) -> k to JStr(v) })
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

    /**
     * 검증 안 실패의 종결(`_validation_failure`). 네 검사가 모두 passed 였으면 이유를 [POSTCHECK_REASON] 으로 바꾸고 마지막 검사를
     * failed 로 둔다. 돌려주는 값이 기록에 남길 이유다.
     */
    private fun failValidation(record: MutableMap<String, JsonValue>, checks: MutableMap<String, String>, reason: String): String {
        val allPassed = CHECKS.all { checks[it] == "passed" }
        val failed = if (allPassed) CHECKS.lastIndex else CHECKS.indexOfFirst { checks[it] != "passed" }
        CHECKS.forEachIndexed { i, name -> checks[name] = if (i < failed) "passed" else if (i == failed) "failed" else "not_run" }
        record["first_output_valid"] = JBool(false)
        record["raw_validity"] = JStr("invalid")
        record["draft"] = JNull
        record["generation_state"] = JStr("failed")
        record["fallback_signal"] = JStr("template_requested")
        return if (allPassed) POSTCHECK_REASON else reason
    }

    private fun validationDocument(record: Map<String, JsonValue>, checks: Map<String, String>, valid: Boolean): JObj = J.obj(
        "schema" to JStr(S1Versions.VALIDATION),
        "canonicalization" to JStr(S1Versions.CANONICALIZATION),
        "validator_sha256" to JStr(ValidatorIdentityR2.SHA256),
        "request_id" to record.getValue("request_id"),
        "checks" to J.obj(checks.map { (k, v) -> k to JStr(v) }),
        "errors" to record.getValue("errors"),
        "valid" to JBool(valid),
        "input_sha256" to record.getValue("input_sha256"),
        "snapshot_sha256" to record.getValue("snapshot_sha256"),
        "prompt_sha256" to record.getValue("prompt_sha256"),
        "raw_output_sha256" to record.getValue("raw_output_sha256"),
        "retrieval_result_sha256" to record.getValue("retrieval_result_sha256"),
        "policy_sha256" to record.getValue("policy_sha256"),
        "support_ledger_sha256" to record.getValue("support_ledger_sha256"),
    )

    /** 직렬화가 값을 표현하지 못한 실패(정본의 TypeError · ValueError · UnicodeError · RecursionError 자리). 이것만 재시도한다. */
    private fun isRepresentationFailure(e: Throwable) =
        e is S1CFailure || e is IllegalArgumentException || e is ClassCastException || e is CharacterCodingException || e is StackOverflowError

    /** 언어 사이에 비교하지 않는 이유 이름. 정본과 뜻이 같은 것은 정본 이름을 쓴다. */
    private fun reasonName(e: Throwable): String = when (e) {
        is TimeoutException -> "TimeoutError"
        is OutOfMemoryError -> "MemoryError"
        is InterruptedException -> "InterruptedError"
        is StackOverflowError -> "RecursionError"
        is CancelledSignal -> "Cancelled"
        is S1CFailure -> e.code
        else -> e.javaClass.simpleName
    }

    private fun errorOf(stage: String, code: String, reason: String) = J.obj(
        "stage" to JStr(stage), "code" to JStr(code), "reason" to JStr(reason), "path" to JNull, "statement_ref" to JNull,
    )
}

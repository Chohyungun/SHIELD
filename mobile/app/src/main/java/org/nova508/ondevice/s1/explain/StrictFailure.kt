package org.nova508.ondevice.s1.explain

/**
 * L 직접 코드 32개(L 미니스펙 §3.3, b23d8dc). 이름 · 뜻은 L 표 그대로다(미니스펙 §8-2).
 * 지식 로더 `K_*` 는 enum 에 넣지 않고 문자열 그대로 stage `knowledge` 로 넘긴다. 앱 진단(`S1C_*`)은 [org.nova508.ondevice.s1.S1CFailure].
 */
enum class LCode {
    INVALID_JSON, DUPLICATE_JSON_KEY, NONFINITE_NUMBER, TYPE_MISMATCH, UNKNOWN_FIELD, UNKNOWN_ID,
    CROSS_REQUEST_REF, UNSUPPORTED_VERSION, SNAPSHOT_HASH_MISMATCH, BUNDLE_HASH_MISMATCH, NUMERIC_REWRITE,
    HOLD_RELEASE, INPUT_INVALID, CLASS_MAP_MISMATCH, NEW_DEFECT, MISSING_DETECTION, MISSING_EVIDENCE,
    WRONG_KIND, SUPPORT_UNVERIFIED, UNKNOWN_APPLICABILITY, DETECTION_CATEGORY_MISMATCH,
    REQUIRED_ABSTENTION_MISSING, EVIDENCE_VERSION_MISMATCH, RELATION_DISABLED, UNAPPROVED_EVIDENCE,
    TOKEN_BUDGET_EXCEEDED, OUTPUT_TOKEN_LIMIT, CANCELLED, TIMEOUT, OOM, INTERRUPTED, ADAPTER_FAILURE,
}

/** L `StrictFailure(code, reason, stage="validation")`(knowledge_adapter.py :15). */
class StrictFailure(val code: String, val reason: String, val stage: String = DEFAULT_STAGE) :
    RuntimeException("$code: $reason") {
    constructor(code: LCode, reason: String, stage: String = DEFAULT_STAGE) : this(code.name, reason, stage)

    init {
        require(code.startsWith("K_") || LCode.entries.any { it.name == code }) { "L · 지식 로더 코드가 아님: $code" }
    }

    /** L `admit` 의 재표기: parse 는 그대로, 나머지는 [stage] 로. */
    fun restaged(stage: String) = StrictFailure(code, reason, if (this.stage == "parse") "parse" else stage)

    companion object {
        const val DEFAULT_STAGE = "validation"
    }
}

internal fun fail(code: LCode, reason: String, stage: String = StrictFailure.DEFAULT_STAGE): Nothing =
    throw StrictFailure(code, reason, stage)

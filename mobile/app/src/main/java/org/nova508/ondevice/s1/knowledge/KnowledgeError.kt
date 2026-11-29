package org.nova508.ondevice.s1.knowledge

/**
 * D `KnowledgeV1Error(code, detail)`(knowledge_v1_validation.py :21). 코드는 `K_*` 만.
 * [excluded]: `K_INELIGIBLE_BUNDLE` 일 때 D `validate_entries` 셋째 반환값(항목 → 사유 목록, 사유는 검사 순서) —
 * D 대조 2판 `consumption.must_match.rejected` 가 대조한다(검증 규칙). 그 밖의 코드에서는 null.
 */
class KnowledgeError(val code: String, val detail: String, val excluded: Map<String, List<String>>? = null) :
    RuntimeException("$code: $detail") {
    init {
        require(code.startsWith("K_")) { "D 코드가 아님: $code" }
    }
}

internal fun kfail(code: String, detail: String): Nothing = throw KnowledgeError(code, detail)

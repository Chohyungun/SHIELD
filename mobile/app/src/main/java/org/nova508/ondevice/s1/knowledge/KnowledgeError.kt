package org.nova508.ondevice.s1.knowledge

/**
 * `knowledge_v1_validation.py`의 `KnowledgeV1Error`와 같은 `K_*` 코드를 쓴다.
 * `K_INELIGIBLE_BUNDLE`에서만 [excluded]에 항목별 사유 목록을 검사 순서대로 넣는다.
 */
class KnowledgeError(val code: String, val detail: String, val excluded: Map<String, List<String>>? = null) :
    RuntimeException("$code: $detail") {
    init {
        require(code.startsWith("K_")) { "지식 로더 코드가 아님: $code" }
    }
}

internal fun kfail(code: String, detail: String): Nothing = throw KnowledgeError(code, detail)

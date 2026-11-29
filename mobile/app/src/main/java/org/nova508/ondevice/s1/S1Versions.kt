package org.nova508.ondevice.s1

/**
 * S1 판본 상수 한 벌(검증 규칙). 다른 파일은 문자열을 다시 쓰지 않고 여기를 부른다.
 * 봉투 · 레코드는 언어모델 계약 v0.2(5a4f1ae, 검증 규칙 단계 B)만 받는다 — v0.1 봉투는 admission 3단계에서 `UNSUPPORTED_VERSION`.
 * D 지식 묶음 파일의 schema 문자열(`nova508.knowledge*.v1`)은 D pydantic 모델의 일부라 [org.nova508.ondevice.s1.knowledge.KnowledgeSchema] 에 둔다.
 */
object S1Versions {
    const val CALL = "nova508.llm.s1-call.v0.2"
    const val RECORD = "nova508.llm.analysis-local-record.v0.2"
    const val SNAPSHOT_PROFILE = "l-snapshot-token-preserving-v0.1"
    const val EVENT = "nova508.inspection_event.v0.2"
    const val READER_PROFILE = "nova508.s1.json-reader.v1"
    const val STUB_SET = "nova508.llm.s1-stub-set.v0.1"
    const val REQUEST = "nova508.phone_analysis.proposal.v1"
    const val ATTEMPT = "nova508.llm.s1-attempt.v2"
    const val VALIDATION = "nova508.llm.statement-validation.v2"
    const val DRAFT = "nova508.llm.statement-draft.proposal.v1"
    const val POLICY = "nova508.llm.statement-s1.v1"
    const val RETRIEVAL = "nova508.llm.synthetic-retrieval.v2"
    const val QUERY = "nova508.llm.retrieval-query.v1"
    const val CANONICALIZATION = "utf8_sorted_keys_compact_no_ascii_escape_no_normalization_v1"
}

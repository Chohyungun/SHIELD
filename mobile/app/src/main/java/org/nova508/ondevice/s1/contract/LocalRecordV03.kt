package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.core_r2.ValidatorIdentityR2
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.json.JObj

/**
 * 로컬 레코드 `nova508.llm.analysis-local-record.v0.3`(언어모델 a5b1146 `s1_phone_contract_v04`): 고정 v0.3 schema 검사와
 * 정상 · 차단 레코드 생성. v0.2 와 다른 것은 schema 의 상수 둘(판 문자열 · 검증기 계약 표지)과 admission 13단계의
 * 요청 검사 본문(코어 r2)뿐이라, 검사 · 생성 본문은 [LocalRecord] · [BlockedRecord] 것을 판을 고정해 부른다.
 * 이 입구는 v0.2 로 물러서지 않는다 — v0.2 레코드는 v0.3 schema 의 `schema_version` 상수에서 거부된다.
 */
object LocalRecordV03 {
    const val RECORD_VERSION = "nova508.llm.analysis-local-record.v0.3"
    const val VALIDATOR_CONTRACT_REF = ValidatorIdentityR2.CONTRACT_REF
    const val SCHEMA_NAME = "analysis_local_record_v03"

    fun validate(
        raw: ByteArray,
        artifacts: Map<String, ByteArray>,
        sealedRaw: ByteArray?,
        recordSchema: ContractSchema,
        callSchema: ContractSchema,
    ): JObj {
        require(recordSchema.name == SCHEMA_NAME) { "v0.3 검사에는 v0.3 schema 만" }
        return LocalRecord.validate(raw, artifacts, sealedRaw, recordSchema, callSchema)
    }

    fun build(f: LocalRecord.Fields): ByteArray = LocalRecord.build(f, RecordEdition.V03)

    fun buildBlocked(
        state: CState,
        storedEvent: ByteArray,
        trustedPins: TrustedPins,
        classMap: ClassMapArg,
        callRaw: ByteArray?,
        artifacts: Map<String, ByteArray>,
        usedRequestIds: Set<String>,
        phoneCallSchema: ContractSchema,
        requestArtifactId: String?,
        snapshotArtifactId: String?,
    ): BlockedRecord.Outcome = BlockedRecord.build(
        state, storedEvent, trustedPins, classMap, callRaw, artifacts, usedRequestIds, phoneCallSchema, requestArtifactId, snapshotArtifactId,
        RecordEdition.V03,
    )
}

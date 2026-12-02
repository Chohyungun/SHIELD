package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr

/**
 * 로컬 레코드의 두 판. 판마다 schema · 검증기 계약 표지 · admission 의 요청 검사 본문이 한 벌로 묶인다(언어모델 정본:
 * v0.2 = `s1_phone_contract_v02`, v0.3 = `s1_phone_contract_v04`). 값을 섞은 조합은 이 자료형으로 만들 수 없다.
 */
enum class RecordEdition(val recordVersion: String, val validatorContractRef: String, val schemaName: String) {
    V02(S1Versions.RECORD, LocalRecord.VALIDATOR_CONTRACT_REF, "analysis_local_record"),
    V03(LocalRecordV03.RECORD_VERSION, LocalRecordV03.VALIDATOR_CONTRACT_REF, LocalRecordV03.SCHEMA_NAME),
}

/** sha 를 먼저 대조한 schema 사본 셋([ContractSchema.load]). 이름이 판과 맞지 않으면 만들 수 없다. */
class RecordSchemas(private val v02: ContractSchema, private val v03: ContractSchema, val call: ContractSchema) {
    init {
        require(v02.name == RecordEdition.V02.schemaName && v03.name == RecordEdition.V03.schemaName && call.name == "phone_call") { "schema 이름이 판과 다르다" }
    }

    fun of(edition: RecordEdition): ContractSchema = when (edition) {
        RecordEdition.V02 -> v02
        RecordEdition.V03 -> v03
    }
}

/** 새 레코드를 만드는 쪽이 지금 신뢰하는 판과 검증기 소스 묶음 식별값. */
class ActiveRecord(val edition: RecordEdition, val validatorSha256: String)

/**
 * 저장된 레코드의 스키마 판별. 봉인 바이트를 대조하고 JSON을 읽어 `schema_version`을 확인한다.
 * 그 판의 고정 스키마에 맞는지 본 뒤 정규 바이트, 신원, Ref, 상태를 순서대로 검사한다.
 * 봉인이나 JSON 읽기 오류가 먼저면 그대로 보고한다. 읽을 수 있지만 판이 빠졌거나 알 수 없으면
 * `TYPE_MISMATCH`/local_record다. 판을 고른 뒤에는 그 판의 검사 결과를 반환한다.
 */
object RecordVersions {
    const val ACTIVE_MISMATCH = "S1C_ACTIVE_CONTRACT"

    class Checked(val edition: RecordEdition, val record: JObj)

    fun edition(raw: ByteArray, sealedRaw: ByteArray? = null): RecordEdition {
        if (sealedRaw != null && !raw.contentEquals(sealedRaw)) fail(LCode.INPUT_INVALID, "sealed record is immutable", LocalRecord.STAGE)
        val version = ((LJson.read(raw) as? JObj)?.get("schema_version") as? JStr)?.value
        return RecordEdition.values().firstOrNull { it.recordVersion == version }
            ?: fail(LCode.TYPE_MISMATCH, "unknown record version", LocalRecord.STAGE)
    }

    fun validate(raw: ByteArray, artifacts: Map<String, ByteArray>, sealedRaw: ByteArray?, schemas: RecordSchemas): Checked {
        val edition = edition(raw, sealedRaw)
        val record = when (edition) {
            RecordEdition.V02 -> LocalRecord.validate(raw, artifacts, sealedRaw, schemas.of(RecordEdition.V02), schemas.call)
            RecordEdition.V03 -> LocalRecordV03.validate(raw, artifacts, sealedRaw, schemas.of(RecordEdition.V03), schemas.call)
        }
        return Checked(edition, record)
    }

    /**
     * 새로 만든 레코드에만 거는 조건: 판이 지금 조합의 판이고, 레코드의 검증기 식별값이 지금 신뢰하는 소스 묶음 값이다.
     * 저장된 옛 레코드에는 걸지 않는다(옛 값은 연결된 실제 VALIDATION 과의 일치로만 본다). 어긋나면 앱 연결 오류로 본다.
     */
    fun requireActive(checked: Checked, active: ActiveRecord) {
        if (checked.edition != active.edition) throw S1CFailure(ACTIVE_MISMATCH, "record edition ${checked.edition} is not the active ${active.edition}")
        if ((checked.record["validator_artifact_sha256"] as? JStr)?.value != active.validatorSha256) {
            throw S1CFailure(ACTIVE_MISMATCH, "record validator identity differs from the trusted source set")
        }
    }
}

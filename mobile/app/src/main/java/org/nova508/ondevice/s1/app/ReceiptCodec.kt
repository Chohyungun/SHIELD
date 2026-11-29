package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.PhoneContract
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.pipeline.Receipt

/**
 * 영수증 행의 `receipt` BLOB(C 정의, 언어모델 계약 밖): 영수증 필드의 정규 JSON 바이트. 스키마 이름 `nova508.c.s1-receipt.v1`.
 * fallback 영수증은 그 행의 artifact 가 L 꼴 서식 영수증 본문(`{request_id, mode, valid, validation_sha256}`)이고 본문 · 서식 ·
 * 서식 VALIDATION · 조회 바이트는 blob 이다.
 */
object ReceiptCodec {
    const val SCHEMA = "nova508.c.s1-receipt.v1"

    private fun s(v: String?) = v?.let { JStr(it) } ?: JNull

    fun bytes(r: Receipt): ByteArray = PhoneContract.canonicalBytes(
        J.obj(
            "schema" to JStr(SCHEMA),
            "request_id" to JStr(r.requestId),
            "sequence" to J.int(r.sequence.toLong()),
            "operation" to JStr(r.operation),
            "result" to JStr(r.result),
            "artifact_id" to s(r.artifactId),
            "artifact_sha256" to s(r.artifactSha256),
            "artifact_size" to (r.artifactSize?.let { J.int(it) } ?: JNull),
            "missing_reason" to s(r.missingReason),
            "error_code" to s(r.errorCode),
            "recorded_at" to JStr(r.recordedAt),
            "event_source" to s(r.eventSource),
            "linked_sizes" to J.obj(r.linkedSizes.map { (sha, size) -> sha to J.int(size) }),
        ),
    )

    fun linkedSizes(raw: ByteArray): Map<String, Long> {
        val sizes = (LJson.read(raw) as JObj)["linked_sizes"] as? JObj ?: return emptyMap()
        return sizes.members.associate { (sha, size) -> sha to (size as org.nova508.ondevice.s1.json.JNum).bigInteger().longValueExact() }
    }

    /** 봉인 레코드가 가리키는 blob sha(사건 본문 + Ref 9개 중 null 아닌 것). */
    fun refShas(record: ByteArray): Set<String> {
        val r = LJson.read(record) as JObj
        return (listOf("event_body") + LocalRecord.REF_NAMES).mapNotNull { k -> ((r[k] as? JObj)?.get("sha256") as? JStr)?.value }.toSet()
    }

    /**
     * fallback 영수증 행이 가리키는 blob: 영수증 본문 → 그 `validation_sha256`(서식 VALIDATION) → VALIDATION 의 `raw_output_sha256`(서식) ·
     * `retrieval_result_sha256`(검증에 쓴 조회). 읽지 못한 고리는 건너뛴다(목록용).
     */
    fun fallbackShas(receiptRow: ByteArray, read: (String) -> ByteArray?): Set<String> {
        val out = LinkedHashSet<String>()
        val body = ((LJson.read(receiptRow) as JObj)["artifact_sha256"] as? JStr)?.value ?: return out
        out += body
        val validation = ((read(body)?.let { LJson.read(it) } as? JObj)?.get("validation_sha256") as? JStr)?.value ?: return out
        out += validation
        val v = read(validation)?.let { LJson.read(it) } as? JObj ?: return out
        for (k in listOf("raw_output_sha256", "retrieval_result_sha256")) (v[k] as? JStr)?.value?.let { out += it }
        return out
    }
}

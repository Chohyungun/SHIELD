package org.nova508.ondevice.s1.pipeline

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.contract.ActiveRecord
import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.RecordSchemas
import org.nova508.ondevice.s1.contract.RecordVersions
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr

/**
 * 영수증 한 줄(미니스펙 §9-3 `receipts` 열). 추가만 한다. [operation] 은 persist · readback · fallback, [result] 는 pass · fail.
 */
data class Receipt(
    val requestId: String,
    val sequence: Int,
    val operation: String,
    val result: String,
    val artifactId: String?,
    val artifactSha256: String?,
    val artifactSize: Long?,
    val missingReason: String?,
    val errorCode: String?,
    val recordedAt: String,
    /** 사건 검출 원천 표지(검증 규칙: 재생 검출기 사건이면 "[합성] 재생 검출기"). 레코드 바이트(L schema)에는 들어가지 않는다. */
    val eventSource: String? = null,
    /** C 영수증 부가정보: fallback 연결의 기대 크기. L 영수증 본문/레코드에는 넣지 않는다. */
    val linkedSizes: Map<String, Long> = emptyMap(),
)

/**
 * 로컬 레코드 저장소(미니스펙 §9-2 (B), §9-3). Android 구현은 `s1_analysis.db` 판 1 + 앱 전용 폴더 blob 이고(⑩),
 * JVM 시험은 메모리 가짜를 쓴다. 이 인터페이스는 **순서 규칙을 갖지 않는다** — 순서는 [RecordSealer] 가 정한다.
 */
interface RecordStore {
    /** 이 request_id 가 예약 · 봉인된 적이 있는가(admission 6단계 재사용 검사의 입력). */
    fun requestIdKnown(requestId: String): Boolean

    /** `reservations` PK 삽입. 이미 있으면 false(ID 원자 예약). */
    fun reserve(requestId: String, eventId: String, parentRequestId: String?, reservedAt: String): Boolean

    /** 내용 주소 blob 쓰기(임시 → sync → rename). 이미 있으면 다시 읽어 sha 를 확인한다. 돌려주는 값은 저장된 바이트의 sha256. */
    fun putBlob(raw: ByteArray): String

    fun readBlob(sha256: String): ByteArray?

    /** **한 트랜잭션**: `records` 삽입 + 예약 sealed + persist 영수증. 실패하면 셋 다 남지 않는다. */
    fun seal(requestId: String, eventId: String, createdAt: String, record: ByteArray, persist: Receipt)

    fun readRecord(requestId: String): ByteArray?

    fun appendReceipt(receipt: Receipt)

    fun receipts(requestId: String): List<Receipt>
}

/**
 * 봉인 순서(§9-3): 예약 → blob → 레코드 검사(판별 읽기 [RecordVersions.validate] + 지금 조합의 판 · 검증기 식별값) → 한 트랜잭션 봉인 → 재조회 영수증.
 * "저장 완료" 는 readback 통과 영수증이 있을 때만 참이다([isSaved]). 중간 실패는 고아 blob · `reserved` 예약을 남길 수 있고
 * 그것은 허용한다(봉인 없는 완료 표시는 금지). 저장 계열 실패는 C 진단 `S1C_STORE_*` 다(L 코드로 꾸미지 않는다, §8-2).
 */
class RecordSealer(
    private val store: RecordStore,
    private val clock: () -> String,
    private val schemas: RecordSchemas,
    /** 새 레코드가 지켜야 하는 판과 검증기 소스 묶음 식별값. */
    private val active: ActiveRecord,
    /** 영수증의 사건 검출 원천 표지([Receipt.eventSource]). */
    private val eventSource: String? = null,
) {
    data class ReadbackFailure(val code: String, val ref: String, val detail: String, val receiptWriteFailed: Boolean = false)
    var lastReadbackFailure: ReadbackFailure? = null
        private set
    sealed class Outcome {
        data class Saved(val requestId: String, val recordSha256: String) : Outcome()
        data class NotConfirmed(val requestId: String, val code: String, val failure: ReadbackFailure) : Outcome()
    }

    fun seal(requestId: String, eventId: String, parentRequestId: String?, createdAt: String, record: ByteArray, artifacts: Map<String, ByteArray>): Outcome {
        if (!store.reserve(requestId, eventId, parentRequestId, clock())) throw S1CFailure(S1C.STORE_ID_CONFLICT, requestId)
        for ((id, raw) in artifacts) {
            val sha = try {
                store.putBlob(raw)
            } catch (e: Exception) {
                throw S1CFailure(S1C.STORE_PERSIST, "blob $id: ${e.javaClass.simpleName}")
            }
            if (sha != Hex.sha256(raw)) throw S1CFailure(S1C.STORE_PERSIST, "blob $id sha mismatch")
        }
        RecordVersions.requireActive(RecordVersions.validate(record, artifacts, null, schemas), active)
        val recordSha = Hex.sha256(record)
        val persist = Receipt(requestId, nextSequence(requestId), "persist", "pass", requestId, recordSha, record.size.toLong(), null, null, clock(), eventSource)
        try {
            store.seal(requestId, eventId, createdAt, record, persist)
        } catch (e: Exception) {
            throw S1CFailure(S1C.STORE_PERSIST, "seal: ${e.javaClass.simpleName}")
        }
        return if (readback(requestId)) Outcome.Saved(requestId, recordSha) else Outcome.NotConfirmed(requestId, S1C.STORE_READBACK, requireNotNull(lastReadbackFailure))
    }

    /** 재조회: 봉인 레코드 sha = persist 영수증 sha, null 이 아닌 Ref 마다 blob 의 sha · 크기. 결과를 readback 영수증으로 추가한다. */
    fun readback(requestId: String): Boolean {
        lastReadbackFailure = null
        var persisted: Receipt? = null
        var sequence = 1
        var missing: String? = null
        var currentRef = "receipts"
        var operation = "receipts"
        try {
            val receipts = store.receipts(requestId)
            sequence = (receipts.maxOfOrNull { it.sequence } ?: 0) + 1
            persisted = receipts.filter { it.operation == "persist" && it.result == "pass" }.maxByOrNull { it.sequence }
            currentRef = "record"; operation = "readRecord"
            val record = store.readRecord(requestId)
            if (persisted == null || record == null || Hex.sha256(record) != persisted.artifactSha256 || record.size.toLong() != persisted.artifactSize) {
                missing = "record"
            } else {
                val r = LJson.read(record) as JObj
                for (k in listOf("event_body") + LocalRecord.REF_NAMES) {
                    val ref = r[k]
                    if (ref == null || ref is JNull) continue
                    ref as JObj
                    val sha = (ref["sha256"] as JStr).value
                    currentRef = k; operation = "readBlob"
                    val blob = store.readBlob(sha)
                    if (blob == null || Hex.sha256(blob) != sha || blob.size.toBigInteger() != (ref["size_bytes"] as JNum).bigInteger()) {
                        missing = k
                        break
                    }
                }
            }
        } catch (e: Exception) {
            missing = currentRef
            lastReadbackFailure = ReadbackFailure(S1C.STORE_READBACK, currentRef, "$operation ${e.javaClass.simpleName}")
        }
        val pass = missing == null
        if (!pass && lastReadbackFailure == null) lastReadbackFailure = ReadbackFailure(S1C.STORE_READBACK, missing!!, "missing or mismatched stored bytes")
        val receipt = Receipt(
            requestId, sequence, "readback", if (pass) "pass" else "fail", requestId, persisted?.artifactSha256,
            persisted?.artifactSize, missing, if (pass) null else S1C.STORE_READBACK, clock(), eventSource,
        )
        try {
            store.appendReceipt(receipt)
        } catch (e: Exception) {
            val before = lastReadbackFailure
            lastReadbackFailure = ReadbackFailure(S1C.STORE_READBACK, before?.ref ?: "readback_receipt",
                listOfNotNull(before?.detail, "appendReceipt ${e.javaClass.simpleName}").joinToString("; "), true)
            // pass 영수증 쓰기 실패도 fail로 남기려 시도한다. 이 쓰기까지 막혀도 메모리 결과는 남는다.
            if (pass) try {
                store.appendReceipt(receipt.copy(sequence = nextSequence(requestId), result = "fail", missingReason = "readback_receipt", errorCode = S1C.STORE_READBACK))
            } catch (_: Exception) { /* 실패 결과는 lastReadbackFailure로 호출자에게 전달한다. */ }
        }
        return lastReadbackFailure == null
    }

    /** 화면의 "저장 완료" 조건: readback 통과 영수증이 있다. */
    fun isSaved(requestId: String): Boolean = store.receipts(requestId).filter { it.operation == "readback" }.maxByOrNull { it.sequence }?.result == "pass"

    private fun nextSequence(requestId: String) = (store.receipts(requestId).maxOfOrNull { it.sequence } ?: 0) + 1
}

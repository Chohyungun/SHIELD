package org.nova508.ondevice.demo.delivery

import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.s1.json.*
import java.net.SocketTimeoutException
import java.security.MessageDigest
import java.time.OffsetDateTime
import java.time.Instant
import java.time.ZoneOffset
import java.util.concurrent.atomic.AtomicBoolean

enum class DeliveryState { SENDING, UNCERTAIN, SETTINGS_REQUIRED, QUARANTINED, ACKED }
enum class DeliveryReason {
    BUSY, INELIGIBLE, LOCAL_TOO_LARGE, BODY_CHANGED, ATTEMPT_LIMIT, INTERRUPTED,
    AUTH, CONFLICT, TOO_LARGE, INVALID_EVENT, SERVER, UNEXPECTED_HTTP, BAD_RECEIPT, TIMEOUT, NETWORK, STORAGE,
}
data class ServerReceipt(val eventId: String, val status: String, val serverSeq: Long, val bodySha256: String, val receivedAt: String)
data class DeliveryRecord(
    val eventId: String, val localBodySha256: String, val attempts: Int, val state: DeliveryState,
    val httpStatus: Int? = null, val reason: DeliveryReason? = null, val receipt: ServerReceipt? = null,
)
data class DeliveryStart(val record: DeliveryRecord?, val claimed: Boolean)
data class DeliveryResult(val record: DeliveryRecord? = null, val problem: DeliveryReason? = null)

/** begin은 시도 횟수와 sending을 HTTP보다 먼저 커밋한다. finish는 ack와 영수증을 함께 커밋한다. */
interface DeliveryStore {
    fun get(id: String): DeliveryRecord?
    /** 현재 bytes의 SHA를 첫 전송의 고정값과 대조한다. null은 본문 없음, 확인 실패는 예외다. */
    fun verifyBody(id: String, sha: String?): DeliveryRecord?
    fun begin(id: String, sha: String): DeliveryStart
    fun finish(record: DeliveryRecord)
    fun recoverSending()
}

object DeliveryRules {
    const val MAX_WIRE_BYTES = 64 * 1024
    const val MAX_RECEIPT_BYTES = 16 * 1024
    /** 목록 · 전송에 허용하는 출처(단계 E). AI Hub 출처와 그 밖의 값은 넣지 않는다. */
    val SENDABLE_ORIGINS = setOf("synthetic", "own_capture")
    fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    /** 상태·JSON 자격과 무관하게 먼저 비교한다. 고정 SHA·시도·과거 영수증은 보존한다. */
    fun verifyBody(old: DeliveryRecord?, sha: String?): DeliveryRecord? =
        if (old != null && old.localBodySha256 != sha)
            old.copy(state = DeliveryState.QUARANTINED, reason = DeliveryReason.BODY_CHANGED)
        else old

    fun begin(old: DeliveryRecord?, id: String, sha: String, anySending: Boolean): DeliveryStart {
        val checked = verifyBody(old, sha)
        if (checked != old) return DeliveryStart(checked, false)
        if (old?.state in setOf(DeliveryState.ACKED, DeliveryState.QUARANTINED, DeliveryState.SENDING))
            return DeliveryStart(old, false)
        if (anySending) return DeliveryStart(old, false)
        if (old != null && old.attempts == Int.MAX_VALUE)
            return DeliveryStart(old.copy(state = DeliveryState.QUARANTINED,
                reason = DeliveryReason.ATTEMPT_LIMIT), false)
        return DeliveryStart(DeliveryRecord(id, sha, (old?.attempts ?: 0) + 1, DeliveryState.SENDING), true)
    }

    fun receipt(reply: HttpReply, id: String): ServerReceipt {
        require(reply.body.size <= MAX_RECEIPT_BYTES)
        val obj = StrictJsonReader.read(reply.body) as? JObj ?: error("receipt object")
        fun str(key: String) = (obj[key] as? JStr)?.value ?: error("receipt string")
        val status = str("status")
        require(status == if (reply.code == 201) "created" else "duplicate")
        require(str("event_id") == id)
        val seq = obj["server_seq"] as? JNum ?: error("receipt sequence")
        require(seq.isInt)
        val number = seq.lexeme.toLong()
        require(number > 0)
        val sha = str("body_sha256")
        require(Regex("^[0-9a-f]{64}$").matches(sha))
        val at = str("received_at")
        require(Regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]{1,9})?(Z|[+-][0-9]{2}:[0-9]{2})$").matches(at))
        require(OffsetDateTime.parse(at).year in 1..9999)
        return ServerReceipt(id, status, number, sha, at)
    }
}

/** 한 번의 사용자 동작당 선택한 사건 하나. 예외·HTTP 본문은 상태/로그/UI에 보관하지 않는다. */
class DeliverySender(
    private val store: DeliveryStore,
    private val readBody: (String) -> ByteArray?,
    private val http: (LoopbackConnection, ByteArray) -> HttpReply,
    private val now: () -> String = { InspectionEvent.timestamp(Instant.now(), ZoneOffset.UTC) },
) {
    private val active = AtomicBoolean(false)

    /** 상태 조회도 현재 큐 bytes를 검사한다. 읽기/격리 저장 실패 때 과거 ACKED를 반환하지 않는다. */
    fun inspect(id: String): DeliveryRecord? = store.verifyBody(id, readBody(id)?.let { DeliveryRules.sha256(it) })

    fun send(id: String, connection: LoopbackConnection): DeliveryResult {
        if (!active.compareAndSet(false, true)) return DeliveryResult(problem = DeliveryReason.BUSY)
        try {
            val raw = try { readBody(id)?.copyOf() } catch (_: Exception) { return DeliveryResult(problem = DeliveryReason.STORAGE) }
            val sha = raw?.let { DeliveryRules.sha256(it) }
            val checked = try { store.verifyBody(id, sha) }
                catch (_: Exception) { return DeliveryResult(problem = DeliveryReason.STORAGE) }
            if (checked?.state in setOf(DeliveryState.ACKED, DeliveryState.QUARANTINED, DeliveryState.SENDING))
                return DeliveryResult(checked, if (checked?.state == DeliveryState.SENDING) DeliveryReason.BUSY else null)
            if (raw == null) return DeliveryResult(problem = DeliveryReason.INELIGIBLE)
            if (raw.size > DeliveryRules.MAX_WIRE_BYTES) return DeliveryResult(problem = DeliveryReason.LOCAL_TOO_LARGE)
            val text: String
            val sentAt: String
            try {
                sentAt = now()
                text = StrictJsonReader.decodeUtf8(raw)
                val obj = StrictJsonReader.read(raw) as JObj
                require((obj["schema_version"] as? JStr)?.value == InspectionEvent.SCHEMA)
                require((obj["event_id"] as? JStr)?.value == id)
                require((obj["data_origin"] as? JStr)?.value in DeliveryRules.SENDABLE_ORIGINS)
                val transfer = obj["transfer"] as JObj
                require((transfer["policy"] as? JStr)?.value == "metadata")
                require((transfer["uploads"] as JArr).items.isEmpty())
                // 판·생산 본문 형식과 전송 뒤 64 KiB 한도를 예약 전에 검사한다.
                val probe = InspectionEvent.withDelivery(text, Int.MAX_VALUE, sentAt, "post_landing_sync")
                if (probe.toByteArray(Charsets.UTF_8).size > DeliveryRules.MAX_WIRE_BYTES)
                    return DeliveryResult(problem = DeliveryReason.LOCAL_TOO_LARGE)
            } catch (_: Exception) { return DeliveryResult(problem = DeliveryReason.INELIGIBLE) }
            val start = try { store.begin(id, requireNotNull(sha)) }
                catch (_: Exception) { return DeliveryResult(problem = DeliveryReason.STORAGE) }
            if (!start.claimed) return DeliveryResult(start.record,
                if (start.record == null || start.record.state == DeliveryState.SENDING) DeliveryReason.BUSY else null)
            val sending = requireNotNull(start.record)
            val finished = try {
                val wire = InspectionEvent.withDelivery(text, sending.attempts, sentAt, "post_landing_sync").toByteArray(Charsets.UTF_8)
                check(wire.size <= DeliveryRules.MAX_WIRE_BYTES)
                classify(sending, http(connection, wire))
            } catch (_: SocketTimeoutException) { sending.copy(state = DeliveryState.UNCERTAIN, reason = DeliveryReason.TIMEOUT) }
              catch (_: Exception) { sending.copy(state = DeliveryState.UNCERTAIN, reason = DeliveryReason.NETWORK) }
            // HTTP를 기다리는 사이 본문이 바뀌었어도 과거 영수증을 현재 ACKED로 돌려주지 않는다.
            return try { store.finish(finished); DeliveryResult(inspect(id)) }
            catch (_: Exception) { DeliveryResult(problem = DeliveryReason.STORAGE) }
        } finally { active.set(false) }
    }

    private fun classify(row: DeliveryRecord, reply: HttpReply): DeliveryRecord {
        if (reply.code == 201 || reply.code == 200) {
            return try { row.copy(state = DeliveryState.ACKED, httpStatus = reply.code, receipt = DeliveryRules.receipt(reply, row.eventId)) }
            catch (_: Exception) { row.copy(state = DeliveryState.UNCERTAIN, httpStatus = reply.code, reason = DeliveryReason.BAD_RECEIPT) }
        }
        val (state, reason) = when (reply.code) {
            401, 403 -> DeliveryState.SETTINGS_REQUIRED to DeliveryReason.AUTH
            409 -> DeliveryState.QUARANTINED to DeliveryReason.CONFLICT
            413 -> DeliveryState.QUARANTINED to DeliveryReason.TOO_LARGE
            422 -> DeliveryState.QUARANTINED to DeliveryReason.INVALID_EVENT
            in 500..599 -> DeliveryState.UNCERTAIN to DeliveryReason.SERVER
            else -> DeliveryState.UNCERTAIN to DeliveryReason.UNEXPECTED_HTTP
        }
        return row.copy(state = state, httpStatus = reply.code, reason = reason)
    }
}

package org.nova508.ondevice.demo.delivery

import org.json.JSONObject
import org.nova508.ondevice.events.InspectionEvent

object DeliveryView {
    fun canSend(row: DeliveryRecord?) = row == null || row.state in setOf(DeliveryState.UNCERTAIN, DeliveryState.SETTINGS_REQUIRED)
    fun reason(reason: DeliveryReason?): String = when (reason) {
        null -> ""
        DeliveryReason.BUSY -> "다른 전송이 진행 중입니다."
        DeliveryReason.INELIGIBLE -> "선택한 사건이 합성 v0.2 저장 본문인지 확인하세요."
        DeliveryReason.LOCAL_TOO_LARGE -> "전송 크기 제한 초과로 요청하지 않았습니다."
        DeliveryReason.TOO_LARGE -> "전송 크기 제한 초과. 격리된 사건은 다시 보내지 않습니다."
        DeliveryReason.BODY_CHANGED -> "저장 본문 변경·누락 감지. 현재 본문 수신 미확인 · 격리 · 재전송 금지."
        DeliveryReason.ATTEMPT_LIMIT -> "시도 횟수 상한. 전송을 격리했습니다."
        DeliveryReason.INTERRUPTED -> "종료 중 전송은 수신 여부가 불확실합니다. 같은 사건을 수동 재시도하세요."
        DeliveryReason.AUTH -> "포트·토큰·서버 허용 설정을 확인한 뒤 수동 재시도하세요."
        DeliveryReason.CONFLICT -> "같은 사건 ID의 본문 충돌. 전송을 격리했습니다."
        DeliveryReason.INVALID_EVENT -> "스키마·등록 맵 확인 필요. 전송을 격리했습니다."
        DeliveryReason.SERVER -> "서버 오류. 수신 여부를 확인하지 못했습니다. 수동 재시도가 가능합니다."
        DeliveryReason.UNEXPECTED_HTTP, DeliveryReason.BAD_RECEIPT -> "정상 영수증을 확인하지 못했습니다. 수동 재시도가 가능합니다."
        DeliveryReason.TIMEOUT, DeliveryReason.NETWORK -> "응답을 확인하지 못했습니다. 수동 재시도가 가능합니다."
        DeliveryReason.STORAGE -> "전달 상태 저장 실패. 앱 재실행 후 상태를 확인하세요."
    }
    fun render(row: DeliveryRecord?): String {
        val state = when (row?.state) {
            null -> "미전송"
            DeliveryState.SENDING -> "전송 중 · 수신 미확인"
            DeliveryState.UNCERTAIN -> "수신 미확인 · 수동 재시도 가능"
            DeliveryState.SETTINGS_REQUIRED -> "설정 확인 대기"
            DeliveryState.QUARANTINED -> "격리 · 재전송 금지"
            DeliveryState.ACKED -> "수신 완료"
        }
        return buildString {
            append("서버 수신: $state\n시도: ${row?.attempts ?: 0}")
            row?.httpStatus?.let { append(" · HTTP $it") }
            row?.reason?.let { append("\n${reason(it)}") }
            row?.let { append("\n전송 기준 본문 SHA: ${it.localBodySha256}") }
            row?.receipt?.let {
                val label = if (row.reason == DeliveryReason.BODY_CHANGED) "과거 영수증 (변경 전 본문)" else "영수증"
                append("\n$label: ${it.status} · server_seq ${it.serverSeq}\n수신 시각: ${it.receivedAt}")
                append("\n서버 정규 본문 SHA: ${it.bodySha256}")
            }
            append("\n보고서 준비: 미확인 · 알림: 미확인")
        }
    }
}

data class DemoEventChoice(val id: String, val detections: Int, val held: Boolean, val integrityIssue: Boolean = false,
    val ownCapture: Boolean = false) {
    override fun toString() = if (integrityIssue) "$id · 본문 변경 격리 · 이전 전송 이력"
        else "$id · 검출 $detections · ${if (held) "보류" else "보류 없음"}${if (ownCapture) " · 직접 촬영" else ""}"
}

object DemoEvents {
    fun choices(session: String?, bodies: Map<String, ByteArray>, records: List<DeliveryRecord> = emptyList()): List<DemoEventChoice> {
        val changed = records.filter { it.reason == DeliveryReason.BODY_CHANGED }.map { it.eventId }.toSet()
        val current = if (session == null) emptyList() else bodies.mapNotNull { (id, raw) ->
            if (id in changed) return@mapNotNull null
            try {
                val o = JSONObject(raw.toString(Charsets.UTF_8))
                val origin = o.getString("data_origin")
                if (o.getString("event_id") != id || o.getString("schema_version") != InspectionEvent.SCHEMA ||
                    origin !in DeliveryRules.SENDABLE_ORIGINS || o.getJSONObject("capture").getString("media_ref") != session) null
                else DemoEventChoice(id, o.getJSONArray("detections").length(), o.getJSONObject("hold").getBoolean("flag"),
                    ownCapture = origin == "own_capture")
            } catch (_: Exception) { null }
        }
        return current + changed.map { DemoEventChoice(it, 0, false, integrityIssue = true) }
    }
}

package org.nova508.ondevice.demo

import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.EventGoldenV02ProducerTest
import org.nova508.ondevice.demo.delivery.*
import org.json.JSONObject

class DeliveryViewTest {
    @Test fun receiptIsNotAReportOrNotificationConfirmation() {
        val receipt = ServerReceipt("id", "duplicate", 7, "b".repeat(64), "2026-11-25T00:00:00Z")
        val text = DeliveryView.render(DeliveryRecord("id", "a".repeat(64), 2, DeliveryState.ACKED, 200, receipt = receipt))
        assertTrue(text.contains("수신 완료"))
        assertTrue(text.contains("보고서 준비: 미확인"))
        assertTrue(text.contains("알림: 미확인"))
        assertTrue(text.contains("서버 정규 본문 SHA"))
        assertTrue(text.contains("전송 기준 본문 SHA"))
    }

    @Test fun changedBodyShowsOldReceiptAsHistoryOnly() {
        val receipt = ServerReceipt("id", "created", 7, "b".repeat(64), "2026-11-25T00:00:00Z")
        val row = DeliveryRecord("id", "a".repeat(64), 1, DeliveryState.QUARANTINED, 201,
            DeliveryReason.BODY_CHANGED, receipt)
        val text = DeliveryView.render(row)
        assertFalse(text.contains("서버 수신: 수신 완료"))
        assertTrue(text.contains("현재 본문 수신 미확인"))
        assertTrue(text.contains("과거 영수증 (변경 전 본문)"))
        assertTrue(text.contains(receipt.bodySha256))
        assertTrue(text.contains("전송 기준 본문 SHA"))
        assertFalse(DeliveryView.canSend(row))
    }

    @Test fun changedHistoryStaysSelectableWhenJsonOrSessionIsGone() {
        val changed = DeliveryRecord("changed", "a".repeat(64), 1, DeliveryState.QUARANTINED,
            reason = DeliveryReason.BODY_CHANGED)
        for (bodies in listOf(mapOf("changed" to "{".toByteArray()), emptyMap())) {
            val choices = DemoEvents.choices(null, bodies, listOf(changed))
            assertEquals(listOf("changed"), choices.map { it.id })
            assertTrue(choices.single().integrityIssue)
            assertTrue(choices.single().toString().contains("본문 변경 격리"))
            assertFalse(choices.single().toString().contains("검출 0"))
        }
    }

    @Test fun retryAndQuarantineAreDistinct() {
        assertTrue(DeliveryView.canSend(null))
        for (state in DeliveryState.entries) {
            val row = DeliveryRecord("id", "a".repeat(64), 1, state)
            assertEquals(state in setOf(DeliveryState.UNCERTAIN, DeliveryState.SETTINGS_REQUIRED), DeliveryView.canSend(row))
        }
        assertTrue(DeliveryView.reason(DeliveryReason.INTERRUPTED).contains("수동"))
        assertTrue(DeliveryView.reason(DeliveryReason.CONFLICT).contains("충돌"))
    }

    @Test fun chooserIncludesOnlyTheRequestedV02SessionOfAllowedOrigins() {
        val obj = JSONObject(EventGoldenV02ProducerTest().buildCase("G-E1-001-01.json").stored)
        val session = "demo-test-session"
        obj.getJSONObject("capture").put("media_ref", session)
        val bytes = obj.toString().toByteArray()
        val id = obj.getString("event_id")
        fun origin(value: String) = JSONObject(bytes.toString(Charsets.UTF_8)).put("data_origin", value).toString().toByteArray()
        val synthetic = DemoEvents.choices(session, mapOf(id to bytes))
        assertEquals(listOf(id), synthetic.map { it.id })
        assertFalse(synthetic.single().ownCapture)
        assertFalse(synthetic.single().toString().contains("직접 촬영"))
        assertTrue(DemoEvents.choices("other", mapOf(id to bytes)).isEmpty())
        // 단계 E: 직접 촬영 사건은 목록에 나오고 그렇게 표시된다.
        val own = DemoEvents.choices(session, mapOf(id to origin("own_capture")))
        assertEquals(listOf(id), own.map { it.id })
        assertTrue(own.single().ownCapture)
        assertTrue(own.single().toString().contains("직접 촬영"))
        // AI Hub 출처와 모르는 출처, 옛 판은 계속 숨긴다.
        for (bad in listOf(origin("aihub_71447"), origin("field"), origin(""),
            bytes.toString(Charsets.UTF_8).replace("v0.2", "v0").toByteArray())) {
            assertTrue(DemoEvents.choices(session, mapOf(id to bad)).isEmpty())
        }
    }
}

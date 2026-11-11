package org.nova508.ondevice

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.Detection

class InspectionEventTest {
    private fun body(source: String = "phone_camera_handheld", hold: List<String> = emptyList()) =
        InspectionEvent.body(
            eventId = "0f6b1c2e-6a8e-4d0a-9c1b-2f3e4d5a6b7c", dataOrigin = "synthetic", siteId = "silo-1",
            deviceId = "dev-test", appVersion = "0.1.0",
            capture = InspectionEvent.Capture("2026-10-24T13:00:00.000+09:00", source, "Z1", frameIndex = 7),
            image = InspectionEvent.Image("a".repeat(64), 4032, 1816, "image/jpeg", 1000),
            model = JSONObject().put("model_id", "m"), scoreThreshold = 0.25, nmsIou = 0.7, maxDet = 100,
            detections = listOf(Detection(3, 2, 0.9, 10.0, 20.0, 30.0, 40.0)), classIdOf = { it + 100 },
            holdReasons = hold,
        )

    @Test fun bodyHasNoDeliveryAndCarriesFields() {
        val b = body()
        assertFalse(b.has("delivery"))
        assertEquals("nova508.inspection_event.v0", b.getString("schema_version"))
        val d = b.getJSONArray("detections").getJSONObject(0)
        assertEquals(102, d.getInt("class_id"))
        assertEquals(30.0, d.getJSONArray("bbox_xywh").getDouble(2), 0.0)
        assertFalse(b.getJSONObject("hold").getBoolean("flag"))
    }

    @Test fun deliveryAddedWithoutChangingBody() {
        val stored = body(hold = listOf("blur")).toString()
        val sent = InspectionEvent.withDelivery(stored, 2, "2026-10-24T13:10:00+09:00", "post_landing_sync")
        assertEquals("post_landing_sync", sent.getJSONObject("delivery").getString("channel"))
        sent.remove("delivery")
        assertTrue(Fixtures.same(sent, JSONObject(stored)))
        assertTrue(JSONObject(stored).getJSONObject("hold").getBoolean("flag"))
    }

    @Test fun rejectsUnknownValues() {
        assertThrows(IllegalArgumentException::class.java) { body(source = "drone_stream") }
        assertThrows(IllegalArgumentException::class.java) { body(hold = listOf("rain")) }
        assertThrows(IllegalArgumentException::class.java) {
            InspectionEvent.withDelivery(body().toString(), 1, "t", "wifi")
        }
    }
}

package org.nova508.ondevice

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.model.ClassMaps
import java.time.Instant
import java.time.ZoneOffset

class InspectionEventTest {
    private fun body(source: String = "phone_camera_handheld", hold: List<String> = emptyList()) =
        InspectionEvent.body(
            eventId = "0f6b1c2e-6a8e-4d0a-9c1b-2f3e4d5a6b7c", dataOrigin = "synthetic", siteId = "silo-1",
            deviceId = "dev-test", appVersion = "0.1.0",
            capture = InspectionEvent.Capture(
                at = Instant.parse("2026-10-24T04:00:00Z"),
                offset = ZoneOffset.ofHours(9),
                source = source,
                zoneId = "Z1",
                frameIndex = 7,
            ),
            image = InspectionEvent.Image("a".repeat(64), 4032, 1816, "image/jpeg", 1000),
            model = InspectionEvent.ModelRef(
                modelId = "m",
                modelVersion = "test-v1",
                artifactSha256 = "b".repeat(64),
                precision = "fp32",
                inputW = 640,
                inputH = 640,
                runtime = "test",
                delegate = "cpu",
                classMapVersion = ClassMaps.SYNTH_CMAP_0.version,
            ),
            postprocess = InspectionEvent.Postprocess(scoreThreshold = 0.25, nmsIou = 0.7, maxDet = 100),
            detections = listOf(Detection(3, 2, 0.9, 10.0, 20.0, 30.0, 40.0)),
            classMap = ClassMaps.SYNTH_CMAP_0,
            holdReasons = hold,
        )

    @Test fun bodyHasNoDeliveryAndCarriesFields() {
        val b = JSONObject(body())
        assertFalse(b.has("delivery"))
        assertEquals("nova508.inspection_event.v0.2", b.getString("schema_version"))
        val d = b.getJSONArray("detections").getJSONObject(0)
        assertEquals(2, d.getInt("class_index"))
        assertEquals(9002, d.getInt("category_id"))
        assertEquals(30.0, d.getJSONArray("bbox_xywh").getDouble(2), 0.0)
        assertFalse(b.getJSONObject("hold").getBoolean("flag"))
    }

    @Test fun deliveryAddedWithoutChangingBody() {
        val stored = body(hold = listOf("blur"))
        val wire = InspectionEvent.withDelivery(stored, 2, "2026-10-24T13:10:00+09:00", "post_landing_sync")
        val sent = JSONObject(wire)
        assertEquals("post_landing_sync", sent.getJSONObject("delivery").getString("mode"))
        sent.remove("delivery")
        assertTrue(Fixtures.same(sent, JSONObject(stored)))
        assertTrue(JSONObject(stored).getJSONObject("hold").getBoolean("flag"))
    }

    @Test fun rejectsUnknownValues() {
        assertThrows(IllegalArgumentException::class.java) { body(source = "drone_stream") }
        assertThrows(IllegalArgumentException::class.java) { body(hold = listOf("rain")) }
        assertThrows(IllegalArgumentException::class.java) {
            InspectionEvent.withDelivery(body(), 1, null, "wifi")
        }
    }
}

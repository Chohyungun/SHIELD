package org.nova508.ondevice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.json.JSONException
import org.nova508.ondevice.model.ModelSidecar
import java.io.File

/** 게이트 X1: sidecar → header → 서버 이벤트 model 블록이 export/manifest.py 와 같다. */
class SidecarIdentityTest {
    @Test fun matchesPythonMapping() {
        val cases = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases")
        for (k in 0 until cases.length()) {
            val c = cases.getJSONObject(k)
            val side = ModelSidecar(c.getJSONObject("sidecar"))
            val header = side.headerModelBlock(c.getLong("file_bytes"))
            assertTrue("header $k: $header", Fixtures.same(header, c.getJSONObject("expected_header")))
            val event = ModelSidecar.eventModelBlock(header, c.getString("runtime"), c.getString("delegate"))
            assertTrue("event $k: $event", Fixtures.same(event, c.getJSONObject("expected_event")))
            assertEquals(side.identity(), listOf("model_id", "model_version", "artifact_sha256", "class_map_version")
                .map { event.getString(it) })
        }
    }

    @Test fun rejectsUnknownDelegate() {
        val c = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases").getJSONObject(0)
        val header = ModelSidecar(c.getJSONObject("sidecar")).headerModelBlock(1)
        assertThrows(IllegalArgumentException::class.java) { ModelSidecar.eventModelBlock(header, "litert", "tpu") }
    }

    @Test fun verifyDetectsWrongFile() {
        val c = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases").getJSONObject(0)
        val side = ModelSidecar(c.getJSONObject("sidecar"))
        val f = File.createTempFile("model", ".tflite")
        try {
            f.writeBytes(byteArrayOf(1, 2, 3))
            assertThrows(IllegalStateException::class.java) { side.verify(f) }
            assertEquals(64, ModelSidecar.sha256(f).length)
        } finally {
            f.delete()
        }
    }

    @Test fun readsSupportedCoordinates() {
        for (coords in listOf("input_pixels", "normalized")) {
            val sidecar = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases")
                .getJSONObject(0).getJSONObject("sidecar")
            sidecar.getJSONObject("output").put("coords", coords)
            assertEquals(coords, ModelSidecar.parse(sidecar.toString()).outputCoords)
        }
    }

    @Test fun rejectsMissingCoordinatesAtParseTime() {
        val sidecar = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases")
            .getJSONObject(0).getJSONObject("sidecar")
        sidecar.getJSONObject("output").remove("coords")
        assertThrows(JSONException::class.java) { ModelSidecar.parse(sidecar.toString()) }
    }

    @Test fun rejectsUnknownCoordinatesAtParseTime() {
        val sidecar = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases")
            .getJSONObject(0).getJSONObject("sidecar")
        sidecar.getJSONObject("output").put("coords", "pixels")
        assertThrows(IllegalArgumentException::class.java) { ModelSidecar.parse(sidecar.toString()) }
    }
}

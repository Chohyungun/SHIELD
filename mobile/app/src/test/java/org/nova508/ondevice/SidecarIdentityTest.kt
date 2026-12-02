package org.nova508.ondevice

import org.json.JSONException
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nova508.ondevice.model.ModelSidecar
import java.io.File

/** sidecar에서 측정 헤더와 서버 사건의 model 블록을 만들고 export/manifest.py의 결과와 대조한다. */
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

    @Test fun matchesSharedCoordinateCases() {
        val cases = Fixtures.load("sidecar_coords_cases.json").getJSONArray("cases")
        val fixture = Fixtures.load("sidecar_identity_cases.json").getJSONArray("cases")
            .getJSONObject(0).getJSONObject("sidecar")
        for (index in 0 until cases.length()) {
            val case = cases.getJSONObject(index)
            val id = case.getString("id")
            val sidecar = JSONObject(fixture.toString())
            sidecar.put("sidecar_version", case.getInt("sidecar_version"))
            val output = sidecar.getJSONObject("output")
            output.remove("coords")
            output.remove("box_units")
            val coordinates = case.getJSONObject("output")
            for (key in coordinates.keys()) {
                output.put(key, coordinates.getString(key))
            }

            if (case.isNull("expect")) {
                val failure = assertThrows(id, Exception::class.java) {
                    ModelSidecar.parse(sidecar.toString())
                }
                assertTrue(id, failure is IllegalArgumentException || failure is JSONException)
            } else {
                assertEquals(id, case.getString("expect"), ModelSidecar.parse(sidecar.toString()).outputCoords)
            }
        }
    }
}

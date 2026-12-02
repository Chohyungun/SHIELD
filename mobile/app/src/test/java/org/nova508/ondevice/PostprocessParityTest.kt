package org.nova508.ondevice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.nova508.ondevice.inference.Letterbox
import org.nova508.ondevice.inference.Postprocess

/** export/nms.py 와 같은 결과(nms_cases.json). */
class PostprocessParityTest {
    @Test fun matchesPythonReference() {
        val cases = Fixtures.load("nms_cases.json").getJSONArray("cases")
        assert(cases.length() >= 8)
        for (k in 0 until cases.length()) {
            val c = cases.getJSONObject(k)
            val rows = c.getJSONArray("raw")
            val nc = rows.length() - 4
            val a = rows.getJSONArray(0).length()
            val raw = FloatArray(rows.length() * a) { idx -> rows.getJSONArray(idx / a).getDouble(idx % a).toFloat() }
            val p = c.getJSONObject("params")
            val dets = Postprocess.raw(raw, nc, a, p.getDouble("conf"), p.getDouble("iou"), p.getInt("max_det"),
                p.getInt("src_w"), p.getInt("src_h"), p.getInt("dst_w"), p.getInt("dst_h"),
                p.optString("coords", "input_pixels"))
            val exp = c.getJSONArray("expected")
            val name = c.getString("name")
            assertEquals(name, exp.length(), dets.size)
            for (i in dets.indices) {
                val e = exp.getJSONObject(i)
                val d = dets[i]
                assertEquals(name, e.getInt("anchor_index"), d.anchorIndex)
                assertEquals(name, e.getInt("class_index"), d.classIndex)
                assertEquals(name, e.getDouble("score"), d.score, 0.0)
                val b = e.getJSONArray("bbox_xywh")
                assertEquals(name, b.getDouble(0), d.x, 1e-9)
                assertEquals(name, b.getDouble(1), d.y, 1e-9)
                assertEquals(name, b.getDouble(2), d.w, 1e-9)
                assertEquals(name, b.getDouble(3), d.h, 1e-9)
            }
        }
    }

    @Test fun letterboxWideSource() {
        val lb = Letterbox.of(4032, 1816, 640, 640)
        assertEquals(640, lb.newW)
        assertEquals(288, lb.newH)
        assertEquals(0, lb.left)
        assertEquals(176, lb.top)
    }

    @Test fun letterboxHalfToEven() {
        assertEquals(2.0, Math.rint(2.5), 0.0)
        val lb = Letterbox.of(5, 3, 4, 4)
        assertEquals(4, lb.newW)
        assertEquals(2, lb.newH)
    }

    @Test fun normalizedCoordinatesMatchPixels() {
        for (height in listOf(640, 288)) {
            val normalized = floatArrayOf(0.5f, 0.5f, 0.125f, 0.25f, 0.9f)
            val pixels = floatArrayOf(320f, height / 2f, 80f, height / 4f, 0.9f)
            val expected = Postprocess.raw(pixels, 1, 1, 0.25, 0.7, 10, 640, height, 640, height)
            val actual = Postprocess.raw(normalized, 1, 1, 0.25, 0.7, 10,
                640, height, 640, height, "normalized")
            assertEquals(expected, actual)
            assertEquals(280.0, actual.single().x, 0.0)
            assertEquals(height * 0.375, actual.single().y, 0.0)
            assertEquals(80.0, actual.single().w, 0.0)
            assertEquals(height * 0.25, actual.single().h, 0.0)
        }
    }

    @Test fun largerInputsMapFlakingBoxBackToCameraFrame() {
        for ((side, anchors) in listOf(960 to 18900, 1280 to 33600)) {
            val raw = FloatArray(6 * anchors)
            val last = anchors - 1
            for ((channel, value) in listOf(.5f, .5f, .25f, .125f, 0f, .9f).withIndex()) {
                raw[channel * anchors + last] = value
            }
            val lb = Letterbox.of(1920, 1080, side, side)
            assertEquals(side * 9 / 16, lb.newH)
            val box = Postprocess.raw(raw, 2, anchors, .25, .7, 300, 1920, 1080, side, side, "normalized").single()
            assertEquals(1, box.classIndex)
            assertEquals(last, box.anchorIndex)
            assertEquals(720.0, box.x, 1e-6)
            assertEquals(420.0, box.y, 1e-6)
            assertEquals(480.0, box.w, 1e-6)
            assertEquals(240.0, box.h, 1e-6)
        }
    }

    @Test fun rejectsUnknownCoordinates() {
        assertThrows(IllegalArgumentException::class.java) {
            Postprocess.raw(floatArrayOf(32f, 32f, 8f, 8f, 0.9f), 1, 1, 0.25, 0.7, 10,
                64, 64, 64, 64, "pixels")
        }
    }

    @Test fun removesPaddingAlongEitherAxis() {
        val cases = listOf(
            Triple(4032, 1816, floatArrayOf(320f, 166f, 32f, 20f, 0.9f)),
            Triple(4032, 1816, floatArrayOf(320f, 475f, 32f, 20f, 0.9f)),
            Triple(1816, 4032, floatArrayOf(166f, 320f, 20f, 32f, 0.9f)),
            Triple(1816, 4032, floatArrayOf(475f, 320f, 20f, 32f, 0.9f)),
        )
        for ((width, height, raw) in cases) {
            assertEquals(emptyList<Any>(), Postprocess.raw(raw, 1, 1, 0.25, 0.7, 10,
                width, height, 640, 640))
        }
    }
}

package org.nova508.ondevice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.nova508.ondevice.inference.NmsProfile
import org.nova508.ondevice.inference.Postprocess

class NmsProfileTest {
    @Test fun classModeAndScoreChangePreviewWithoutChangingTheSidecarResult() {
        val raw = floatArrayOf(20f, 20f, 50f, 20f, 20f, 50f, 10f, 10f, 4f, 10f, 10f, 4f,
            .9f, 0f, .2f, 0f, .8f, 0f)
        fun kept(p: NmsProfile) = p.detections(raw, 2, 3, 300,
            64, 64, 64, 64, "input_pixels").map { it.anchorIndex }
        for (iou in listOf(40, 50, 60, 70)) {
            assertEquals(listOf(0, 1, 2), kept(NmsProfile("aware", iou, 20)))
            assertEquals(listOf(0, 2), kept(NmsProfile("agnostic", iou, 20)))
        }
        assertEquals(listOf(0, 1), Postprocess.raw(raw, 2, 3, .25, .7, 300,
            64, 64, 64, 64).map { it.anchorIndex })
        assertThrows(IllegalArgumentException::class.java) { NmsProfile("other", 60, 25) }
    }

    @Test fun iouEqualityKeepsBothAndScoreTiesUseTheFirstAnchor() {
        // Nested 4x4 and 2x4 boxes have exactly IoU 0.5.
        val raw = floatArrayOf(20f, 20f, 20f, 20f, 4f, 2f, 4f, 4f, .5f, .5f)
        fun ids(iou: Double, max: Int) = Postprocess.raw(raw, 1, 2, .5, iou, max,
            64, 64, 64, 64, classAgnostic = true).map { it.anchorIndex }
        assertEquals(listOf(0, 1), ids(.5, 300))
        assertEquals(listOf(0), ids(.4, 300))
        assertEquals(listOf(0), ids(.5, 1))
    }
}

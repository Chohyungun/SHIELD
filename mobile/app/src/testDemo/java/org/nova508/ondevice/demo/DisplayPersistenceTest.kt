package org.nova508.ondevice.demo

import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.inference.Detection

class DisplayPersistenceTest {
    private val filter = DisplayPersistence()
    private fun box(x: Double = 0.0, cls: Int = 0, anchor: Int = 0) =
        Detection(anchor, cls, 0.75, x, 0.0, 3.0, 6.0)
    private fun frame(vararg boxes: Detection) = filter.advance(boxes.toList(), 100, 100)

    @Test fun stableBoxCostsOneFrameAndIsNeverDrawnAfterDisappearance() {
        val x = box()
        assertEquals(listOf(0, 1, 1, 0), listOf(frame(x), frame(x), frame(x), frame()).map { it.size })
        assertEquals(listOf(x), frame(x))
        frame(); frame()
        assertTrue(frame(x).isEmpty())
    }

    @Test fun boundaryAndGapsAndRecentReset() {
        val x = box()
        frame(x); frame()
        assertEquals(1, frame(box(1.0)).size) // IoU exactly 0.5
        filter.reset(); frame(x)
        assertTrue(frame(box(1.001)).isEmpty())
        filter.reset(); frame(x)
        assertTrue(frame(box(cls = 1)).isEmpty())
        filter.reset(); frame(x)
        assertTrue(filter.advance(listOf(x), 101, 100).isEmpty())
    }

    @Test fun twoNewBoxesCannotBothUseOnePreviousBox() {
        val a = box()
        val b = box(anchor = 1)
        frame(a)
        assertEquals(listOf(a), frame(a, b))
        assertEquals(listOf(a, b), frame(a, b))
    }

    @Test fun capacityAndPollingBoundary() {
        var free = DemoSpaceGuard.MIN_FREE_BYTES
        var time = 0L
        val guard = DemoSpaceGuard({ time }, { free })
        assertFalse(guard.low())
        free--
        time = 999
        assertFalse(guard.low())
        time++
        assertTrue(guard.low())
    }
}

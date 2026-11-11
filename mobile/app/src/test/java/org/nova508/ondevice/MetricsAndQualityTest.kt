package org.nova508.ondevice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nova508.ondevice.inference.InputFiller
import org.nova508.ondevice.inference.Letterbox
import org.nova508.ondevice.inference.QualityGate
import org.nova508.ondevice.inference.Yuv
import org.nova508.ondevice.metrics.BatterySample
import org.nova508.ondevice.metrics.BatteryUnits

class MetricsAndQualityTest {
    private fun samples(values: List<Int?>, stepMs: Long, plugged: Boolean = false) =
        values.mapIndexed { i, v -> BatterySample(i * stepMs, v, plugged) }

    @Test fun batteryMicroampsNegativeDischarge() {
        val v = BatteryUnits.judge(samples(listOf(-450_000, -450_000, -520_000, -520_000, -480_000), 500), true, true)
        assertTrue(v.currentSupported)
        assertEquals("uA", v.unitGuess)
        assertEquals(-1, v.dischargeSign)
        assertEquals(1000.0, v.updateIntervalMs!!, 0.0)
        assertEquals(40_000L, v.resolution)
        assertEquals("vi_integral", v.energyMode)
    }

    @Test fun batteryMilliampsPositiveVendorSign() {
        val v = BatteryUnits.judge(samples(listOf(430, 460, 455, 470), 1000), true, false)
        assertEquals("mA", v.unitGuess)
        assertEquals(1, v.dischargeSign)
    }

    @Test fun batteryUnsupportedOrSlow() {
        assertEquals("unsupported", BatteryUnits.judge(samples(listOf(0, 0, 0), 500), true, false).energyMode)
        assertEquals("charge_counter_only",
            BatteryUnits.judge(samples(listOf(Int.MIN_VALUE, null), 500), true, true).energyMode)
        val slow = BatteryUnits.judge(samples(listOf(-400_000, -410_000, -420_000), 10_000), true, true)
        assertEquals("charge_counter_only", slow.energyMode)  // 갱신 10 s 는 V·I 적분에 너무 느리다
    }

    private fun luma(w: Int, h: Int, f: (Int, Int) -> Int) = IntArray(w * h) { f(it % w, it / w) }

    @Test fun qualityGateReasons() {
        val sharp = QualityGate.evaluate(luma(64, 64) { x, y -> if ((x / 4 + y / 4) % 2 == 0) 40 else 200 }, 64, 64)
        assertTrue(sharp.holdReasons.isEmpty())
        val flat = QualityGate.evaluate(luma(64, 64) { _, _ -> 128 }, 64, 64)
        assertEquals(listOf("blur"), flat.holdReasons)
        val dark = QualityGate.evaluate(luma(64, 64) { x, y -> if ((x / 4 + y / 4) % 2 == 0) 0 else 30 }, 64, 64)
        assertTrue("low_light" in dark.holdReasons)
        val bright = QualityGate.evaluate(luma(64, 64) { x, y -> if ((x / 4 + y / 4) % 2 == 0) 255 else 120 }, 64, 64)
        assertTrue("overexposed" in bright.holdReasons)
        assertFalse("blur" in bright.holdReasons)
    }

    @Test fun yuvGrayAndRanges() {
        val out = IntArray(4)
        val u = byteArrayOf(128.toByte(), 128.toByte())
        Yuv.toArgb(byteArrayOf(100, 100, 100, 100), u, u, 2, 2, 2, 2, 2, true, out)
        assertEquals(0xFF646464.toInt(), out[0])
        Yuv.toArgb(byteArrayOf(16, 16, 235.toByte(), 235.toByte()), u, u, 2, 2, 2, 2, 2, false, out)
        assertEquals(0xFF000000.toInt(), out[0])
        assertEquals(0xFFFFFFFF.toInt(), out[2])
    }

    @Test fun inputFillerPlacesPixelsAndPads() {
        val lb = Letterbox.of(4, 2, 4, 4)  // r=1, 4x2 → 위아래 1 줄씩 패딩
        assertEquals(1, lb.top)
        val px = IntArray(8) { (0xFF shl 24) or (255 shl 16) }  // 빨강
        val out = FloatArray(4 * 4 * 3)
        InputFiller.fillNhwc(px, lb, 4, 4, out)
        assertEquals(InputFiller.PAD, out[0], 0f)            // 첫 줄은 패딩
        assertEquals(1f, out[(1 * 4 + 0) * 3], 0f)           // 둘째 줄 R
        assertEquals(0f, out[(1 * 4 + 0) * 3 + 1], 0f)       // 둘째 줄 G
        assertEquals(InputFiller.PAD, out[(3 * 4 + 3) * 3], 0f)
    }
}

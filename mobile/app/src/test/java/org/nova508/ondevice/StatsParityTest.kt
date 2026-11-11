package org.nova508.ondevice

import org.junit.Assert.assertEquals
import org.junit.Test
import org.nova508.ondevice.metrics.Stats
import kotlin.math.abs
import kotlin.math.max

/** numpy.percentile(linear) 과 같은 값(percentile_cases.json). */
class StatsParityTest {
    @Test fun matchesNumpy() {
        val fx = Fixtures.load("percentile_cases.json")
        val qs = fx.getJSONArray("qs")
        val cases = fx.getJSONArray("cases")
        for (k in 0 until cases.length()) {
            val c = cases.getJSONObject(k)
            val arr = c.getJSONArray("values")
            val v = DoubleArray(arr.length()) { arr.getDouble(it) }
            val expected = c.getJSONArray("expected")
            for (j in 0 until qs.length()) {
                val exp = expected.getDouble(j)
                val got = Stats.percentile(v, qs.getDouble(j))
                assertEquals("case $k q=${qs.getDouble(j)}", exp, got, 1e-12 * max(1.0, abs(exp)))
            }
        }
    }
}

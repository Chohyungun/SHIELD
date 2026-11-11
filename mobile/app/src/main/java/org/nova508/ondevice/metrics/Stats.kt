package org.nova508.ondevice.metrics

import kotlin.math.floor

/**
 * numpy.percentile(method="linear") 과 같은 계산(가상 인덱스 · 보간 식까지 numpy 순서대로).
 * 공식 수치는 Mac 쪽 Python 요약기가 내고, 앱은 화면 표시용으로 같은 식을 쓴다.
 */
object Stats {
    fun percentile(values: DoubleArray, q: Double): Double {
        require(values.isNotEmpty()) { "empty" }
        val v = values.sortedArray()
        val n = v.size
        val quantile = q / 100.0
        // numpy _compute_virtual_index(n, q, alpha=1, beta=1) = n*q + (1 + q*(1-1-1)) - 1
        val vi = n * quantile + (1.0 + quantile * (1.0 - 1.0 - 1.0)) - 1.0
        val prev = floor(vi)
        val gamma = vi - prev
        val lo = prev.toInt().coerceIn(0, n - 1)
        val hi = (prev.toInt() + 1).coerceIn(0, n - 1)
        val a = v[lo]
        val b = v[hi]
        val diff = b - a
        // numpy _lerp: t >= 0.5 이면 b - diff*(1-t), 아니면 a + diff*t
        return if (gamma >= 0.5) b - diff * (1.0 - gamma) else a + diff * gamma
    }
}

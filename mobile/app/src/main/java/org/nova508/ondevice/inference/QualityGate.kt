package org.nova508.ondevice.inference

/**
 * 블러 · 노출 판독 보류(스펙 2판 §3-3). 임계값은 제안값(provisional) — 지상 수동 촬영 표본으로 정하고
 * 판본을 남긴다. 판정 사유 이름은 서버 스키마 v0 hold.reasons 와 맞춘다(overexposed 는 서버 에 추가 제안).
 */
data class QualityThresholds(
    val version: String = "qg-v0-provisional",
    val minLaplacianVar: Double = 60.0,
    val minMeanLuma: Double = 40.0,
    val maxMeanLuma: Double = 220.0,
    val maxDarkFrac: Double = 0.5,
    val maxSaturatedFrac: Double = 0.25,
)

data class Quality(
    val laplacianVar: Double,
    val meanLuma: Double,
    val darkFrac: Double,
    val saturatedFrac: Double,
    val holdReasons: List<String>,
)

object QualityGate {
    const val DARK = 5
    const val SATURATED = 250

    /** luma: 행 우선 Y 값(0..255), step 칸마다 표본(축소 효과). */
    fun evaluate(luma: IntArray, width: Int, height: Int, step: Int = 4,
                 t: QualityThresholds = QualityThresholds()): Quality {
        require(luma.size >= width * height)
        val sw = (width + step - 1) / step
        val sh = (height + step - 1) / step
        val g = IntArray(sw * sh)
        var n = 0
        var sum = 0.0
        var dark = 0
        var sat = 0
        for (y in 0 until sh) for (x in 0 until sw) {
            val v = luma[(y * step) * width + (x * step)]
            g[y * sw + x] = v
            sum += v
            if (v <= DARK) dark++
            if (v >= SATURATED) sat++
            n++
        }
        var lsum = 0.0
        var lsq = 0.0
        var m = 0
        for (y in 1 until sh - 1) for (x in 1 until sw - 1) {
            val c = g[y * sw + x]
            val lap = (g[(y - 1) * sw + x] + g[(y + 1) * sw + x] + g[y * sw + x - 1] + g[y * sw + x + 1] - 4 * c).toDouble()
            lsum += lap
            lsq += lap * lap
            m++
        }
        val lapVar = if (m > 0) lsq / m - (lsum / m) * (lsum / m) else 0.0
        val mean = sum / n
        val darkFrac = dark.toDouble() / n
        val satFrac = sat.toDouble() / n
        val reasons = ArrayList<String>()
        if (lapVar < t.minLaplacianVar) reasons += "blur"
        if (mean < t.minMeanLuma || darkFrac > t.maxDarkFrac) reasons += "low_light"
        if (mean > t.maxMeanLuma || satFrac > t.maxSaturatedFrac) reasons += "overexposed"
        return Quality(lapVar, mean, darkFrac, satFrac, reasons)
    }
}

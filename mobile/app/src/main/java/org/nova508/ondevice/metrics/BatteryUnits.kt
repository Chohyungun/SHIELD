package org.nova508.ondevice.metrics

import kotlin.math.abs

/** BatteryManager 표본 하나. currentRaw 는 CURRENT_NOW 원값(미지원이면 null 또는 Int.MIN_VALUE). */
data class BatterySample(val tMs: Long, val currentRaw: Int?, val plugged: Boolean)

/**
 * 배터리 계측 가능 여부 판정(스펙 §3-5). 단위 · 부호는 "추정" 이며 사람이 한 번 확인한다.
 * energyMode: vi_integral(V·I 적분 가능) / charge_counter_only / unsupported(J/frame 보고 안 함).
 */
data class BatteryVerdict(
    val currentSupported: Boolean,
    val unitGuess: String,          // uA · mA · unknown
    val dischargeSign: Int,         // -1(문서 규약) · +1(기종 차이) · 0(판정 불가)
    val updateIntervalMs: Double?,  // 값이 바뀌는 간격의 중앙값
    val resolution: Long?,          // 연속한 서로 다른 값의 최소 차이
    val energyMode: String,
)

object BatteryUnits {
    const val MAX_UPDATE_MS_FOR_VI = 5000.0

    fun judge(samples: List<BatterySample>, voltageSupported: Boolean,
              chargeCounterSupported: Boolean): BatteryVerdict {
        val valid = samples.filter { it.currentRaw != null && it.currentRaw != Int.MIN_VALUE }
        val supported = valid.isNotEmpty() && valid.any { it.currentRaw != 0 }
        if (!supported) {
            return BatteryVerdict(false, "unknown", 0, null, null,
                if (chargeCounterSupported) "charge_counter_only" else "unsupported")
        }
        val unplugged = valid.filter { !it.plugged && it.currentRaw != 0 }.map { it.currentRaw!! }
        val mags = unplugged.map { abs(it.toLong()) }.sorted()
        val med = if (mags.isEmpty()) 0L else mags[mags.size / 2]
        val unit = when (med) {
            in 10_000L..10_000_000L -> "uA"
            in 10L until 10_000L -> "mA"
            else -> "unknown"
        }
        val signs = unplugged.map { if (it < 0) -1 else 1 }.sorted()
        val sign = if (signs.isEmpty()) 0 else signs[signs.size / 2]
        val changes = ArrayList<Long>()
        val deltas = ArrayList<Long>()
        for (k in 1 until valid.size) {
            val a = valid[k - 1]
            val b = valid[k]
            if (a.currentRaw != b.currentRaw) {
                changes += b.tMs
                deltas += abs(b.currentRaw!!.toLong() - a.currentRaw!!.toLong())
            }
        }
        val intervals = changes.zipWithNext { x, y -> (y - x).toDouble() }.sorted()
        val interval = if (intervals.isEmpty()) null else intervals[intervals.size / 2]
        val resolution = deltas.filter { it > 0 }.minOrNull()
        val mode = when {
            voltageSupported && unit != "unknown" && interval != null && interval <= MAX_UPDATE_MS_FOR_VI -> "vi_integral"
            chargeCounterSupported -> "charge_counter_only"
            else -> "unsupported"
        }
        return BatteryVerdict(true, unit, sign, interval, resolution, mode)
    }
}

package org.nova508.ondevice.metrics

import org.json.JSONObject

/** 자원 로그 한 줄의 온도 부분: thermal_status 는 매 샘플, headroom 은 호출한 샘플에만 값. */
fun thermalRecord(status: Int, h: HeadroomReading): JSONObject = JSONObject()
    .put("thermal_status", status)
    .put("headroom", h.value ?: JSONObject.NULL)
    .put("headroom_sampled", h.sampled)
    .put("headroom_state", h.state)

/** headroom 한 샘플. value 는 실제로 호출해 정상 값을 받은 샘플에만 있다. */
data class HeadroomReading(val value: Double?, val sampled: Boolean, val state: String) {
    companion object {
        const val OK = "ok"
        const val NAN = "nan"
        const val UNSUPPORTED_API = "unsupported_api"
        const val NOT_SAMPLED = "not_sampled"
    }
}

/**
 * getThermalHeadroom 호출 간격 제한(Android 안내: 10초에 한 번 이하, 더 잦으면 NaN 이 올 수 있다 — 검증 규칙).
 * 간격 안의 샘플은 호출하지 않고 null 로 둔다. 이전 값을 복제해 표본 수를 부풀리지 않는다.
 * NaN 은 null 이지만 state "nan" 으로 미지원(API 30 미만) · 미호출과 구분한다. NaN 의 사유(첫 호출 직후 · 잦은 호출 ·
 * 기기 미구현)는 이 기록만으로 가르지 않는다.
 */
class HeadroomGate(
    private val sdkInt: Int,
    private val nowMs: () -> Long,
    private val minIntervalMs: Long = 10_000,
    private val read: () -> Float,
) {
    private var lastCallMs: Long? = null
    var calls = 0
        private set

    @Synchronized
    fun sample(): HeadroomReading {
        if (sdkInt < 30) return HeadroomReading(null, false, HeadroomReading.UNSUPPORTED_API)
        val now = nowMs()
        val last = lastCallMs
        if (last != null && now - last < minIntervalMs) return HeadroomReading(null, false, HeadroomReading.NOT_SAMPLED)
        lastCallMs = now
        calls++
        val h = read()
        return if (h.isNaN()) HeadroomReading(null, true, HeadroomReading.NAN)
        else HeadroomReading(h.toDouble(), true, HeadroomReading.OK)
    }
}

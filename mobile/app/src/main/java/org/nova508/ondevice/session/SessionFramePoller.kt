package org.nova508.ondevice.session

import android.os.PowerManager
import org.json.JSONObject

class SessionFramePoller<FrameType>(
    private val camera: Boolean,
    private val nextFrame: (Long) -> FrameType?,
    private val stopReason: () -> String?,
) {
    var endReason: String? = null
        private set

    fun checkStopped(): Boolean {
        if (endReason == null) endReason = stopReason()
        return endReason != null
    }

    fun next(): FrameType? {
        if (endReason != null) return null
        while (true) {
            if (checkStopped()) return null
            val frame = nextFrame(1000)
            if (checkStopped()) return null
            if (frame != null) return frame
            if (!camera) {
                endReason = "completed"
                return null
            }
        }
    }
}

@JvmOverloads
fun sessionStopReason(
    stopRequested: Boolean, resources: JSONObject, elapsedS: Double, durationS: Double,
    thermalStopStatus: Int = PowerManager.THERMAL_STATUS_SEVERE,
): String? {
    if (stopRequested) return "user_stop"
    val temperature = resources.optDouble("battery_temp_c", Double.NaN)
    if ((!temperature.isNaN() && temperature >= 45.0) ||
        resources.optInt("thermal_status", 0) >= thermalStopStatus) {
        return "safety_stop"
    }
    if (resources.has("battery_pct") && !resources.isNull("battery_pct") &&
        resources.optInt("battery_pct", 100) <= 20) {
        return "budget_stop"
    }
    if (durationS > 0 && elapsedS >= durationS) return "completed"
    return null
}

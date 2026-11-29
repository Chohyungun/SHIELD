package org.nova508.ondevice.demo

import org.json.JSONObject

data class DemoSessionSummary(val events: Int, val detections: Int, val held: Int) {
    fun text() = "이번 세션 사건 ${events}건 · 검출 ${detections}개 · 보류 ${held}건"

    companion object {
        fun fromBodies(sessionId: String, bodies: Sequence<ByteArray>): DemoSessionSummary {
            val events = bodies.map { JSONObject(it.toString(Charsets.UTF_8)) }
                .filter { it.getJSONObject("capture").optString("media_ref") == sessionId }.toList()
            return DemoSessionSummary(events.size, events.sumOf { it.getJSONArray("detections").length() },
                events.count { it.getJSONObject("hold").getBoolean("flag") })
        }
    }
}

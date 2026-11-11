package org.nova508.ondevice.events

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.inference.Detection

/**
 * 서버 검사 이벤트 스키마 v0 본문. delivery 블록은 해시에서 빠지므로 본문과 따로 둔다 — 큐에는 본문 바이트를
 * 한 번 직렬화해 넣고, 보낼 때마다 delivery(attempt · sent_at · channel) 만 붙인다(D §8-2).
 * channel(cellular_live · post_landing_sync) 은 1024b 요구 — 서버 에 delivery 필드 추가로 제안.
 */
object InspectionEvent {
    const val SCHEMA = "nova508.inspection_event.v0"
    val CAPTURE_SOURCES = setOf("phone_camera_airborne", "phone_camera_handheld", "file_replay", "synthetic")
    val HOLD_REASONS = setOf("blur", "occlusion", "low_light", "overexposed", "low_confidence", "stream_lost", "other")
    val CHANNELS = setOf("cellular_live", "post_landing_sync")

    data class Capture(
        val capturedAt: String, val source: String, val zoneId: String,
        val blockId: String? = null, val projectId: String? = null,
        val frameIndex: Long? = null, val mediaRef: String? = null, val sourceRef: String? = null,
    )

    data class Image(val sha256: String, val width: Int, val height: Int, val contentType: String, val bytes: Long)

    fun body(
        eventId: String, dataOrigin: String, siteId: String, deviceId: String, appVersion: String,
        capture: Capture, image: Image, model: JSONObject,
        scoreThreshold: Double, nmsIou: Double, maxDet: Int,
        detections: List<Detection>, classIdOf: (Int) -> Int,
        holdReasons: List<String>, transferPolicy: String = "metadata",
    ): JSONObject {
        require(capture.source in CAPTURE_SOURCES) { "capture.source ${capture.source}" }
        require(holdReasons.all { it in HOLD_REASONS }) { "hold reasons $holdReasons" }
        val dets = JSONArray()
        for (d in detections) {
            dets.put(JSONObject().put("class_id", classIdOf(d.classIndex)).put("score", d.score)
                .put("bbox_xywh", JSONArray(listOf(d.x, d.y, d.w, d.h))))
        }
        val cap = JSONObject().put("captured_at", capture.capturedAt).put("source", capture.source)
            .put("zone_id", capture.zoneId)
            .put("block_id", capture.blockId ?: JSONObject.NULL)
            .put("project_id", capture.projectId ?: JSONObject.NULL)
            .put("frame_index", capture.frameIndex ?: JSONObject.NULL)
            .put("media_ref", capture.mediaRef ?: JSONObject.NULL)
            .put("source_ref", capture.sourceRef ?: JSONObject.NULL)
        return JSONObject()
            .put("schema_version", SCHEMA)
            .put("event_id", eventId)
            .put("data_origin", dataOrigin)
            .put("site", JSONObject().put("site_id", siteId).put("kind", "virtual"))
            .put("device", JSONObject().put("device_id", deviceId).put("model", JSONObject.NULL).put("app_version", appVersion))
            .put("capture", cap)
            .put("image", JSONObject().put("sha256", image.sha256).put("width", image.width).put("height", image.height)
                .put("content_type", image.contentType).put("bytes", image.bytes))
            .put("model", model)
            .put("postprocess", JSONObject().put("score_threshold", scoreThreshold).put("nms_iou", nmsIou).put("max_det", maxDet))
            .put("detections", dets)
            .put("hold", JSONObject().put("flag", holdReasons.isNotEmpty()).put("reasons", JSONArray(holdReasons)))
            .put("transfer", JSONObject().put("policy", transferPolicy).put("uploads", JSONArray()))
            .put("device_timings_ms", JSONObject.NULL)
            .put("measurement", JSONObject.NULL)
    }

    /** 보낼 때: 저장된 본문 바이트 + delivery. 본문은 바꾸지 않는다. */
    fun withDelivery(storedBody: String, attempt: Int, sentAt: String, channel: String): JSONObject {
        require(attempt >= 1) { "attempt >= 1" }
        require(channel in CHANNELS) { "channel $channel" }
        return JSONObject(storedBody).put("delivery",
            JSONObject().put("attempt", attempt).put("sent_at", sentAt).put("channel", channel))
    }
}

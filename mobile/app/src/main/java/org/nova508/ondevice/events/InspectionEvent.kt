package org.nova508.ondevice.events

import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.model.ClassMap
import java.security.MessageDigest
import java.time.Instant
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.time.format.DateTimeParseException

/**
 * 사건 스키마 v0.2 생산자(e93faa6 `inspection_event.v0.2.schema.json`, 검증 규칙).
 *
 * - 본문은 [EventJson](결정적 작성기)으로 한 번 직렬화해 큐에 넣는다. 보낼 때는 저장 바이트를 다시 읽지 않고
 *   마지막 `}` 앞에 `,"delivery":{…}` 를 이어 붙인다(delivery 는 본문 해시 밖). 이 경로는 v0.2 본문에만 쓴다.
 * - 검출은 `class_index`(det index) + `category_id`(등록 맵이 만든 값). `class_id` 키는 내지 않는다.
 * - `capture.time_basis` 는 source 에서 표로 정한다(호출자가 따로 넘기지 못한다).
 * - `captured_at` = 프레임 수신(카메라) · 읽기(파일) 순간의 벽시계 + 기기 오프셋, 늘 마이크로초 6자리
 *   (`uuuu-MM-dd'T'HH:mm:ss.SSSSSSXXX`, 그 아래는 잘린다). 추론 완료 시각이 아니다.
 * - bbox · score 는 Double 그대로(반올림 없음). 정규화(HALF_UP)는 서버가 한다.
 * - `device.model` · `device_timings_ms` · `measurement` 는 채우지 않는다(Q10). `site.kind` = virtual,
 *   `transfer` = metadata · uploads [].
 */
object InspectionEvent {
    const val SCHEMA = "nova508.inspection_event.v0.2"

    /**
     * builder 거부(계약 밖 사건은 만들지 않는다). [rule] 은 거부 규칙 이름(사건 JSON 경로 꼴) — 세션 footer 의 사유별
     * 계수와 표 형태 시험이 쓴다. [IllegalArgumentException] 하위형이라 기존 호출자는 그대로 잡는다.
     */
    class EventRejected(val rule: String, message: String) : IllegalArgumentException(message)

    private inline fun rule(name: String, ok: Boolean, message: () -> String) {
        if (!ok) throw EventRejected(name, message())
    }

    /** source → time_basis(서버가 허용하는 4조합만). */
    val TIME_BASIS: Map<String, String> = linkedMapOf(
        "phone_camera_handheld" to "camera_frame_received",
        "phone_camera_airborne" to "camera_frame_received",
        "file_replay" to "replay_frame_read",
        "synthetic" to "synthetic",
    )
    val CAPTURE_SOURCES: Set<String> = TIME_BASIS.keys
    val HOLD_REASONS = setOf(
        "blur", "occlusion", "low_light", "low_confidence", "stream_lost", "other", "overexposed", "camera_error",
    )
    val DELIVERY_MODES = setOf("realtime", "post_landing_sync")
    val DATA_ORIGINS = setOf("synthetic", "aihub_71447", "own_capture")
    val CONTENT_TYPES = setOf("image/jpeg", "image/png", "image/webp")
    val PRECISIONS = setOf("fp32", "fp16", "int8")
    val DELEGATES = setOf("nnapi", "gpu", "cpu", "other")
    val ID_PATTERN = Regex("^[A-Za-z0-9._-]{1,64}$")
    private val UUID_PATTERN = Regex("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    private val SHA256_PATTERN = Regex("^[0-9a-f]{64}$")
    val TIME_FORMAT: DateTimeFormatter = DateTimeFormatter.ofPattern("uuuu-MM-dd'T'HH:mm:ss.SSSSSSXXX")
    const val MAX_REF = 128

    /** E 단건 상한(e93faa6 `server/config.py` `max_event_bytes = 256 * 1024`, 넘으면 413). UTF-8 바이트. */
    const val MAX_EVENT_BYTES = 256 * 1024

    /** E `BBOX_TOLERANCE_PX`(`event_v0.py`): 상자는 이미지 경계 밖으로 이 값까지만 나갈 수 있다. */
    const val BBOX_TOLERANCE_PX = 0.5

    /** `-0.0` 을 `0.0` 으로(IEEE 754: −0 + +0 = +0). 다른 값은 그대로다. 저장 토큰을 그대로 옮기는 S1 을 위해 builder 에서만. */
    private fun unsigned(v: Double): Double = v + 0.0

    /**
     * 이 생산자가 만든 본문의 고정 꼬리(`device_timings_ms` · `measurement` 는 늘 null 이고 마지막 두 키다).
     * [withDelivery] 는 이 꼬리로 끝나는 본문에만 이어 붙인다 — 이미 delivery 가 붙은 본문(두 번 적용)이나 구조가
     * 깨진 본문은 거부한다(검토 m-1).
     */
    private const val BODY_TAIL = ",\"device_timings_ms\":null,\"measurement\":null}"

    /** `sent_at` 이 받는 글자 꼴: RFC 3339 부분집합(소수 1~6자리, 오프셋은 Z 또는 ±HH:MM). */
    private val SENT_AT = Regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]{1,6})?(Z|[+-][0-9]{2}:[0-9]{2})$")

    /** E 가 받는 시각 범위(검토 m-1 · m-10): 오프셋에 초 단위가 없고, 적히는 연도가 0001~9999. */
    private fun timeInRange(t: OffsetDateTime): Boolean = t.offset.totalSeconds % 60 == 0 && t.year in 1..9999
    private const val INT32_MAX = 2147483647L

    data class Capture(
        val at: Instant, val offset: ZoneOffset, val source: String, val zoneId: String,
        val blockId: String? = null, val projectId: String? = null,
        val frameIndex: Long? = null, val mediaRef: String? = null, val sourceRef: String? = null,
    )

    data class Image(val sha256: String, val width: Int, val height: Int, val contentType: String, val bytes: Long)

    data class ModelRef(
        val modelId: String, val modelVersion: String, val artifactSha256: String, val precision: String,
        val inputW: Int, val inputH: Int, val runtime: String, val delegate: String, val classMapVersion: String,
    )

    data class Postprocess(val scoreThreshold: Double, val nmsIou: Double, val maxDet: Int)

    /** 고정 형식 시각(마이크로초 6자리 + 오프셋, 0 오프셋은 `Z`). */
    fun timestamp(at: Instant, offset: ZoneOffset): String = OffsetDateTime.ofInstant(at, offset).format(TIME_FORMAT)

    private fun codePoints(s: String) = s.codePointCount(0, s.length)

    private fun ref(name: String, s: String?) {
        if (s != null) rule(name, codePoints(s) in 1..MAX_REF) { "$name length ${codePoints(s)} not in 1..$MAX_REF" }
    }

    private fun id(name: String, s: String?) {
        if (s != null) rule(name, ID_PATTERN.matches(s)) { "$name '$s' does not match ${ID_PATTERN.pattern}" }
    }

    /**
     * source_ref 규칙(게이트 Q8): 128자(코드 포인트) 이하면 그대로, 넘으면 `name-sha256:` + 파일명 UTF-8 sha256 앞 32자.
     */
    fun sourceRef(raw: String?): String? {
        if (raw == null) return null
        rule("capture.source_ref", raw.isNotEmpty()) { "empty source_ref" }
        if (codePoints(raw) <= MAX_REF) return raw
        val d = MessageDigest.getInstance("SHA-256").digest(raw.toByteArray(Charsets.UTF_8))
        return "name-sha256:" + d.joinToString("") { "%02x".format(it) }.take(32)
    }

    /** 본문(delivery 없음)을 결정적 JSON 문자열로. 큐에는 이 문자열의 UTF-8 바이트를 그대로 둔다. */
    fun body(
        eventId: String, dataOrigin: String, siteId: String, deviceId: String, appVersion: String,
        capture: Capture, image: Image, model: ModelRef, postprocess: Postprocess,
        detections: List<Detection>, classMap: ClassMap, holdReasons: List<String>,
    ): String {
        rule("event_id", UUID_PATTERN.matches(eventId)) { "event_id '$eventId' is not a lower-case canonical UUID" }
        rule("data_origin", dataOrigin in DATA_ORIGINS) { "data_origin $dataOrigin" }
        id("site.site_id", siteId)
        id("device.device_id", deviceId)
        ref("device.app_version", appVersion)
        val basis = TIME_BASIS[capture.source] ?: throw EventRejected("capture.source", "capture.source ${capture.source}")
        id("capture.zone_id", capture.zoneId)
        id("capture.block_id", capture.blockId)
        id("capture.project_id", capture.projectId)
        ref("capture.media_ref", capture.mediaRef)
        ref("capture.source_ref", capture.sourceRef)
        capture.frameIndex?.let { rule("capture.frame_index", it in 0..INT32_MAX) { "frame_index $it" } }
        rule("capture.captured_at", timeInRange(OffsetDateTime.ofInstant(capture.at, capture.offset))) {
            "captured_at ${capture.at} at offset ${capture.offset}: offset seconds or year outside 0001..9999"
        }
        rule("image.sha256", SHA256_PATTERN.matches(image.sha256)) { "image.sha256" }
        rule("image.size", image.width in 1..100000 && image.height in 1..100000) { "image size ${image.width}x${image.height}" }
        rule("image.content_type", image.contentType in CONTENT_TYPES) { "content_type ${image.contentType}" }
        rule("image.bytes", image.bytes in 1..INT32_MAX) { "image.bytes ${image.bytes}" }
        rule("model.artifact_sha256", SHA256_PATTERN.matches(model.artifactSha256)) { "model.artifact_sha256" }
        rule("model.precision", model.precision in PRECISIONS) { "precision ${model.precision}" }
        rule("model.delegate", model.delegate in DELEGATES) { "delegate ${model.delegate}" }
        rule("model.input_size", model.inputW in 1..100000 && model.inputH in 1..100000) { "input_size" }
        ref("model.model_id", model.modelId)
        ref("model.model_version", model.modelVersion)
        ref("model.runtime", model.runtime)
        rule("model.class_map_version", model.classMapVersion == classMap.version) {
            "model.class_map_version ${model.classMapVersion} != registered map ${classMap.version}"
        }
        rule("postprocess.thresholds", postprocess.scoreThreshold in 0.0..1.0 && postprocess.nmsIou in 0.0..1.0) { "postprocess thresholds" }
        rule("postprocess.max_det", postprocess.maxDet in 1..100000) { "max_det ${postprocess.maxDet}" }
        rule("detections.count", detections.size <= postprocess.maxDet) { "detections ${detections.size} > max_det ${postprocess.maxDet}" }
        rule("hold.reasons", holdReasons.all { it in HOLD_REASONS }) { "hold reasons $holdReasons" }
        rule("hold.duplicate", holdReasons.toSet().size == holdReasons.size) { "duplicate hold reasons $holdReasons" }

        val dets = detections.map { d ->
            rule("detection.score", d.score in 0.0..1.0) { "score ${d.score}" }
            rule("detection.bbox_finite", d.x.isFinite() && d.y.isFinite() && d.w.isFinite() && d.h.isFinite()) {
                "bbox ${listOf(d.x, d.y, d.w, d.h)} not finite"
            }
            rule("detection.bbox_size", d.w > 0 && d.h > 0) { "bbox size ${d.w}x${d.h}" }
            // E `_check_box` 그대로(원문 값, 허용 0.5 px): x < −t · y < −t · x + w > W + t · y + h > H + t 이면 거부
            val t = BBOX_TOLERANCE_PX
            rule("detection.bbox_bounds",
                !(d.x < -t || d.y < -t || d.x + d.w > image.width + t || d.y + d.h > image.height + t)) {
                "bbox ${listOf(d.x, d.y, d.w, d.h)} outside image ${image.width}x${image.height} (tolerance $t px)"
            }
            val category = try {
                classMap.categoryOf(d.classIndex)
            } catch (e: IllegalArgumentException) {
                throw EventRejected("detection.class_index", e.message ?: "class_index ${d.classIndex}")
            }
            JsonObj.of(
                "class_index" to d.classIndex,
                "category_id" to category,
                "score" to unsigned(d.score),
                "bbox_xywh" to listOf(unsigned(d.x), unsigned(d.y), unsigned(d.w), unsigned(d.h)),
            )
        }
        val doc = JsonObj.Builder()
            .put("schema_version", SCHEMA)
            .put("event_id", eventId)
            .put("data_origin", dataOrigin)
            .put("site", JsonObj.of("site_id" to siteId, "kind" to "virtual"))
            .put("device", JsonObj.of("device_id" to deviceId, "model" to null, "app_version" to appVersion))
            .put("capture", JsonObj.of(
                "captured_at" to timestamp(capture.at, capture.offset),
                "source" to capture.source,
                "project_id" to capture.projectId,
                "block_id" to capture.blockId,
                "zone_id" to capture.zoneId,
                "frame_index" to capture.frameIndex,
                "media_ref" to capture.mediaRef,
                "source_ref" to capture.sourceRef,
                "time_basis" to basis,
            ))
            .put("image", JsonObj.of(
                "sha256" to image.sha256, "width" to image.width, "height" to image.height,
                "content_type" to image.contentType, "bytes" to image.bytes,
            ))
            .put("model", JsonObj.of(
                "model_id" to model.modelId, "model_version" to model.modelVersion,
                "artifact_sha256" to model.artifactSha256, "precision" to model.precision,
                "input_size" to listOf(model.inputW, model.inputH), "runtime" to model.runtime,
                "delegate" to model.delegate, "class_map_version" to model.classMapVersion,
            ))
            .put("postprocess", JsonObj.of(
                "score_threshold" to postprocess.scoreThreshold, "nms_iou" to postprocess.nmsIou,
                "max_det" to postprocess.maxDet,
            ))
            .put("detections", dets)
            .put("hold", JsonObj.of("flag" to holdReasons.isNotEmpty(), "reasons" to holdReasons.toList()))
            .put("transfer", JsonObj.of("policy" to "metadata", "uploads" to emptyList<Any>()))
            .put("device_timings_ms", null)
            .put("measurement", null)
            .build()
        val text = EventJson.write(doc)
        rule("body.size", text.toByteArray(Charsets.UTF_8).size <= MAX_EVENT_BYTES) { "body over $MAX_EVENT_BYTES bytes" }
        return text
    }

    /**
     * 보낼 때: 저장된 본문 문자열을 다시 읽지 않고 마지막 `}` 앞에 delivery 를 이어 붙인다. 저장 바이트는 결과의
     * 앞부분에 그대로 남는다. v0.2 본문(이 생산자가 만든 것)만 받는다 — 과거 v0 큐 행은 보내지 않는다.
     */
    fun withDelivery(storedBody: String, attempt: Int, sentAt: String?, mode: String): String {
        rule("delivery.body", storedBody.startsWith("{\"schema_version\":\"$SCHEMA\",") && storedBody.endsWith(BODY_TAIL)) {
            "not a v0.2 body from this producer (or delivery already appended)"
        }
        rule("delivery.attempt", attempt >= 1) { "attempt $attempt" }
        rule("delivery.mode", mode in DELIVERY_MODES) { "delivery.mode $mode" }
        if (sentAt != null) {
            val t = try {
                OffsetDateTime.parse(sentAt)
            } catch (e: DateTimeParseException) {
                throw EventRejected("delivery.sent_at", "sent_at '$sentAt' is not an offset date-time")
            }
            rule("delivery.sent_at", SENT_AT.matches(sentAt) && timeInRange(t)) {
                "sent_at '$sentAt' outside the accepted form (RFC 3339 subset, no offset seconds, year 0001..9999)"
            }
        }
        val delivery = JsonObj.of("attempt" to attempt, "sent_at" to sentAt, "mode" to mode)
        val sent = storedBody.substring(0, storedBody.length - 1) + ",\"delivery\":" + EventJson.write(delivery) + "}"
        rule("delivery.size", sent.toByteArray(Charsets.UTF_8).size <= MAX_EVENT_BYTES) { "event over $MAX_EVENT_BYTES bytes" }
        return sent
    }
}

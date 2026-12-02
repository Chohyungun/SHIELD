package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.StrictJsonReader
import org.nova508.ondevice.demo.CameraImport
import java.io.File
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.time.OffsetDateTime
import java.util.UUID
import kotlin.math.abs

internal val sessionPattern = Regex("[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
internal val hashPattern = Regex("[0-9a-f]{64}")
internal val eventPattern = Regex("[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
internal const val REPORT_CLASS_MAP = "e02-scratch-flaking-nc2-v1"
internal const val CAMERA_BUNDLE_VERSION = "nova508.inspection_bundle.v1"
internal const val REPLAY_BUNDLE_VERSION = "nova508.inspection_bundle.v1.1"

internal fun canonical(obj: JSONObject): String = CanonicalWriter.text(
    StrictJsonReader.read(obj.toString().toByteArray(Charsets.UTF_8)), CanonicalWriter.Numbers.LEXEME)

internal fun ByteArray.sha256(): String = org.nova508.ondevice.s1.Hex.sha256(this)
internal fun File.digest(): String = inputStream().buffered().use { input ->
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(65536)
    while (true) {
        val size = input.read(buf)
        if (size < 0) break
        md.update(buf, 0, size)
    }
    md.digest().joinToString("") { "%02x".format(it) }
}

internal enum class ReportCapture(val source: String, val eventSource: String = source) {
    HANDHELD("phone_camera_handheld"),
    AIRBORNE("phone_camera_airborne"),
    CAMERA_IMPORT("phone_dcim_replay", "file_replay");

    fun verifyEnd(footer: JSONObject) {
        if (this == CAMERA_IMPORT) {
            require(footer.getString("end_reason") == "completed" && footer.getLong("frames_processed") > 0 &&
                footer.getLong("frames_dropped_pacing") == 0L) { "일반 카메라 영상 처리 미완료" }
        }
    }
}

internal fun reportCapture(header: JSONObject): ReportCapture? {
    val input = header.getJSONObject("input")
    val config = header.getJSONObject("config")
    if (config.optString("data_origin") != "own_capture" || config.optString("detector", "model") != "model") return null
    val source = input.optString("capture_source")
    return when {
        input.optString("kind") == "camera" && source == ReportCapture.HANDHELD.source -> ReportCapture.HANDHELD
        input.optString("kind") == "camera" && source == ReportCapture.AIRBORNE.source -> ReportCapture.AIRBORNE
        input.optString("kind") == CameraImport.KIND && source == ReportCapture.CAMERA_IMPORT.eventSource ->
            ReportCapture.CAMERA_IMPORT
        else -> null
    }
}

internal fun replayFromHeader(header: JSONObject): ReplaySource {
    val input = header.getJSONObject("input")
    val config = header.getJSONObject("config")
    val device = header.optJSONObject("device")?.opt("model") as? String
    val source = ReplaySource.parse(input.optJSONObject("replay_source"), device)
    require(source.media.sourceMedia == input.optString("source_media") &&
        config.optString("pacing") == "max" && config.optBoolean("save_event_frames")) {
        "일반 카메라 원본 정보 오류"
    }
    return source
}

private fun uuid5(ns: UUID, name: String): UUID {
    val md = MessageDigest.getInstance("SHA-1")
    md.update(ByteBuffer.allocate(16).putLong(ns.mostSignificantBits).putLong(ns.leastSignificantBits).array())
    val bytes = md.digest(name.toByteArray(Charsets.UTF_8))
    bytes[6] = ((bytes[6].toInt() and 15) or 0x50).toByte()
    bytes[8] = ((bytes[8].toInt() and 63) or 0x80).toByte()
    return ByteBuffer.wrap(bytes).run { UUID(long, long) }
}

private val bundleNamespace = uuid5(UUID.fromString("6ba7b811-9dad-11d1-80b4-00c04fd430c8"), "urn:nova508:inspection-bundle:v1")
internal enum class Photo { PRESENT, MISSING, INVALID }
internal data class EvidenceImage(val sha: String, val size: Long, val width: Int, val height: Int)
internal data class RecordedFrame(val index: Long, val pts: Long?, val elapsed: Long, val width: Int, val height: Int, val ref: String?)
internal data class ReportBundle(val data: JSONObject) {
    val id: String get() = data.getString("bundle_id")
    val sid: String get() = data.getString("session_id")
    val photos: List<JSONObject> get() = data.getJSONArray("representative_frames").objects()
    val photoReplay: Boolean get() =
        data.optJSONObject("replay_source")?.optString("media") == CameraImport.DCIM_PHOTO.sourceMedia
    val fingerprint: String by lazy { canonical(data).toByteArray().sha256() }
}

internal fun JSONArray.objects(): List<JSONObject> = List(length()) { getJSONObject(it) }
private data class Box(val category: Int, val score: Double, val coords: List<Double>) {
    fun json() = JSONObject().put("class", category).put("score", score).put("xyxy_norm", JSONArray(coords))
}
private data class Hit(val id: String, val frame: Long, val ns: Long, val wall: String,
                       val image: EvidenceImage, val boxes: List<Box>, val held: Boolean) {
    val score = boxes.maxOf { it.score }
    fun photoJson() = JSONObject().put("event_id", id).put("frame_index", frame).put("wall", wall)
        .put("frame_sha256", image.sha).put("bytes", image.size).put("width", image.width).put("height", image.height)
        .put("boxes", JSONArray(boxes.map { it.json() }))
}

/** The logged display detections can differ from the immutable event NMS output. Join by frame index. */
internal class InspectionBundles(private val header: JSONObject, private val footer: JSONObject,
                                 private val frames: Map<Long, RecordedFrame>) {
    private val sid = header.getString("session_id")
    private val model = header.getJSONObject("model")
    private val capture = requireNotNull(reportCapture(header)) { "보고서에 사용할 수 없는 촬영 출처" }
    private val replay = if (capture == ReportCapture.CAMERA_IMPORT) replayFromHeader(header) else null
    private val modelKeys = listOf("model_id", "artifact_sha256", "class_map_version")
    private val hits = mutableListOf<Hit>()
    private val seenIds = mutableMapOf<String, String>()
    private val seenFrames = mutableSetOf<Long>()
    private val sensorTime: Boolean
    init {
        require(sessionPattern.matches(sid) && sid == footer.getString("session_id"))
        capture.verifyEnd(footer)
        require(model.getString("class_map_version") == REPORT_CLASS_MAP) { "지원하지 않는 분류표" }
        require(hashPattern.matches(model.getString("artifact_sha256")) && model.getString("model_id").isNotBlank())
        require(footer.getLong("frames_processed") == frames.size.toLong()) { "처리 프레임 수 불일치" }
        val ordered = frames.values.sortedBy { it.index }
        sensorTime = ordered.all { it.pts != null && it.pts in 0..Long.MAX_VALUE / 1000 } &&
            ordered.zipWithNext().all { (a,b) -> a.pts!! < b.pts!! }
        require(capture != ReportCapture.CAMERA_IMPORT || sensorTime) { "영상 PTS를 확인할 수 없습니다" }
        if (replay?.isPhoto == true) {
            require(ordered.size == 8 && ordered.zipWithNext().all { (a, b) -> b.pts!! - a.pts!! in 249_999L..250_001L }) {
                "사진 재생은 2초 동안 초당 4프레임이어야 합니다"
            }
        }
        require(sensorTime || (ordered.all { it.elapsed >= 0 } && ordered.zipWithNext().all { (a,b) -> a.elapsed < b.elapsed })) {
            "프레임 시각을 확인할 수 없습니다"
        }
    }

    fun add(id: String, body: JSONObject) {
        require(eventPattern.matches(id) && body.getString("event_id") == id)
        val digest = canonical(body).toByteArray().sha256()
        seenIds[id]?.let { require(it == digest) { "사건 ID 본문 충돌" }; return }
        seenIds[id] = digest
        require(body.getString("schema_version") == "nova508.inspection_event.v0.2" && body.getString("data_origin") == "own_capture")
        val stamp = body.getJSONObject("capture")
        require(stamp.getString("source") == capture.eventSource && stamp.getString("media_ref") == sid)
        val eventModel = body.getJSONObject("model")
        require(modelKeys.all { model.getString(it) == eventModel.getString(it) }) { "사건과 촬영 모델 불일치" }
        val frame = requireNotNull(frames[stamp.getLong("frame_index")]) { "사건 프레임 누락" }
        val sourceRef = if (stamp.isNull("source_ref")) null else stamp.getString("source_ref")
        require(seenFrames.add(frame.index) && org.nova508.ondevice.events.InspectionEvent.sourceRef(frame.ref) == sourceRef)
        val jpg = body.getJSONObject("image")
        val img = EvidenceImage(jpg.getString("sha256"), jpg.getLong("bytes"), jpg.getInt("width"), jpg.getInt("height"))
        require(jpg.getString("content_type") == "image/jpeg" && hashPattern.matches(img.sha) && img.size > 0 &&
            img.width == frame.width && img.height == frame.height && img.width > 0 && img.height > 0)
        val boxes = body.getJSONArray("detections").objects().map { det ->
            val category = det.getInt("category_id")
            require(category in 302..303 && det.getInt("class_index") == category - 302)
            val score = det.getDouble("score")
            val rect = det.getJSONArray("bbox_xywh")
            require(rect.length() == 4 && score.isFinite() && score in 0.0..1.0)
            val x = rect.getDouble(0); val y = rect.getDouble(1)
            val w = rect.getDouble(2); val h = rect.getDouble(3)
            require(w > 0 && h > 0 && x >= -0.5 && y >= -0.5 && x+w <= img.width+0.5 && y+h <= img.height+0.5)
            val coords = listOf(x/img.width, y/img.height, (x+w)/img.width, (y+h)/img.height).map { it.coerceIn(0.0, 1.0) }
            require(coords.all { it.isFinite() } && coords[0] < coords[2] && coords[1] < coords[3])
            Box(category, score, coords)
        }
        if (boxes.isEmpty()) return
        val wall = stamp.getString("captured_at")
        OffsetDateTime.parse(wall)
        hits += Hit(id, frame.index, if (sensorTime) frame.pts!! * 1000 else frame.elapsed, wall, img, boxes,
            body.getJSONObject("hold").getBoolean("flag"))
    }

    fun finish(inspect: (EvidenceImage) -> Photo): List<ReportBundle> {
        require(seenIds.size.toLong() == footer.getLong("events_queued")) { "기존 큐 사건 수 불일치" }
        if (replay?.isPhoto == true) {
            return if (hits.isEmpty()) emptyList() else listOf(assemble(hits.sortedBy { it.frame }, inspect))
        }
        val result = mutableListOf<ReportBundle>()
        val group = mutableListOf<Hit>()
        for (hit in hits.sortedBy { it.frame }) {
            if (group.isNotEmpty() && hit.ns - group.last().ns >= 3_000_000_000L) {
                result += assemble(group, inspect)
                group.clear()
            }
            group += hit
        }
        if (group.isNotEmpty()) result += assemble(group, inspect)
        return result
    }

    private fun assemble(group: List<Hit>, inspect: (EvidenceImage) -> Photo): ReportBundle {
        val chosen = mutableListOf<Hit>()
        var missing = 0
        var invalid = 0
        for (hit in group.sortedWith(compareByDescending<Hit> { it.score }.thenBy { it.ns }.thenBy { it.frame }.thenBy { it.id })) {
            when (inspect(hit.image)) {
                Photo.MISSING -> missing++
                Photo.INVALID -> invalid++
                Photo.PRESENT -> if (chosen.size < (if (replay?.isPhoto == true) 1 else 3) &&
                    chosen.all { it.image.sha != hit.image.sha && abs(it.ns-hit.ns) >= 1_000_000_000L }) chosen += hit
            }
        }
        val totals = JSONObject(); val peaks = JSONObject(); val scores = JSONObject()
        for (category in 302..303) {
            val boxes = group.flatMap { it.boxes }.filter { it.category == category }
            val key = category.toString()
            totals.put(key, boxes.size)
            peaks.put(key, group.maxOf { hit -> hit.boxes.count { it.category == category } })
            scores.put(key, boxes.maxOfOrNull { it.score } ?: JSONObject.NULL)
        }
        val reason = when {
            chosen.isNotEmpty() -> JSONObject.NULL
            missing == 0 -> "invalid_photos"
            invalid == 0 -> "missing_photos"
            else -> "missing_and_invalid_photos"
        }
        val bundle = JSONObject().put("schema_version", if (replay == null) CAMERA_BUNDLE_VERSION else REPLAY_BUNDLE_VERSION)
            .put("bundle_id", uuid5(bundleNamespace, "$sid/${group.first().id}").toString()).put("session_id", sid)
            .put("data_origin", "own_capture").put("capture_source", capture.source)
            .put("start_wall", group.first().wall).put("end_wall", group.last().wall)
            .put("time_basis", when {
                capture == ReportCapture.CAMERA_IMPORT -> "video_pts_us"
                sensorTime -> "camera_pts_us"
                else -> "elapsed_realtime_ns"
            })
            .put("event_ids", JSONArray(group.map { it.id })).put("detection_frames", group.size)
            .put("max_boxes_per_frame_by_class", peaks).put("cumulative_detections_by_class", totals).put("max_score_by_class", scores)
            .put("model_id", model.getString("model_id")).put("model_sha", model.getString("artifact_sha256"))
            .put("class_map_version", model.getString("class_map_version"))
            .put("representative_frames", JSONArray(chosen.sortedBy { it.ns }.map { it.photoJson() }))
            .put("quality", JSONObject().put("end_reason", footer.getString("end_reason"))
                .put("held_detection_frames", group.count { it.held }).put("missing_photos", missing)
                .put("invalid_photos", invalid).put("photo_issue", reason))
        replay?.let { bundle.put("session_device_model", it.sessionDeviceModel).put("replay_source", it.json) }
        return ReportBundle(bundle)
    }
}

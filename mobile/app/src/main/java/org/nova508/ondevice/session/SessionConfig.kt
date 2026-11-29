package org.nova508.ondevice.session

import android.content.Intent
import org.json.JSONObject
import org.nova508.ondevice.events.InspectionEvent

/**
 * 세션 설정. 화면 버튼(기본값) 또는 `adb shell am start ... --es mode measure --es input file_video ...` 로 준다.
 * mode: measure(측정 — warm-up 뒤 N 프레임 또는 duration_s) · flight(비행 · 지상 수동 운용 — 정지할 때까지).
 * input: file_video · file_images · camera. capture: handheld · airborne(카메라일 때).
 */
data class SessionConfig(
    val mode: String = "measure",
    val input: String = "file_video",
    val inputPath: String = "synth.mp4",
    val capture: String = "handheld",
    val model: String = "tiny_fp32.tflite",
    val accel: String = "cpu",
    val warmupFrames: Int = 30,
    val warmupMinS: Double = 5.0,
    val measureFrames: Int = 300,
    val durationS: Double = 0.0,
    val pacing: String = "max",
    val probeS: Double = 0.0,
    val idleS: Double = 0.0,
    val siteId: String = "silo-1",
    val zoneId: String = "Z0",
    /** 주지 않으면 null — 실제 값은 [origin](카메라 입력이 synthetic 으로 나가지 않게, 검토 m-12). */
    val dataOrigin: String? = null,
    /** 검출 원천. replay는 파일 프레임 + 봉인한 합성 검출 목록이다. */
    val detector: String = "model",
    val s1Analysis: Boolean = false,
    val tag: String = "",
    val saveEventFrames: Boolean = mode == "flight",
    val frameStoreCapMb: Long = 2048,
    val normalEventWindowS: Double = if (detector == "replay") 0.0 else 10.0,
    val overlay: Boolean = mode == "measure",
) {
    init {
        require(mode in setOf("measure", "flight")) { "mode $mode" }
        require(input in setOf("file_video", "file_images", "camera")) { "input $input" }
        require(capture in setOf("handheld", "airborne")) { "capture $capture" }
        require(accel in setOf("cpu", "gpu", "npu")) { "accel $accel" }
        require(pacing in setOf("max", "realtime")) { "pacing $pacing" }
        if (dataOrigin != null) require(dataOrigin in InspectionEvent.DATA_ORIGINS) { "data_origin $dataOrigin" }
        require(detector in setOf("model", "replay")) { "detector $detector" }
        require(input != "camera" || origin == "own_capture") { "camera input requires own_capture" }
        require(detector != "replay" || origin == "synthetic") { "replay detector requires synthetic" }
        require(detector != "replay" || input in setOf("file_video", "file_images")) { "replay detector requires file input" }
        require(!s1Analysis || detector == "replay") { "s1Analysis requires replay detector" }
        require(detector != "replay" || normalEventWindowS == 0.0) { "replay normal event window must be zero" }
        // 사건 v0.2 의 site_id · zone_id 규칙(^[A-Za-z0-9._-]{1,64}$)을 세션 시작 전에 건다(서버 422 대신 시작 거부)
        require(InspectionEvent.ID_PATTERN.matches(siteId)) { "site_id '$siteId'" }
        require(InspectionEvent.ID_PATTERN.matches(zoneId)) { "zone_id '$zoneId'" }
    }

    val loop: Boolean get() = detector != "replay" && (durationS > 0 || mode == "flight")

    /** 사건의 data_origin: 준 값, 없으면 카메라는 own_capture · 파일은 synthetic. */
    val origin: String get() = dataOrigin ?: if (input == "camera") "own_capture" else "synthetic"

    fun toJson(): JSONObject = JSONObject().put("mode", mode).put("input", input).put("input_path", inputPath)
        .put("capture", capture).put("model", model).put("accel", accel).put("warmup_frames", warmupFrames)
        .put("warmup_min_s", warmupMinS).put("measure_frames", measureFrames).put("duration_s", durationS)
        .put("pacing", pacing).put("probe_s", probeS).put("idle_s", idleS).put("site_id", siteId)
        .put("zone_id", zoneId).put("data_origin", origin).put("data_origin_given", dataOrigin != null).put("tag", tag)
        .put("detector", detector).put("s1_analysis", s1Analysis).put("measurement_eligible", !s1Analysis && detector != "replay")
        .put("save_event_frames", saveEventFrames).put("frame_store_cap_mb", frameStoreCapMb)
        .put("normal_event_window_s", normalEventWindowS).put("overlay", overlay)

    companion object {
        fun fromIntent(i: Intent): SessionConfig {
            val d = SessionConfig()
            val mode = i.getStringExtra("mode") ?: d.mode
            fun s(k: String, def: String) = i.getStringExtra(k) ?: def
            fun n(k: String, def: Double) = i.getStringExtra(k)?.toDouble() ?: def
            return SessionConfig(
                mode = mode, input = s("input", d.input), inputPath = s("input_path", d.inputPath),
                capture = s("capture", d.capture), model = s("model", d.model), accel = s("accel", d.accel),
                warmupFrames = n("warmup_frames", d.warmupFrames.toDouble()).toInt(),
                warmupMinS = n("warmup_min_s", d.warmupMinS),
                measureFrames = n("measure_frames", d.measureFrames.toDouble()).toInt(),
                durationS = n("duration_s", d.durationS), pacing = s("pacing", d.pacing),
                probeS = n("probe_s", d.probeS), idleS = n("idle_s", d.idleS), siteId = s("site_id", d.siteId),
                zoneId = s("zone_id", d.zoneId), dataOrigin = i.getStringExtra("data_origin"), tag = s("tag", d.tag),
                detector = s("detector", d.detector), s1Analysis = s("s1_analysis", "false").toBooleanStrict(),
                saveEventFrames = i.getStringExtra("save_event_frames")?.toBoolean() ?: (mode == "flight"),
                overlay = i.getStringExtra("overlay")?.toBoolean() ?: (mode == "measure"),
            )
        }
    }
}

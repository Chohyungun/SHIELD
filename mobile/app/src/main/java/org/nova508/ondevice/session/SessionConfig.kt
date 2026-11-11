package org.nova508.ondevice.session

import android.content.Intent
import org.json.JSONObject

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
    val dataOrigin: String = "synthetic",
    val tag: String = "",
    val saveEventFrames: Boolean = mode == "flight",
    val frameStoreCapMb: Long = 2048,
    val normalEventWindowS: Double = 10.0,
    val overlay: Boolean = mode == "measure",
) {
    init {
        require(mode in setOf("measure", "flight")) { "mode $mode" }
        require(input in setOf("file_video", "file_images", "camera")) { "input $input" }
        require(capture in setOf("handheld", "airborne")) { "capture $capture" }
        require(accel in setOf("cpu", "gpu", "npu")) { "accel $accel" }
        require(pacing in setOf("max", "realtime")) { "pacing $pacing" }
        require(dataOrigin in setOf("synthetic", "aihub_71447", "own_capture")) { "data_origin $dataOrigin" }
    }

    val loop: Boolean get() = durationS > 0 || mode == "flight"

    fun toJson(): JSONObject = JSONObject().put("mode", mode).put("input", input).put("input_path", inputPath)
        .put("capture", capture).put("model", model).put("accel", accel).put("warmup_frames", warmupFrames)
        .put("warmup_min_s", warmupMinS).put("measure_frames", measureFrames).put("duration_s", durationS)
        .put("pacing", pacing).put("probe_s", probeS).put("idle_s", idleS).put("site_id", siteId)
        .put("zone_id", zoneId).put("data_origin", dataOrigin).put("tag", tag)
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
                zoneId = s("zone_id", d.zoneId), dataOrigin = s("data_origin", d.dataOrigin), tag = s("tag", d.tag),
                saveEventFrames = i.getStringExtra("save_event_frames")?.toBoolean() ?: (mode == "flight"),
                overlay = i.getStringExtra("overlay")?.toBoolean() ?: (mode == "measure"),
            )
        }
    }
}

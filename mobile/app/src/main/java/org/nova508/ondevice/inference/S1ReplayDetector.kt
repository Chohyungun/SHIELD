package org.nova508.ondevice.inference

import org.json.JSONObject
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.app.AssetSource
import org.nova508.ondevice.s1.app.S1Assets
import org.nova508.ondevice.session.EventAssembly
import java.time.Instant
import java.time.ZoneOffset

/** 파일 프레임에 순서대로 대응하는 합성 검출 입력. 모델 실행 · 품질 판정 · NMS는 수행하지 않는다. */
class S1ReplayDetector private constructor(
    val sha256: String, val sizeBytes: Int, val inputW: Int, val inputH: Int,
    val postprocess: InspectionEvent.Postprocess, val frames: List<ReplayFrame>,
) {
    data class ReplayFrame(val id: String, val width: Int, val height: Int, val detections: List<Detection>, val holds: List<String>)
    private var index = 0
    val exhausted: Boolean get() = index == frames.size
    fun next(): ReplayFrame? = if (exhausted) null else frames[index++]

    fun modelRef() = InspectionEvent.ModelRef("s1-replay-detector", "replay-" + sha256.take(16), sha256,
        "fp32", inputW, inputH, "s1-replay", "other", ClassMaps.E01_SCRATCH_NC1_V1.version)

    companion object {
        fun load(source: AssetSource): S1ReplayDetector {
            val files = S1Assets.readGroup(source, S1Assets.REPLAY)
            require(files.keys == setOf(S1Assets.REPLAY_FILE)) { "replay asset list" }
            return parse(files.getValue(S1Assets.REPLAY_FILE))
        }

        fun parse(raw: ByteArray): S1ReplayDetector {
            require(raw.size <= S1Assets.REPLAY.perFileLimit) { "replay input size" }
            // 엄격 읽기기를 먼저 통과시켜 중복 키 · 잘못된 UTF-8 · 읽기 한도를 거부한다.
            org.nova508.ondevice.s1.json.StrictJsonReader.read(raw)
            val doc = JSONObject(raw.toString(Charsets.UTF_8))
            require(doc.getString("schema") == "nova508.c.s1-replay.v1") { "replay schema" }
            val size = doc.getJSONArray("input_size")
            require(size.length() == 2)
            val pp = doc.getJSONObject("postprocess")
            val post = InspectionEvent.Postprocess(pp.getDouble("score_threshold"), pp.getDouble("nms_iou"), pp.getInt("max_det"))
            val list = doc.getJSONArray("frames")
            require(list.length() in 1..256) { "replay frame count" }
            val frames = List(list.length()) { i ->
                val f = list.getJSONObject(i)
                val imageSize = f.getJSONArray("image_size")
                require(imageSize.length() == 2)
                val detections = f.getJSONArray("detections")
                val dets = List(detections.length()) { n ->
                    val d = detections.getJSONObject(n)
                    val b = d.getJSONArray("bbox_xywh")
                    require(b.length() == 4)
                    Detection(n, d.getInt("class_index"), d.getDouble("score"), b.getDouble(0), b.getDouble(1), b.getDouble(2), b.getDouble(3))
                }
                val holds = f.getJSONArray("hold_reasons")
                ReplayFrame(f.getString("id"), imageSize.getInt(0), imageSize.getInt(1), dets, List(holds.length()) { holds.getString(it) })
            }
            require(frames.all { it.id.startsWith("SYN-") } && frames.map { it.id }.toSet().size == frames.size) { "replay frame ids" }
            val replay = S1ReplayDetector(Hex.sha256(raw), raw.size, size.getInt(0), size.getInt(1), post, frames)
            // E 사건 생산 규칙으로 입력의 수치 · 맵 · hold를 검사한다. 기대 사건을 만드는 과정이 아니다.
            val session = EventAssembly.SessionFacts("synthetic", "SYN-site", "SYN-device", "SYN-replay", "file_replay",
                "SYN-zone", "SYN-session", replay.modelRef(), post)
            for ((i, f) in frames.withIndex()) {
                val image = EventAssembly.FrameFacts(Instant.EPOCH, ZoneOffset.UTC, i.toLong(), f.id, f.width, f.height, "0".repeat(64), 1)
                require(EventAssembly.build("00000000-0000-4000-8000-000000000001", session, image, f.detections,
                    ClassMaps.E01_SCRATCH_NC1_V1, f.holds) is EventAssembly.Outcome.Built) { "invalid replay frame ${f.id}" }
            }
            return replay
        }
    }
}

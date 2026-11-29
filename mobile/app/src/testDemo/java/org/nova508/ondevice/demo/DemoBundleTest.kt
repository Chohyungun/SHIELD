package org.nova508.ondevice.demo

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.Postprocess
import org.nova508.ondevice.inference.QualityGate
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.session.EventAssembly
import java.io.File
import java.time.Instant
import java.time.ZoneOffset

class DemoBundleTest {
    private val bundle get() = File(requireNotNull(System.getProperty("nova508.demoBundle")))
    private val assets get() = File(bundle, "assets/demo")
    private fun read(path: String) = File(assets, path).readBytes()

    @Test fun fixedSessionUsesActualModelAndSyntheticFiles() {
        val cfg = DemoBundle.config()
        assertEquals("file_images", cfg.input)
        assertEquals("model", cfg.detector)
        assertEquals("synthetic", cfg.origin)
        assertFalse(cfg.s1Analysis)
        assertFalse(cfg.loop)
        assertFalse(cfg.saveEventFrames)
        assertEquals(3, cfg.measureFrames)
        assertTrue(DemoBundle.BADGE.contains("랜덤 초기화"))
    }

    @Test fun summaryUsesCurrentSessionAndPreservesZeroDetectionsAndHolds() {
        fun body(session: String, detections: String, held: Boolean) =
            """{"capture":{"media_ref":"$session"},"detections":$detections,"hold":{"flag":$held}}""".toByteArray()
        val result = DemoSessionSummary.fromBodies("current", sequenceOf(
            body("old", "[{},{}]", false), body("current", "[]", true)))
        assertEquals(1, result.events)
        assertEquals(0, result.detections)
        assertEquals(1, result.held)
        assertTrue(result.text().contains("검출 0개"))
        assertFalse(result.text().contains("서버 수신")) // 전달 상태는 별도 영수증 화면이 담당
        assertEquals(DemoSessionSummary(0, 0, 0), DemoSessionSummary.fromBodies("current", emptySequence()))
    }

    @Test fun installsVerifiedPairAndRejectsTamperedAsset() {
        val dir = kotlin.io.path.createTempDirectory("demo-assets").toFile()
        try {
            val side = DemoBundle.install(dir, ::read)
            assertNull(side.eventsDisabledReason())
            assertNotNull(side.classMapForEvents())
            side.verify(File(dir, "models/${DemoBundle.MODEL}"))
            assertEquals(3, File(dir, "inputs/demo-fixed").listFiles()!!.size)
            assertThrows(IllegalArgumentException::class.java) {
                DemoBundle.install(dir) { path ->
                    read(path).let { if (path.endsWith("01-grid.png")) it + byteArrayOf(1) else it }
                }
            }
            assertThrows(IllegalArgumentException::class.java) {
                DemoBundle.install(dir) { path ->
                    if (path == "bundle.json") JSONObject(read(path).toString(Charsets.UTF_8))
                        .put("config_sha256", "b".repeat(64)).toString().toByteArray() else read(path)
                }
            }
            File(dir, "inputs/demo-fixed/unexpected.png").writeBytes(byteArrayOf(1))
            assertThrows(IllegalArgumentException::class.java) { DemoBundle.install(dir, ::read) }
        } finally { dir.deleteRecursively() }
    }

    @Test fun actualLiteRtOutputsPassProductionPostprocessAndEventBuilder() {
        val side = ModelSidecar.parse(read("models/tiny_demo_fp32.json").toString(Charsets.UTF_8))
        val proof = JSONObject(File(bundle, "proof/litert_outputs.json").readText())
        assertEquals(side.artifactSha256, proof.getString("artifact_sha256"))
        assertNull(side.eventsDisabledReason())
        val map = requireNotNull(side.classMapForEvents())
        val model = ModelSidecar.eventModelRef(ModelSidecar.eventModelBlock(
            side.headerModelBlock(File(assets, "models/${DemoBundle.MODEL}").length()), "litert", "cpu"))
        val facts = EventAssembly.SessionFacts("synthetic", "silo-1", "demo-test", "0.2.0", "file_replay",
            "Z0", "demo-test-session", model,
            InspectionEvent.Postprocess(side.threshold("score"), side.threshold("iou"), side.threshold("max_det").toInt()))
        val frames = proof.getJSONArray("frames")
        assertEquals(3, frames.length())
        for (i in 0 until frames.length()) {
            val frame = frames.getJSONObject(i)
            val a = frame.getJSONArray("raw")
            val raw = FloatArray(a.length()) { a.getDouble(it).toFloat() }
            val dets = Postprocess.raw(raw, 8, 126, side.threshold("score"), side.threshold("iou"),
                side.threshold("max_det").toInt(), 96, 64, 96, 64, side.outputCoords)
            assertTrue(dets.isNotEmpty())
            val expected = frame.getJSONArray("detections")
            assertEquals(expected.length(), dets.size)
            dets.forEachIndexed { j, d ->
                val e = expected.getJSONObject(j)
                assertEquals(e.getInt("anchor_index"), d.anchorIndex)
                assertEquals(e.getInt("class_index"), d.classIndex)
                assertEquals(e.getDouble("score"), d.score, 1e-7)
                val box = e.getJSONArray("bbox_xywh")
                listOf(d.x, d.y, d.w, d.h).forEachIndexed { k, v -> assertEquals(box.getDouble(k), v, 1e-6) }
            }
            val luminance = frame.getJSONArray("luma")
            assertEquals(96 * 64, luminance.length())
            val luma = IntArray(luminance.length()) { luminance.getInt(it) }
            val holds = QualityGate.evaluate(luma, 96, 64, 2).holdReasons
            if (i == 2) assertEquals(listOf("blur", "low_light"), holds)
            assertTrue(EventAssembly.decide(map, dets, holds, false) is EventAssembly.Decision.Make)
            // JPEG 압축은 Android 쪽이다. 이미지 식별자는 합성 값으로 고정해 사건 구조만 검증한다.
            val f = EventAssembly.FrameFacts(Instant.parse("2026-11-25T00:00:00Z"), ZoneOffset.UTC,
                i.toLong(), frame.getString("file"), 96, 64, "a".repeat(64), 1000)
            val built = EventAssembly.build("00000000-0000-4000-8000-00000000000$i", facts, f, dets, map, holds)
            assertTrue(built.toString(), built is EventAssembly.Outcome.Built)
            val body = (built as EventAssembly.Outcome.Built).body
            assertTrue(body.toByteArray().size <= 64 * 1024)
            val doc = JSONObject(body)
            assertEquals(InspectionEvent.SCHEMA, doc.getString("schema_version"))
            assertEquals("synthetic", doc.getString("data_origin"))
            assertTrue(doc.getJSONObject("model").getString("model_id").contains("random-standin"))
            assertTrue(doc.getJSONObject("model").getString("model_version").contains("random-standin"))
            assertFalse(doc.has("delivery"))
        }
    }
}

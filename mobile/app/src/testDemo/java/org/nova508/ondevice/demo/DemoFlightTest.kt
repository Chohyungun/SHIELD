package org.nova508.ondevice.demo

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nova508.ondevice.model.ClassMaps
import java.io.File
import java.security.MessageDigest

/** 시험용 모델 바이트로 직접 촬영의 모델 선택과 세션 설정을 확인한다. */
class DemoFlightTest {
    @get:Rule val tmp = TemporaryFolder()
    private val bundle get() = File(requireNotNull(System.getProperty("nova508.demoBundle")))
    private val standin get() = File(bundle, "assets/demo/models/tiny_demo_fp32.json").readText()
    private val weights = ByteArray(257) { (it % 251).toByte() }

    private fun sha256(data: ByteArray) =
        MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }

    /** 대역 sidecar 를 등록된 스크래치 1클래스 맵 모양으로 바꾼다. */
    private fun realLike(file: String = "m_fp16.tflite", edit: (JSONObject) -> Unit = {}): String {
        val map = ClassMaps.E01_SCRATCH_NC1_V1
        val o = JSONObject(standin)
            .put("artifact_file", file).put("artifact_bytes", weights.size).put("artifact_sha256", sha256(weights))
            .put("class_map_version", map.version).put("class_map_sha256", map.fileSha256)
            .put("classes", JSONArray().put(JSONObject().put("index", 0).put("category_id", 302).put("name_en", "scratch")))
            .put("model_id", "unit-test-real-like-fp16").put("model_version", "0.0.0-unit-test")
        o.getJSONObject("output").put("shape", JSONArray(listOf(1, 5, 126)))
        edit(o)
        return o.toString()
    }

    private fun dir(root: File) = File(root, "models/${DemoFlight.MODEL_DIR}").also { it.mkdirs() }
    private fun pair(root: File, name: String = "m_fp16", sidecar: String = realLike("$name.tflite")) {
        File(dir(root), "$name.tflite").writeBytes(weights)
        File(dir(root), "$name.json").writeText(sidecar)
    }
    private fun unavailable(root: File): String {
        val r = DemoFlight.pick(root)
        assertTrue("expected unavailable, got $r", r is DemoFlight.Unavailable)
        return (r as DemoFlight.Unavailable).reason
    }

    private fun apk(
        sidecar: String = realLike("packaged.tflite"),
        modelBytes: ByteArray = weights,
        names: Array<String> = arrayOf("packaged.tflite", "packaged.json"),
        onOpenModel: () -> Unit = {},
    ) = DemoFlight.EmbeddedAssets({ names }) { name ->
        when (name) {
            "packaged.tflite" -> modelBytes.inputStream().also { onOpenModel() }
            "packaged.json" -> sidecar.byteInputStream()
            else -> error("unexpected asset: $name")
        }
    }

    @Test fun exactlyOneVerifiedRealModelPairIsReady() {
        val root = tmp.newFolder()
        pair(root)
        val r = DemoFlight.pick(root)
        assertTrue("$r", r is DemoFlight.Ready)
        r as DemoFlight.Ready
        assertEquals("m_fp16.tflite", r.file)
        assertEquals("unit-test-real-like-fp16", r.sidecar.modelId)
        assertFalse(r.embedded)
        assertEquals("${DemoFlight.MODEL_DIR}/m_fp16.tflite", DemoFlight.config(r.path, gpu = true, airborne = true, overlay = false).model)
    }

    @Test fun embeddedPairIsInstalledOnceAndTakesPrecedenceOverFlightFiles() {
        val root = tmp.newFolder()
        pair(root)
        var reads = 0
        val assets = apk { reads++ }
        val r = DemoFlight.pick(root, assets) as DemoFlight.Ready
        assertTrue(r.embedded)
        assertEquals("packaged.tflite", r.file)
        assertEquals("unit-test-real-like-fp16", r.sidecar.modelId)
        assertEquals(sha256(weights), r.sidecar.artifactSha256)
        assertArrayEquals(weights, File(root, "models/${r.path}").readBytes())
        assertEquals(r.path, DemoFlight.config(r.path, gpu = true, airborne = false, overlay = true).model)
        assertEquals(r.path, (DemoFlight.pick(root, assets) as DemoFlight.Ready).path)
        assertEquals(1, reads)
    }

    @Test fun corruptEmbeddedAssetFailsClosedAndLeavesNoPartialInstall() {
        val root = tmp.newFolder()
        pair(root)
        val badAssets = apk(modelBytes = weights + 1)
        assertTrue((DemoFlight.pick(root, badAssets) as DemoFlight.Unavailable).reason.contains("sha256"))
        assertTrue(File(root, "models/embedded").listFiles().orEmpty().isEmpty())
        assertTrue(DemoFlight.pick(root, apk()) is DemoFlight.Ready)
    }

    @Test fun missingEmbeddedPairAndTamperedInstalledPairBothFailClosed() {
        val root = tmp.newFolder()
        pair(root)
        val missing = apk(names = emptyArray())
        assertTrue(DemoFlight.pick(root, missing) is DemoFlight.Unavailable)
        val assets = apk()
        val r = DemoFlight.pick(root, assets) as DemoFlight.Ready
        File(root, "models/${r.path}").writeBytes(weights + 1)
        assertTrue((DemoFlight.pick(root, assets) as DemoFlight.Unavailable).reason.contains("sha256"))
    }

    @Test fun missingEmptyOrAmbiguousFolderIsUnavailable() {
        assertTrue(unavailable(tmp.newFolder()).isNotBlank())
        val empty = tmp.newFolder(); dir(empty)
        assertTrue(unavailable(empty).isNotBlank())
        val two = tmp.newFolder(); pair(two, "a"); pair(two, "b")
        assertTrue(unavailable(two).isNotBlank())
        val noSidecar = tmp.newFolder(); File(dir(noSidecar), "m.tflite").writeBytes(weights)
        assertTrue(unavailable(noSidecar).isNotBlank())
        val extra = tmp.newFolder(); pair(extra); File(dir(extra), "notes.txt").writeText("x")
        assertTrue(unavailable(extra).isNotBlank())
        val nested = tmp.newFolder(); pair(nested); File(dir(nested), "sub").mkdirs()
        assertTrue(unavailable(nested).isNotBlank())
    }

    @Test fun wrongBytesWrongNameOrBrokenSidecarIsUnavailable() {
        val tampered = tmp.newFolder(); pair(tampered)
        File(dir(tampered), "m_fp16.tflite").writeBytes(weights + 1)
        assertTrue(unavailable(tampered).isNotBlank())
        val renamed = tmp.newFolder(); pair(renamed, "m_fp16", realLike("other.tflite"))
        assertTrue(unavailable(renamed).isNotBlank())
        val broken = tmp.newFolder(); pair(broken, "m_fp16", "{")
        assertTrue(unavailable(broken).isNotBlank())
    }

    @Test fun standInSyntheticAndEventlessModelsAreRefused() {
        // 합성 클래스 맵의 대역 모델은 직접 촬영 운용에 쓰지 않는다.
        val synth = tmp.newFolder()
        pair(synth, "m_fp16", JSONObject(standin).put("artifact_file", "m_fp16.tflite")
            .put("artifact_sha256", sha256(weights)).put("artifact_bytes", weights.size).toString())
        assertTrue(unavailable(synth).isNotBlank())
        // 등록되지 않은 맵은 사건을 만들지 못하므로 거부한다.
        val unregistered = tmp.newFolder()
        pair(unregistered, "m_fp16", realLike { it.put("class_map_version", "m507-scratch-nc1") })
        assertTrue(unavailable(unregistered).isNotBlank())
        // 등록 맵인데 지문이 다르면 거부한다.
        val wrongMap = tmp.newFolder()
        pair(wrongMap, "m_fp16", realLike { it.put("class_map_sha256", "0".repeat(64)) })
        assertTrue(unavailable(wrongMap).isNotBlank())
    }

    @Test fun sessionIsOwnCaptureCameraFlightWithChosenOptions() {
        val air = DemoFlight.config("flight/m.tflite", gpu = true, airborne = true, overlay = false)
        assertEquals("flight", air.mode)
        assertEquals("camera", air.input)
        assertEquals("own_capture", air.origin)
        assertEquals("airborne", air.capture)
        assertEquals("gpu", air.accel)
        assertEquals("model", air.detector)
        assertFalse(air.s1Analysis)
        assertTrue(air.saveEventFrames)
        assertFalse(air.overlay)
        val hand = DemoFlight.config("flight/m.tflite", gpu = false, airborne = false, overlay = true)
        assertEquals("handheld", hand.capture)
        assertEquals("cpu", hand.accel)
        assertTrue(hand.overlay)
        assertEquals("own_capture", hand.origin)
    }

    @Test fun badgeNamesOwnCaptureAndMakesNoAccuracyClaim() {
        assertTrue(DemoFlight.BADGE.contains("직접 촬영"))
        assertTrue(DemoFlight.BADGE.contains("정확도 평가 아님"))
        assertFalse(DemoFlight.BADGE.contains("합성"))
        assertFalse(DemoFlight.BADGE.contains("대역"))
    }
}

package org.nova508.ondevice.demo

import org.json.JSONObject
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.session.SessionConfig
import java.io.File
import java.security.MessageDigest

/** 데모 source set 전용. 같은 합성 세 장을 실제 모델 경로로 읽으며 외부 Intent 설정은 받지 않는다. */
object DemoBundle {
    const val MODEL = "tiny_demo_fp32.tflite"
    /** 화면의 그림 영역에 항상 보이는 한 줄. 측정 판정(S1)과 별개 빌드라는 사실은 정보 판에 적는다. */
    const val BADGE = "합성 그림과 랜덤 초기화 대역 모델, 정확도 평가 아님"
    // export/configs/demo_bundle_v1.json 바이트. 생성 환경이 달라지면 조용히 새 묶음으로 대체하지 않는다.
    private const val BUNDLE_SHA256 = "f321565e78f73ebfd062117645d8d9b780055cab6dc7002dc828ca2ee049e49c"
    private val paths = listOf("models/$MODEL", "models/tiny_demo_fp32.json",
        "inputs/demo-fixed/01-grid.png", "inputs/demo-fixed/02-stripes.png", "inputs/demo-fixed/03-dark.png")

    fun config() = SessionConfig(input = "file_images", inputPath = "demo-fixed", model = MODEL,
        dataOrigin = "synthetic", detector = "model", s1Analysis = false, accel = "cpu",
        warmupFrames = 0, warmupMinS = 0.0, measureFrames = 3, saveEventFrames = false,
        tag = "random-standin-demo", overlay = true)

    /** APK assets의 목록·바이트를 먼저 검증한 뒤 앱 전용 models/inputs에 복사한다. */
    fun install(root: File, read: (String) -> ByteArray): ModelSidecar {
        val manifestBytes = read("bundle.json")
        require(sha256(manifestBytes) == BUNDLE_SHA256) { "demo pinned bundle hash" }
        val doc = JSONObject(manifestBytes.toString(Charsets.UTF_8))
        require(doc.getInt("bundle_version") == 1 && doc.getString("data_origin") == "synthetic" &&
            doc.getString("model_kind") == "random-standin" && doc.getString("model_file") == MODEL &&
            doc.getString("input_dir") == "demo-fixed" && doc.getInt("input_count") == 3) { "demo bundle identity" }
        val files = doc.getJSONArray("files")
        require(files.length() == paths.size) { "demo asset count" }
        val bytes = paths.mapIndexed { i, path ->
            val entry = files.getJSONObject(i)
            require(entry.getString("path") == path) { "demo asset path" }
            read(path).also { data ->
                require(data.size.toLong() == entry.getLong("bytes") && sha256(data) == entry.getString("sha256")) { "demo asset hash/size" }
            }
        }
        val side = ModelSidecar.parse(bytes[1].toString(Charsets.UTF_8))
        require(side.sidecarVersion == 2 && side.classMapVersion == "synth-cmap-0" &&
            side.modelId.contains("random-standin") && side.modelVersion.contains("random-standin") &&
            side.artifactFile == MODEL && side.artifactSha256 == doc.getString("artifact_sha256")) { "demo sidecar identity" }
        require(side.eventsDisabledReason() == null && side.classMapForEvents() != null) { "demo events disabled" }
        val inputDir = File(root, "inputs/demo-fixed")
        val expected = paths.drop(2).map { File(it).name }.toSet()
        require(inputDir.listFiles()?.all { it.isFile && it.name in expected } != false) { "unexpected demo input" }
        paths.zip(bytes).forEach { (path, data) ->
            File(root, path).also { file -> file.parentFile!!.mkdirs(); file.writeBytes(data) }
        }
        side.verify(File(root, "models/$MODEL"))
        return side
    }

    private fun sha256(data: ByteArray) =
        MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
}

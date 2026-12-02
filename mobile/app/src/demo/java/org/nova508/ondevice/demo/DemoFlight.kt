package org.nova508.ondevice.demo

import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.session.SessionConfig
import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * 직접 촬영에서 내장 모델을 우선 사용한다. 내장 옵션을 끈 빌드는 앱 전용 저장소의
 * `models/flight/` 한 벌을 쓴다. 세션 실행기도 모델을 열기 전에 sha256을 확인한다.
 */
object DemoFlight {
    const val MODEL_DIR = "flight"
    const val EMBEDDED_ASSET_DIR = "embedded-model"
    private const val EMBEDDED_MODEL_DIR = "embedded"
    const val BADGE = "직접 촬영 화면, 정확도 평가 아님"

    class EmbeddedAssets(val list: () -> Array<String>?, val open: (String) -> InputStream)

    sealed interface Model
    data class Ready(val file: String, val sidecar: ModelSidecar, val directory: String = MODEL_DIR) : Model {
        val path: String get() = "$directory/$file"
        val embedded: Boolean get() = directory != MODEL_DIR
    }
    data class Unavailable(val reason: String) : Model

    /** 폴더에 그 한 벌 말고 다른 항목이 있으면 고르지 않는다(어느 모델로 찍었는지가 흐려진다). */
    fun pick(root: File, embedded: EmbeddedAssets? = null): Model {
        if (embedded != null) return pickEmbedded(root, embedded)
        val dir = File(root, "models/$MODEL_DIR")
        val entries = dir.listFiles()?.toList() ?: return Unavailable("모델 폴더(models/$MODEL_DIR)가 없습니다.")
        val models = entries.filter { it.isFile && it.extension == "tflite" }
        if (models.size != 1) return Unavailable("모델 파일이 ${models.size}개입니다. 하나만 있어야 합니다.")
        val model = models.single()
        val side = File(dir, model.nameWithoutExtension + ".json")
        if (!side.isFile) return Unavailable("모델 설명 파일(${side.name})이 없습니다.")
        if (entries.any { it != model && it != side }) return Unavailable("모델 폴더에 예상하지 않은 항목이 있습니다.")
        return try {
            val sidecar = checkedSidecar(model.name, side.readText())
            sidecar.verify(model)
            Ready(model.name, sidecar)
        } catch (e: Exception) {
            Unavailable(e.message?.takeIf { it.isNotBlank() } ?: "모델 설명을 읽지 못했습니다.")
        }
    }

    @Synchronized
    private fun pickEmbedded(root: File, assets: EmbeddedAssets): Model {
        return try {
            val names = assets.list().orEmpty()
            val model = names.singleOrNull { it.endsWith(".tflite") }
            require(names.size == 2 && model != null && model.removeSuffix(".tflite").isNotBlank() &&
                '/' !in model && '\\' !in model) { "APK에 모델 한 벌이 없습니다." }
            val side = model.removeSuffix(".tflite") + ".json"
            require(side in names) { "APK에 모델 설명 파일이 없습니다." }
            val bytes = assets.open(side).use { it.readBytes() }
            val sidecar = checkedSidecar(model, bytes.toString(Charsets.UTF_8))
            // 설명 파일만 바뀐 업데이트도 기존 설치본과 별개로 저장한다.
            val key = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            val directory = "$EMBEDDED_MODEL_DIR/$key"
            val target = File(root, "models/$directory")
            if (target.exists()) {
                require(File(target, side).readBytes().contentEquals(bytes)) { "저장된 모델 설명이 APK와 다릅니다." }
                sidecar.verify(File(target, model))
            } else {
                val parent = requireNotNull(target.parentFile)
                check(parent.isDirectory || parent.mkdirs()) { "앱 저장소에 모델 폴더를 만들지 못했습니다." }
                val staging = Files.createTempDirectory(parent.toPath(), ".install-").toFile()
                try {
                    val modelFile = File(staging, model)
                    assets.open(model).use { input -> modelFile.outputStream().use { input.copyTo(it) } }
                    sidecar.verify(modelFile)
                    File(staging, side).writeBytes(bytes)
                    Files.move(staging.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE)
                } finally {
                    staging.deleteRecursively()
                }
            }
            Ready(model, sidecar, directory)
        } catch (e: Exception) {
            Unavailable("내장 모델 확인 실패: ${e.message?.takeIf { it.isNotBlank() } ?: "파일을 읽지 못했습니다."}")
        }
    }

    private fun checkedSidecar(model: String, text: String): ModelSidecar = ModelSidecar.parse(text).also { sidecar ->
        require(sidecar.sidecarVersion == 2) { "모델 설명 판이 2가 아닙니다." }
        require(sidecar.artifactFile == model) { "모델 설명이 가리키는 파일 이름이 다릅니다." }
        require(sidecar.classMapVersion != ClassMaps.SYNTH_CMAP_0.version) { "합성 대역 모델은 직접 촬영 운용에 쓰지 않습니다." }
        require(sidecar.eventsDisabledReason() == null && sidecar.classMapForEvents() != null) { "사건을 만들 수 없는 모델입니다." }
    }

    fun config(modelPath: String, gpu: Boolean, airborne: Boolean, overlay: Boolean) = SessionConfig(
        mode = "flight", input = "camera", capture = if (airborne) "airborne" else "handheld",
        model = modelPath, accel = if (gpu) "gpu" else "cpu", dataOrigin = "own_capture",
        detector = "model", s1Analysis = false, tag = "stage-e-own-capture", overlay = overlay)
}

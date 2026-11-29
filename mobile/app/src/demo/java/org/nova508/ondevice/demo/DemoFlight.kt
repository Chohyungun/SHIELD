package org.nova508.ondevice.demo

import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.session.SessionConfig
import java.io.File

/**
 * 단계 E 전용: 직접 촬영 운용(폰 카메라 + 실제 모델). 모델은 APK 에 싣지 않고 앱 전용 저장소
 * `models/flight/` 에 넣은 한 벌(`.tflite` + 같은 이름 `.json`)만 쓴다. 파일 sha256 은 여기서 한 번,
 * 세션 실행기가 열기 전에 한 번 더 대조한다.
 */
object DemoFlight {
    const val MODEL_DIR = "flight"
    const val BADGE = "직접 촬영 화면, 정확도 평가 아님"

    sealed interface Model
    data class Ready(val file: String, val sidecar: ModelSidecar) : Model
    data class Unavailable(val reason: String) : Model

    /** 폴더에 그 한 벌 말고 다른 항목이 있으면 고르지 않는다(어느 모델로 찍었는지가 흐려진다). */
    fun pick(root: File): Model {
        val dir = File(root, "models/$MODEL_DIR")
        val entries = dir.listFiles()?.toList() ?: return Unavailable("모델 폴더(models/$MODEL_DIR)가 없습니다.")
        val models = entries.filter { it.isFile && it.extension == "tflite" }
        if (models.size != 1) return Unavailable("모델 파일이 ${models.size}개입니다. 하나만 있어야 합니다.")
        val model = models.single()
        val side = File(dir, model.nameWithoutExtension + ".json")
        if (!side.isFile) return Unavailable("모델 설명 파일(${side.name})이 없습니다.")
        if (entries.any { it != model && it != side }) return Unavailable("모델 폴더에 예상하지 않은 항목이 있습니다.")
        return try {
            val sidecar = ModelSidecar.parse(side.readText())
            require(sidecar.sidecarVersion == 2) { "모델 설명 판이 2가 아닙니다." }
            require(sidecar.artifactFile == model.name) { "모델 설명이 가리키는 파일 이름이 다릅니다." }
            require(sidecar.classMapVersion != ClassMaps.SYNTH_CMAP_0.version) { "합성 대역 모델은 직접 촬영 운용에 쓰지 않습니다." }
            require(sidecar.eventsDisabledReason() == null && sidecar.classMapForEvents() != null) { "사건을 만들 수 없는 모델입니다." }
            sidecar.verify(model)
            Ready(model.name, sidecar)
        } catch (e: Exception) {
            Unavailable(e.message?.takeIf { it.isNotBlank() } ?: "모델 설명을 읽지 못했습니다.")
        }
    }

    fun config(file: String, gpu: Boolean, airborne: Boolean, overlay: Boolean) = SessionConfig(
        mode = "flight", input = "camera", capture = if (airborne) "airborne" else "handheld",
        model = "$MODEL_DIR/$file", accel = if (gpu) "gpu" else "cpu", dataOrigin = "own_capture",
        detector = "model", s1Analysis = false, tag = "stage-e-own-capture", overlay = overlay)
}

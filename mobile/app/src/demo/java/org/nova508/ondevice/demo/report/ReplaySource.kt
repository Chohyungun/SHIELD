package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.nova508.ondevice.demo.CameraImport
import java.io.File
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.format.DateTimeFormatter
import java.time.format.ResolverStyle
import java.util.Locale

/** Contract v1.1 A. Transport preserves the values from the original camera file and the replayed bytes. */
internal class ReplaySource private constructor(
    val json: JSONObject, val media: CameraImport, val sessionDeviceModel: String,
) {
    val isPhoto: Boolean get() = media == CameraImport.DCIM_PHOTO

    fun verifyFile(video: File) {
        require(video.digest() == json.getString("replayed_sha256") &&
            (isPhoto || video.length() == json.getLong("original_bytes"))) { "재생 파일의 지문 또는 크기가 다릅니다" }
    }

    companion object {
        private val keys = setOf("media", "original_path", "original_sha256", "original_bytes", "captured_at",
            "device_model", "replayed_sha256", "transform")
        private val exifDate = DateTimeFormatter.ofPattern("uuuu:MM:dd HH:mm:ss", Locale.ROOT)
            .withResolverStyle(ResolverStyle.STRICT)

        fun parse(raw: JSONObject?, device: String?): ReplaySource {
            require(raw != null && raw.keys().asSequence().toSet() == keys) { "일반 카메라 원본 정보 누락" }
            require(!device.isNullOrBlank() && device.none(Char::isISOControl)) { "재분석 세션의 기기 모델이 누락됐습니다" }
            fun text(key: String): String = (raw.opt(key) as? String)?.takeIf {
                it.isNotBlank() && it.none(Char::isISOControl)
            } ?: throw IllegalArgumentException("일반 카메라 원본 정보 오류")
            val media = CameraImport.read(text("media"))
            val path = text("original_path")
            require(path.startsWith("/sdcard/DCIM/") && '\\' !in path &&
                path.removePrefix("/sdcard/DCIM/").split('/').none { it.isBlank() || it == "." || it == ".." }) {
                "일반 카메라 원본 경로는 DCIM 아래여야 합니다"
            }
            val suffix = path.substringAfterLast('.').lowercase(Locale.ROOT)
            val photo = media == CameraImport.DCIM_PHOTO
            require(if (photo) suffix in setOf("jpg", "jpeg") else suffix == "mp4") { "원본 파일 종류가 다릅니다" }
            val original = text("original_sha256")
            val replayed = text("replayed_sha256")
            val bytes = raw.opt("original_bytes")
            require(hashPattern.matches(original) && hashPattern.matches(replayed) &&
                (bytes is Int || bytes is Long) && raw.getLong("original_bytes") > 0 &&
                (if (photo) original != replayed else original == replayed)) { "원본과 재생 파일의 지문 또는 크기가 맞지 않습니다" }
            require(text("transform") == media.transform) { "일반 카메라 변환 기록이 다릅니다" }
            if (!raw.isNull("captured_at")) {
                val timestamp = text("captured_at")
                require(runCatching { LocalDateTime.parse(timestamp, exifDate) }.isSuccess ||
                    runCatching { OffsetDateTime.parse(timestamp) }.isSuccess ||
                    runCatching { LocalDateTime.parse(timestamp) }.isSuccess) { "원본 촬영 시각 형식이 올바르지 않습니다" }
            }
            val originModel = if (raw.isNull("device_model")) null else text("device_model")
            require(!photo || originModel != null) { "사진 EXIF 기기 모델이 누락됐습니다" }
            require(originModel == null || originModel == device) { "원본과 재분석 세션의 기기 모델이 다릅니다" }
            return ReplaySource(raw, media, device)
        }
    }
}

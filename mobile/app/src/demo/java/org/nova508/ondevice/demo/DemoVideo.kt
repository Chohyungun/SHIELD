package org.nova508.ondevice.demo

import android.os.SystemClock
import org.json.JSONObject
import org.nova508.ondevice.input.Frame
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.demo.report.ReplaySource
import org.nova508.ondevice.session.SessionConfig
import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.LinkOption
import java.util.concurrent.CancellationException
import java.util.concurrent.TimeUnit

internal object DemoVideo {
    const val BADGE = "촬영 영상 재생, 정확도 평가 아님"

    fun config(modelPath: String, gpu: Boolean, slow: Boolean = false, validation: Boolean = false) = SessionConfig(
        mode = "flight", input = "file_video", inputPath = if (validation) "validation-video" else "gallery-video",
        model = modelPath, accel = if (gpu) "gpu" else "cpu", pacing = if (slow) "max" else "realtime",
        dataOrigin = if (validation) "aihub_71447" else "own_capture", detector = "model",
        tag = if (validation) "stage-g-validation-video" else "stage-g-own-video", saveEventFrames = false, overlay = true,
    )

    fun copyToCache(cacheDir: File, cancelled: () -> Boolean, reserve: Long = 0L, open: () -> InputStream): File {
        val file = File.createTempFile("demo-video-", ".cache", cacheDir)
        try {
            open().use { input ->
                file.outputStream().use { output ->
                    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                    var headroom = if (reserve == 0L) Long.MAX_VALUE else 0L
                    while (!cancelled()) {
                        val count = input.read(buffer)
                        if (count < 0) return file
                        if (headroom < count) {
                            headroom = minOf(4L * 1024 * 1024, cacheDir.usableSpace - reserve)
                            if (headroom < count) throw java.io.IOException("storage_low")
                        }
                        output.write(buffer, 0, count)
                        headroom -= count
                    }
                }
            }
            throw CancellationException()
        } catch (e: Exception) {
            file.delete()
            throw e
        }
    }
}

internal object DemoValidationVideo {
    const val EXTRA = "org.nova508.demo.extra.VALIDATION_VIDEO"
    const val OWN_EXTRA = "org.nova508.demo.extra.OWN_REHEARSAL_VIDEO"
    const val DIRECTORY = "validation"
    const val BADGE = "검증 영상 재생, 정확도 평가 아님"
    private val filename = Regex("""[A-Za-z0-9_.-]+\.mp4""")

    fun resolve(root: File?, name: String?): File {
        require(name != null && filename.matches(name) && ".." !in name) {
            "검증 영상에는 올바른 .mp4 파일 이름만 지정하세요."
        }
        checkNotNull(root) { "검증 영상 폴더에 접근할 수 없습니다." }
        val video = File(root, name)
        check(Files.isRegularFile(video.toPath(), LinkOption.NOFOLLOW_LINKS) && video.canRead()) {
            "앱 전용 검증 영상 폴더에 해당 파일이 없습니다."
        }
        return video
    }

    fun inputInfo(info: JSONObject, video: File): JSONObject =
        info.put("kind", "validation_video").put("file", video.name).put("bytes", video.length())
}

internal enum class CameraImport(val sourceMedia: String, val transform: String) {
    DCIM_VIDEO("phone_dcim_mp4", "none"),
    DCIM_PHOTO("phone_dcim_jpeg", "exif_rotate+fit_long1280_even+2s_4fps_h264");

    companion object {
        const val EXTRA = "org.nova508.demo.extra.OWN_CAMERA_VIDEO"
        const val PROVENANCE_EXTRA = "org.nova508.demo.extra.OWN_CAMERA_PROVENANCE"
        const val DIRECTORY = "own-camera"
        const val KIND = "own_camera_video"

        fun read(value: String?): CameraImport = values().singleOrNull { it.sourceMedia == value }
            ?: throw IllegalArgumentException("원본 종류를 지정하세요")
    }
}

/** 비디오 시각이 오기 전에는 프레임을 넘기지 않는다. 늦은 프레임의 드롭 집계는 실행기가 맡는다. */
internal class DemoVideoClock(
    private val nowNs: () -> Long,
    private val sleepNs: (Long) -> Unit,
) {
    private var firstPtsUs: Long? = null
    private var lastPtsUs: Long? = null
    private var startNs = 0L
    var lastIntervalUs = 0L
        private set

    fun await(ptsUs: Long, cancelled: () -> Boolean): Boolean {
        if (cancelled()) return false
        val previous = lastPtsUs
        val first = firstPtsUs
        if (first == null || (previous != null && ptsUs < previous)) {
            firstPtsUs = ptsUs
            startNs = nowNs()
            lastIntervalUs = 0L
        } else if (previous != null && ptsUs > previous) {
            lastIntervalUs = ptsUs - previous
        }
        lastPtsUs = ptsUs
        val dueNs = TimeUnit.MICROSECONDS.toNanos(ptsUs - requireNotNull(firstPtsUs))
        while (!cancelled()) {
            val waitNs = dueNs - (nowNs() - startNs)
            if (waitNs <= 0) return true
            sleepNs(minOf(waitNs, TimeUnit.MILLISECONDS.toNanos(50)))
        }
        return false
    }
}

internal class DemoVideoSource(
    private val source: FrameSource,
    private val cancelled: () -> Boolean,
    private val validationFile: File? = null,
    private val ownRehearsal: Boolean = false,
    private val replaySource: ReplaySource? = null,
) : FrameSource by source {
    private val clock = DemoVideoClock(SystemClock::elapsedRealtimeNanos, TimeUnit.NANOSECONDS::sleep)
    private val intervalUs = runCatching { source.frameIntervalUs() }.getOrDefault(0L)

    override fun frameIntervalUs() = if (intervalUs > 0) intervalUs else clock.lastIntervalUs

    override fun info(): JSONObject {
        val info = source.info()
        val video = validationFile
        if (video != null) return DemoValidationVideo.inputInfo(info, video).also {
            when {
                replaySource != null -> it.put("kind", CameraImport.KIND).put("source_media", replaySource.media.sourceMedia)
                    .put("replay_source", replaySource.json)
                ownRehearsal -> it.put("kind", "own_rehearsal_video")
            }
        }
        info.remove("file")
        return info
    }

    override fun next(timeoutMs: Long): Frame? {
        if (cancelled()) return null
        val frame = source.next(timeoutMs) ?: return null
        return frame.takeIf { clock.await(it.ptsUs, cancelled) }
    }
}

package org.nova508.ondevice.input

import android.graphics.BitmapFactory
import android.os.SystemClock
import org.json.JSONObject
import java.io.File

/** 앱 저장소 폴더의 이미지들을 이름순으로 재생. 수신 = 파일 바이트 읽기, decode = BitmapFactory. */
class ImageFolderSource(
    private val dir: File,
    private val loop: Boolean,
    override val captureSource: String = "file_replay",
) : FrameSource {
    private val files = dir.listFiles { f -> f.extension.lowercase() in setOf("png", "jpg", "jpeg", "webp") }
        ?.sortedBy { it.name } ?: emptyList()
    private var pos = 0
    private var index = 0L

    init {
        require(files.isNotEmpty()) { "no images in ${dir.name}" }
    }

    override fun info(): JSONObject = JSONObject().put("kind", "file_images").put("dir", dir.name)
        .put("files", files.size).put("loop", loop)

    override fun next(timeoutMs: Long): Frame? {
        if (pos >= files.size) {
            if (!loop) return null
            pos = 0
        }
        val f = files[pos++]
        val t0 = SystemClock.elapsedRealtimeNanos()
        val bytes = f.readBytes()
        val t1 = SystemClock.elapsedRealtimeNanos()
        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: error("decode failed: ${f.name}")
        val t2 = SystemClock.elapsedRealtimeNanos()
        return Frame(index++, bmp, 0, t0, t1, t2, sourceRef = f.name)
    }

    override fun close() {}
}

package org.nova508.ondevice.input

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.os.SystemClock
import org.json.JSONObject
import org.nova508.ondevice.inference.Orientation
import java.io.File
import java.time.Instant

/**
 * 앱 저장소 폴더의 이미지들을 이름순으로 재생. 수신 = 파일 바이트 읽기, decode = BitmapFactory + EXIF 적용.
 *
 * 입력 좌표는 configs/train/model_io_v01.md에 설명한 EXIF 적용 프레임 기준이다. BitmapFactory 는 EXIF 회전을 적용하지 않으므로 여기서
 * [Orientation] 대응을 한 번만 적용한다(filter=false). ImageDecoder 로 바꾸면 EXIF 가 자동 적용되어 두 번 돈다 —
 * 바꾸지 않는다. Orientation 은 시작할 때 파일마다 한 번 읽어 header 에 분포를 적고, 읽기 예외가 난 파일은
 * 재생 목록에서 빼고 그 수를 info(header · footer)에 남긴다. 1~8 밖 값은 항등이다.
 */
class ImageFolderSource(
    private val dir: File,
    private val loop: Boolean,
    override val captureSource: String = "file_replay",
) : FrameSource {
    private val candidates = dir.listFiles { f -> f.extension.lowercase() in setOf("png", "jpg", "jpeg", "webp") }
        ?.sortedBy { it.name } ?: emptyList()
    private val orientationRaw = LinkedHashMap<String, String>()   // 파일명 → EXIF 원값("none" · 숫자)
    private val orientation = HashMap<String, Int>()               // 파일명 → 적용 값(1~8)
    private val exifReadFailed = ArrayList<String>()
    private val files: List<File>
    private var pos = 0
    private var index = 0L

    init {
        val ok = ArrayList<File>()
        for (f in candidates) {
            val raw = runCatching { ExifInterface(f.absolutePath).getAttribute(ExifInterface.TAG_ORIENTATION) }
            if (raw.isFailure) {
                exifReadFailed += f.name
                continue
            }
            val text = raw.getOrNull()
            orientationRaw[f.name] = text ?: "none"
            orientation[f.name] = Orientation.normalize(text?.trim()?.toIntOrNull())
            ok += f
        }
        files = ok
        require(files.isNotEmpty()) { "no readable images in ${dir.name}" }
    }

    override fun info(): JSONObject {
        val dist = JSONObject()
        orientationRaw.values.groupingBy { it }.eachCount().toSortedMap().forEach { (k, v) -> dist.put(k, v) }
        return JSONObject().put("kind", "file_images").put("dir", dir.name)
            .put("files", files.size).put("loop", loop)
            .put("frame", "exif_applied")
            .put("exif_orientation_raw_counts", dist)
            .put("exif_read_failed", exifReadFailed.size)
    }

    override fun next(timeoutMs: Long): Frame? {
        if (pos >= files.size) {
            if (!loop) return null
            pos = 0
        }
        val f = files[pos++]
        val t0 = SystemClock.elapsedRealtimeNanos()
        val bytes = f.readBytes()
        val t1 = SystemClock.elapsedRealtimeNanos()
        val wall = Instant.now()  // replay_frame_read: 파일 바이트 읽기 끝
        val stored = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: error("decode failed: ${f.name}")
        val o = orientation[f.name] ?: 1
        val bmp = if (o == 1) stored else {
            val m = Matrix().apply { setValues(Orientation.matrixValues(o, stored.width, stored.height)) }
            Bitmap.createBitmap(stored, 0, 0, stored.width, stored.height, m, false)
        }
        val t2 = SystemClock.elapsedRealtimeNanos()
        return Frame(index++, bmp, 0, t0, t1, t2, sourceRef = f.name, wall = wall)
    }

    override fun close() {}
}

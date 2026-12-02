package org.nova508.ondevice.demo

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.SystemClock
import org.json.JSONObject
import org.nova508.ondevice.inference.Orientation
import org.nova508.ondevice.inference.Yuv
import org.nova508.ondevice.input.Frame
import org.nova508.ondevice.input.FrameSource
import java.io.File
import java.nio.ByteBuffer
import java.time.Instant
import kotlin.math.roundToInt

/** 갤러리 재생 전용. 코덱은 원본을 읽고 RGB 변환과 이후 처리는 축소된 프레임에서 수행한다. */
internal class DemoVideoDecoder(file: File, private val modelSide: Int, private val cancelled: () -> Boolean) : FrameSource {
    private val extractor = MediaExtractor()
    private val codec: MediaCodec
    private val info = MediaCodec.BufferInfo()
    private val bytes = file.length()
    private val mime: String
    private val width: Int
    private val height: Int
    private val fps: Int
    private val rotation: Int
    private val orientation: Int
    private var fullRange = false
    private var inputEnded = false
    private var outputEnded = false
    private var index = 0L
    private var scaled: DemoVideoPixels? = null
    private val samples = HashMap<Long, Sample>()

    private data class Sample(val start: Long, val end: Long, val wall: Instant)

    init {
        try {
            extractor.setDataSource(file.absolutePath)
            val track = (0 until extractor.trackCount).first {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
            }
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            mime = requireNotNull(format.getString(MediaFormat.KEY_MIME))
            width = format.getInteger(MediaFormat.KEY_WIDTH)
            height = format.getInteger(MediaFormat.KEY_HEIGHT)
            fps = runCatching { format.getInteger(MediaFormat.KEY_FRAME_RATE) }.getOrDefault(0)
            rotation = format.getInteger(MediaFormat.KEY_ROTATION, 0)
            orientation = Orientation.fromRotationDegrees(rotation)
            fullRange = format.getInteger(MediaFormat.KEY_COLOR_RANGE, 0) == MediaFormat.COLOR_RANGE_FULL
            format.setInteger(MediaFormat.KEY_ROTATION, 0)
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            codec = MediaCodec.createDecoderByType(mime)
            try {
                codec.configure(format, null, null, 0)
                codec.start()
            } catch (e: Exception) {
                codec.release()
                throw e
            }
        } catch (e: Exception) {
            extractor.release()
            throw e
        }
    }

    override val captureSource = "file_replay"
    override fun frameIntervalUs() = if (fps > 0) 1_000_000L / fps else 0L

    override fun info(): JSONObject {
        val size = scaled?.let { Orientation.appliedSize(orientation, it.size.width, it.size.height) }
        return JSONObject().put("kind", "file_video").put("bytes", bytes).put("width", width).put("height", height)
            .put("mime", mime).put("codec", codec.name).put("loop", false)
            .put("rotation_degrees", rotation).put("frame", "rotation_applied")
            .put("frame_rate", if (fps > 0) fps else JSONObject.NULL)
            .put("processing_width", size?.first ?: JSONObject.NULL)
            .put("processing_height", size?.second ?: JSONObject.NULL)
    }

    override fun next(timeoutMs: Long): Frame? {
        while (!outputEnded && !cancelled()) {
            if (!inputEnded) feed()
            val output = codec.dequeueOutputBuffer(info, CODEC_WAIT_US)
            if (output == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val range = codec.outputFormat.getInteger(MediaFormat.KEY_COLOR_RANGE, 0)
                if (range != 0) fullRange = range == MediaFormat.COLOR_RANGE_FULL
            } else if (output >= 0) {
                outputEnded = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                val pts = info.presentationTimeUs
                val bitmap = try {
                    val isConfig = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                    if (!isConfig && (!outputEnded || info.size > 0)) {
                        val image = codec.getOutputImage(output)
                        check(image != null || info.size == 0) { "영상 디코더가 YUV 프레임을 제공하지 않았습니다." }
                        image?.use(::bitmap)
                    } else null
                } finally {
                    codec.releaseOutputBuffer(output, false)
                }
                if (bitmap != null) {
                    val decodedAt = SystemClock.elapsedRealtimeNanos()
                    val received = samples.remove(pts)
                    return Frame(index++, bitmap, pts, received?.start ?: decodedAt,
                        received?.end ?: decodedAt, decodedAt, recvValid = received != null,
                        sourceRef = "pts:$pts", wall = received?.wall ?: Instant.now())
                }
            }
        }
        return null
    }

    private fun feed() {
        val input = codec.dequeueInputBuffer(CODEC_WAIT_US)
        if (input < 0) return
        val buffer = requireNotNull(codec.getInputBuffer(input))
        val start = SystemClock.elapsedRealtimeNanos()
        val length = extractor.readSampleData(buffer, 0)
        val end = SystemClock.elapsedRealtimeNanos()
        if (length < 0) {
            codec.queueInputBuffer(input, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            inputEnded = true
        } else {
            val pts = extractor.sampleTime
            samples[pts] = Sample(start, end, Instant.now())
            codec.queueInputBuffer(input, 0, length, pts, 0)
            extractor.advance()
        }
    }

    private fun bitmap(image: Image): Bitmap {
        val crop = image.cropRect
        val pixels = scaled?.takeIf { it.crop == crop } ?: DemoVideoPixels(crop, modelSide).also { scaled = it }
        val source = pixels.convert(image.planes, fullRange)
        if (orientation == 1) return source
        val matrix = Matrix().apply { setValues(Orientation.matrixValues(orientation, source.width, source.height)) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, false).also {
            if (it !== source) source.recycle()
        }
    }

    override fun close() {
        runCatching { codec.stop() }
        try { codec.release() } finally { extractor.release() }
    }

    private companion object {
        const val CODEC_WAIT_US = 5_000L
    }
}

internal data class DemoVideoSize(val width: Int, val height: Int) {
    companion object {
        fun capped(width: Int, height: Int, modelSide: Int): DemoVideoSize {
            val longest = maxOf(width, height)
            require(width > 0 && height > 0 && modelSide > 0)
            val scale = minOf(1.0, maxOf(960, modelSide).toDouble() / longest)
            return DemoVideoSize((width * scale).roundToInt().coerceAtLeast(1), (height * scale).roundToInt().coerceAtLeast(1))
        }
    }
}

/** 축소할 위치만 읽어 코덱 plane의 패딩·픽셀 간격을 제거한다. */
internal class DemoPlaneSamples(left: Int, top: Int, width: Int, height: Int, outWidth: Int, outHeight: Int) {
    private val columns = IntArray(outWidth) { left + ((it * 2 + 1) * width) / (outWidth * 2) }
    private val rows = IntArray(outHeight) { top + ((it * 2 + 1) * height) / (outHeight * 2) }

    fun copy(buffer: ByteBuffer, rowStride: Int, pixelStride: Int, destination: ByteArray) {
        val start = buffer.position()
        var output = 0
        for (row in rows) {
            val offset = start + row * rowStride
            for (column in columns) destination[output++] = buffer.get(offset + column * pixelStride)
        }
    }
}

private class DemoVideoPixels(val crop: Rect, modelSide: Int) {
    val size = DemoVideoSize.capped(crop.width(), crop.height(), modelSide)
    private val uvWidth = (size.width + 1) / 2
    private val uvHeight = (size.height + 1) / 2
    private val yPlane = DemoPlaneSamples(crop.left, crop.top, crop.width(), crop.height(), size.width, size.height)
    private val uvPlane = DemoPlaneSamples(crop.left / 2, crop.top / 2,
        (crop.right + 1) / 2 - crop.left / 2, (crop.bottom + 1) / 2 - crop.top / 2, uvWidth, uvHeight)
    private val y = ByteArray(size.width * size.height)
    private val u = ByteArray(uvWidth * uvHeight)
    private val v = ByteArray(u.size)
    private val argb = IntArray(y.size)

    fun convert(planes: Array<Image.Plane>, fullRange: Boolean): Bitmap {
        yPlane.copy(planes[0].buffer, planes[0].rowStride, planes[0].pixelStride, y)
        uvPlane.copy(planes[1].buffer, planes[1].rowStride, planes[1].pixelStride, u)
        uvPlane.copy(planes[2].buffer, planes[2].rowStride, planes[2].pixelStride, v)
        Yuv.toArgb(y, u, v, size.width, size.height, size.width, uvWidth, 1, fullRange, argb)
        return Bitmap.createBitmap(argb, size.width, size.height, Bitmap.Config.ARGB_8888)
    }
}

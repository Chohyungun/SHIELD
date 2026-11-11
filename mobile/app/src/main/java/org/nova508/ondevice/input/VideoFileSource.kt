package org.nova508.ondevice.input

import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.SystemClock
import org.json.JSONObject
import org.nova508.ondevice.inference.Yuv
import java.io.File

/**
 * 영상 파일 재생(MediaExtractor + MediaCodec 동기 모드). 수신 = readSampleData 전→후(압축 샘플 1개),
 * decode = 그 pts 의 출력 버퍼 확보 + YUV→RGB 끝까지(스펙 §3-4).
 */
class VideoFileSource(
    private val file: File,
    private val loop: Boolean,
    override val captureSource: String = "file_replay",
) : FrameSource {
    private val extractor = MediaExtractor()
    private val codec: MediaCodec
    private val format: MediaFormat
    private val width: Int
    private val height: Int
    private val recvTimes = HashMap<Long, LongArray>()
    private var inputDone = false
    private var index = 0L
    private var argb: IntArray
    private var fullRange = false

    init {
        extractor.setDataSource(file.absolutePath)
        val track = (0 until extractor.trackCount).first {
            extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
        }
        extractor.selectTrack(track)
        format = extractor.getTrackFormat(track)
        width = format.getInteger(MediaFormat.KEY_WIDTH)
        height = format.getInteger(MediaFormat.KEY_HEIGHT)
        argb = IntArray(width * height)
        codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        codec.configure(format, null, null, 0)
        codec.start()
    }

    override fun info(): JSONObject = JSONObject().put("kind", "file_video").put("file", file.name)
        .put("bytes", file.length()).put("width", width).put("height", height)
        .put("mime", format.getString(MediaFormat.KEY_MIME)).put("codec", codec.name).put("loop", loop)
        .put("frame_rate", if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) format.getInteger(MediaFormat.KEY_FRAME_RATE) else JSONObject.NULL)

    override fun frameIntervalUs(): Long =
        if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) 1_000_000L / format.getInteger(MediaFormat.KEY_FRAME_RATE) else 0

    override fun next(timeoutMs: Long): Frame? {
        val info = MediaCodec.BufferInfo()
        while (true) {
            if (!inputDone) feedOne()
            val out = codec.dequeueOutputBuffer(info, 10_000)
            when {
                out >= 0 -> {
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                        codec.releaseOutputBuffer(out, false)
                        if (!loop) return null
                        restart()
                        continue
                    }
                    val image = codec.getOutputImage(out)
                    if (image == null) {
                        codec.releaseOutputBuffer(out, false)
                        continue
                    }
                    val planes = image.planes
                    val y = ByteArray(planes[0].buffer.remaining()).also { planes[0].buffer.get(it) }
                    val u = ByteArray(planes[1].buffer.remaining()).also { planes[1].buffer.get(it) }
                    val v = ByteArray(planes[2].buffer.remaining()).also { planes[2].buffer.get(it) }
                    Yuv.toArgb(y, u, v, width, height, planes[0].rowStride, planes[1].rowStride,
                        planes[1].pixelStride, fullRange, argb)
                    image.close()
                    codec.releaseOutputBuffer(out, false)
                    val bmp = Bitmap.createBitmap(argb, width, height, Bitmap.Config.ARGB_8888)
                    val tDec = SystemClock.elapsedRealtimeNanos()
                    val recv = recvTimes.remove(info.presentationTimeUs) ?: longArrayOf(tDec, tDec)
                    return Frame(index++, bmp, info.presentationTimeUs, recv[0], recv[1], tDec,
                        sourceRef = "pts:${info.presentationTimeUs}")
                }
                out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    val f = codec.outputFormat
                    if (f.containsKey(MediaFormat.KEY_COLOR_RANGE)) {
                        fullRange = f.getInteger(MediaFormat.KEY_COLOR_RANGE) == MediaFormat.COLOR_RANGE_FULL
                    }
                }
                else -> {}
            }
        }
    }

    private fun feedOne() {
        val inIdx = codec.dequeueInputBuffer(10_000)
        if (inIdx < 0) return
        val buf = codec.getInputBuffer(inIdx)!!
        val t0 = SystemClock.elapsedRealtimeNanos()
        val size = extractor.readSampleData(buf, 0)
        val t1 = SystemClock.elapsedRealtimeNanos()
        if (size < 0) {
            codec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            inputDone = true
        } else {
            val pts = extractor.sampleTime
            recvTimes[pts] = longArrayOf(t0, t1)
            codec.queueInputBuffer(inIdx, 0, size, pts, 0)
            extractor.advance()
        }
    }

    private fun restart() {
        codec.flush()
        extractor.seekTo(0, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        recvTimes.clear()
        inputDone = false
    }

    override fun close() {
        runCatching { codec.stop() }
        codec.release()
        extractor.release()
    }
}

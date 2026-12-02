package org.nova508.ondevice.input

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.os.SystemClock
import android.util.Size
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import org.json.JSONObject
import java.time.Instant
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * 비행과 지상 촬영 모두 CameraX의 ImageAnalysis를 STRATEGY_KEEP_ONLY_LATEST로 연다.
 * 분석이 늦으면 카메라가 프레임을 버린다. 버린 수는 센서 timestamp 간격을 기대 간격과 비교해 센다.
 * 수신(센서 → 콜백) 은 timestamp 기준이 REALTIME 일 때만 잰다(다른 시계를 빼지 않는다).
 * decode = ImageProxy.toBitmap() + 회전. 회전은 앱이 rotationDegrees 만큼 한 번만 한다(configs/train/model_io_v01.md의 카메라 입력 규칙: "카메라 경로는
 * 회전이 끝난 bitmap"). setOutputImageRotationEnabled 는 켜지 않는다(켜면 두 번 돈다). 직각 회전이라 filter=false.
 */
class CameraSource(
    private val context: Context,
    private val owner: LifecycleOwner,
    airborne: Boolean,
    private val target: Size = Size(1920, 1080),
) : FrameSource {
    override val captureSource = if (airborne) "phone_camera_airborne" else "phone_camera_handheld"
    private val queue = ArrayBlockingQueue<Frame>(1)
    private val executor = Executors.newSingleThreadExecutor()
    private var provider: ProcessCameraProvider? = null
    private var index = 0L
    private var lastSensorTs = 0L
    private val deltas = ArrayList<Long>()
    @Volatile private var timestampSource = "unknown"
    @Volatile private var resolution = "unknown"
    @Volatile private var replacedInQueue = 0L
    @Volatile private var implausibleTimestamps = 0L
    @Volatile private var closed = false
    @Volatile var bindError: String? = null

    /** 메인 스레드에서 부른다. */
    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    fun start(onBound: () -> Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                if (closed) { onBound(); return@addListener }
                val p = future.get()
                provider = p
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                        ResolutionStrategy(target, ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build())
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                    .build()
                analysis.setAnalyzer(executor, ::analyze)
                p.unbindAll()
                val camera = p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
                val src = Camera2CameraInfo.from(camera.cameraInfo)
                    .getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
                timestampSource = when (src) {
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> "realtime"
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN -> "unknown"
                    else -> "other:$src"
                }
            } catch (e: Exception) {
                bindError = "${e.javaClass.simpleName}: ${e.message}"
            }
            onBound()
        }, ContextCompat.getMainExecutor(context))
    }

    private fun analyze(image: ImageProxy) {
        val tArrive = SystemClock.elapsedRealtimeNanos()
        val wall = Instant.now()  // camera_frame_received: analyze 도착 직후
        val sensorTs = image.imageInfo.timestamp
        resolution = "${image.width}x${image.height}"
        var dropped = 0
        if (lastSensorTs != 0L) {
            val d = sensorTs - lastSensorTs
            if (deltas.size < 30) deltas.add(d)
            val expected = deltas.sorted()[deltas.size / 2]
            if (expected > 0) dropped = ((d.toDouble() / expected).roundToInt() - 1).coerceAtLeast(0)
        }
        lastSensorTs = sensorTs
        var bmp: Bitmap = image.toBitmap()
        val rot = image.imageInfo.rotationDegrees
        if (rot != 0) {
            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(rot.toFloat()) }, false)
        }
        val tDec = SystemClock.elapsedRealtimeNanos()
        image.close()
        // REALTIME 이라고 해도 센서 시각이 도착보다 늦거나 1 s 넘게 앞서면 다른 시계로 보고 수신 구간을 버린다
        // (에뮬레이터에서 센서 시각이 도착 시각보다 늦은 사례가 있었다).
        val plausible = sensorTs in (tArrive - 1_000_000_000L)..tArrive
        if (timestampSource == "realtime" && !plausible) implausibleTimestamps++
        val realtime = timestampSource == "realtime" && plausible
        val frame = Frame(index++, bmp, sensorTs / 1000, if (realtime) sensorTs else tArrive, tArrive, tDec,
            recvValid = realtime, droppedBefore = dropped, sourceRef = "cam:${sensorTs}", wall = wall)
        if (!queue.offer(frame)) {
            queue.poll()
            replacedInQueue++
            queue.offer(frame)
        }
    }

    override fun info(): JSONObject = JSONObject().put("kind", "camera").put("source", captureSource)
        .put("target", "${target.width}x${target.height}").put("resolution", resolution)
        .put("timestamp_source", timestampSource).put("implausible_timestamps", implausibleTimestamps)
        .put("replaced_in_app_queue", replacedInQueue).put("backpressure", "keep_only_latest")
        .put("bind_error", bindError ?: JSONObject.NULL)

    /** 앱 큐에서 덮어쓴 프레임 수(카메라 쪽 드롭과 별개). */
    fun replacedInQueue(): Long = replacedInQueue

    override fun next(timeoutMs: Long): Frame? = queue.poll(timeoutMs, TimeUnit.MILLISECONDS)

    override fun close() {
        closed = true
        ContextCompat.getMainExecutor(context).execute { provider?.unbindAll() }
        executor.shutdown()
    }
}

package org.nova508.ondevice.session

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import org.nova508.ondevice.events.EventQueue
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.inference.InputFiller
import org.nova508.ondevice.inference.Letterbox
import org.nova508.ondevice.inference.LiteRtDetector
import org.nova508.ondevice.inference.NmsProfile
import org.nova508.ondevice.inference.Postprocess
import org.nova508.ondevice.inference.QualityGate
import org.nova508.ondevice.inference.QualityThresholds
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.metrics.BatterySample
import org.nova508.ondevice.metrics.BatteryUnits
import org.nova508.ondevice.metrics.DeviceReadings
import org.nova508.ondevice.metrics.ResourceSampler
import org.nova508.ondevice.model.ModelSidecar
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** 화면 쪽(측정 모드 오버레이 · 상태 줄). onDisplayed 는 다음 Choreographer 프레임 콜백 시각(ns). */
interface UiSink {
    fun show(bitmap: Bitmap, detections: List<Detection>, onDisplayed: (Long) -> Unit)
    fun status(text: String)
}

/**
 * 세션 하나: 모델 열기(sidecar sha256 확인) → 배터리 탐지(선택) → idle 기준(선택) → warm-up → 측정/운용.
 * 프레임마다 수신 · decode · 전처리 · 모델 · 후처리 · 표시를 한 기기 단조 시계로 나눠 기록하고,
 * 검출 · 보류 프레임은 사건 스키마 v0.2 본문으로 로컬 큐에 넣는다(네트워크 없음). 사건은 sidecar 판 2 + 서버 등록
 * 클래스 맵일 때만 만들고(ModelSidecar.classMapForEvents), 아니면 측정만 하고 header 에 사유를 적는다.
 */
class SessionRunner @JvmOverloads constructor(
    private val context: Context,
    private val cfg: SessionConfig,
    private val sourceFactory: () -> FrameSource,
    private val ui: UiSink?,
    private val thermalStopStatus: Int = PowerManager.THERMAL_STATUS_SEVERE,
    private val onThermal: ((sample: JSONObject, stopping: Boolean) -> Unit)? = null,
    private val nmsProfile: NmsProfile? = null,
    private val onCpuFallback: (() -> Unit)? = null,
    private val storageStop: (() -> Boolean)? = null,
) : Runnable {
    @Volatile private var stopRequested = false
    val sessionId: String = OffsetDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")) +
        "-" + UUID.randomUUID().toString().take(8)
    private val root = context.getExternalFilesDir(null)!!
    private val thresholds = QualityThresholds()

    fun stop() { stopRequested = true }

    override fun run() {
        if (cfg.detector == "replay") {
            org.nova508.ondevice.s1.android.S1ReplaySession(context, cfg, sessionId, sourceFactory, ui) { stopRequested }.run()
            return
        }
        val dir = File(root, "sessions/$sessionId")
        val log = SessionLog(dir)
        File(root, "sessions/last_session.txt").writeText(sessionId)
        val readings = DeviceReadings(context)
        val sampler = ResourceSampler(readings) {
            log.resource(it)
            onThermal?.invoke(it, false)
        }
        val footer = JSONObject().put("session_id", sessionId)
        var detector: LiteRtDetector? = null
        var source: FrameSource? = null
        var processed = 0L
        var droppedPacing = 0L
        var droppedCamera = 0L
        var eventsQueued = 0L
        val rejects = EventAssembly.RejectCounter()
        var endReason = "completed"
        try {
            // sidecar를 읽을 수 있고 모델 해시가 일치해야 LiteRT에서 연다.
            val modelFile = File(root, "models/${cfg.model}")
            val sidecar = ModelSidecar.parse(File(modelFile.parentFile, modelFile.nameWithoutExtension + ".json").readText())
            val tv0 = SystemClock.elapsedRealtimeNanos()
            sidecar.verify(modelFile)
            val verifyMs = (SystemClock.elapsedRealtimeNanos() - tv0) / 1e6
            require(sidecar.outputKind == "raw") { "output kind ${sidecar.outputKind} not supported yet (학습 모듈 계약 대기)" }
            // 사건용 등록 맵 확인은 모델을 열기 전에(sidecar v2 · 등록 행 불일치면 여기서 거부)
            val classMap = sidecar.classMapForEvents()
            val eventsDisabled: String? = sidecar.eventsDisabledReason()
            detector = LiteRtDetector(modelFile, sidecar, cfg.accel)
            if (cfg.accel != "cpu" && detector.applied == "cpu") onCpuFallback?.invoke()
            val headerModel = sidecar.headerModelBlock(modelFile.length())
            val eventScore = sidecar.threshold("score")
            val eventIou = sidecar.threshold("iou")
            val maxDet = sidecar.threshold("max_det").toInt()
            nmsProfile?.let { headerModel.put("demo_postprocess", it.describe(maxDet)) }
            val eventModel = ModelSidecar.eventModelRef(
                ModelSidecar.eventModelBlock(headerModel, "litert", delegateName(detector.applied)))
            val nc = sidecar.outputShape[1] - 4
            val anchors = sidecar.outputShape[2]
            val dstW = sidecar.inputW
            val dstH = sidecar.inputH

            val probe = if (cfg.probeS > 0) batteryProbe(readings, detector, dstW, dstH, sampler) else JSONObject.NULL
            sampler.start()
            if (cfg.idleS > 0) {
                sampler.phase = "idle"
                ui?.status("idle 기준 ${cfg.idleS}s")
                sleepUnlessStopped(cfg.idleS)
            }
            source = sourceFactory()
            val queue = EventQueue(context)
            val deviceId = deviceId()
            val sessionFacts = EventAssembly.SessionFacts(
                cfg.origin, cfg.siteId, deviceId, BuildConfig.VERSION_NAME, source.captureSource, cfg.zoneId,
                sessionId, eventModel, InspectionEvent.Postprocess(sidecar.threshold("score"), sidecar.threshold("iou"),
                    sidecar.threshold("max_det").toInt()),
            )
            log.header(header(sidecar, headerModel, detector, source, readings, probe, verifyMs)
                .put("events", JSONObject().put("schema_version", InspectionEvent.SCHEMA)
                    .put("queue_db_version", EventQueue.DB_VERSION)
                    .put("class_map_version", sidecar.classMapVersion).put("sidecar_version", sidecar.sidecarVersion)
                    .put("disabled", eventsDisabled ?: JSONObject.NULL)))

            val input = FloatArray(dstW * dstH * 3)
            val tStart = SystemClock.elapsedRealtimeNanos()
            var measureStart = -1L
            var measured = 0L
            var firstInferMs: Double? = null
            var lastNormalEventNs = 0L
            var frameBytesStored = 0L
            var playStartNs = 0L
            var firstPtsUs = -1L
            sampler.phase = "warmup"
            val framePoller = SessionFramePoller(cfg.input == "camera", source::next) {
                val sample = sampler.latest
                val reason = sessionStopReason(stopRequested, sample,
                    (SystemClock.elapsedRealtimeNanos() - tStart) / 1e9, cfg.durationS, thermalStopStatus)
                if (reason == "safety_stop") onThermal?.invoke(sample, true)
                reason ?: if (storageStop?.invoke() == true) {
                    footer.put("budget_detail", "storage_low")
                    "budget_stop"
                } else null
            }
            while (true) {
                val frame = framePoller.next() ?: break
                droppedCamera += frame.droppedBefore
                val now = SystemClock.elapsedRealtimeNanos()
                if (cfg.pacing == "realtime" && cfg.input != "camera") {
                    if (firstPtsUs < 0 || frame.ptsUs < firstPtsUs) { firstPtsUs = frame.ptsUs; playStartNs = now }
                    val due = playStartNs + (frame.ptsUs - firstPtsUs) * 1000
                    val interval = source.frameIntervalUs() * 1000
                    if (interval > 0 && now > due + interval) { droppedPacing++; continue }
                    if (now < due) Thread.sleep((due - now) / 1_000_000)
                }
                val tPre0 = SystemClock.elapsedRealtimeNanos()
                val bmp = frame.bitmap
                val lb = Letterbox.of(bmp.width, bmp.height, dstW, dstH)
                val scaled = Bitmap.createScaledBitmap(bmp, lb.newW, lb.newH, true)
                val px = IntArray(lb.newW * lb.newH)
                scaled.getPixels(px, 0, lb.newW, 0, 0, lb.newW, lb.newH)
                InputFiller.fillNhwc(px, lb, dstW, dstH, input)
                val tPre1 = SystemClock.elapsedRealtimeNanos()
                // 품질(보류 판정) — 축소 영상의 휘도, 단계 시간과 따로 잰다
                val luma = IntArray(px.size) { val p = px[it]; (299 * ((p shr 16) and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * (p and 0xFF)) / 1000 }
                val quality = QualityGate.evaluate(luma, lb.newW, lb.newH, 2, thresholds)
                val tQ = SystemClock.elapsedRealtimeNanos()
                val tM0 = SystemClock.elapsedRealtimeNanos()
                val raw = detector.run(input)
                val tM1 = SystemClock.elapsedRealtimeNanos()
                if (firstInferMs == null) firstInferMs = (tM1 - tM0) / 1e6
                // 큐 사건은 sidecar의 고정 임계값으로 만든다. 화면과 프레임 로그에는 데모 NMS 값을 적용할 수 있다.
                val eventDets = Postprocess.raw(raw, nc, anchors, eventScore, eventIou, maxDet,
                    bmp.width, bmp.height, dstW, dstH, sidecar.outputCoords)
                val profile = nmsProfile
                val dets = if (profile == null || profile.matchesPublished(eventScore, eventIou)) {
                    eventDets
                } else {
                    profile.detections(raw, nc, anchors, maxDet, bmp.width, bmp.height, dstW, dstH, sidecar.outputCoords)
                }
                val tP1 = SystemClock.elapsedRealtimeNanos()
                // 200 ms 안에 화면 콜백이 없으면 끝점은 후처리다.
                var tDisp: Long? = null
                if (cfg.overlay && ui != null) {
                    val latch = CountDownLatch(1)
                    var stamp = 0L
                    ui.show(bmp, dets) { t -> stamp = t; latch.countDown() }
                    if (latch.await(200, TimeUnit.MILLISECONDS)) tDisp = stamp
                }
                val warmup = measureStart < 0
                processed++
                if (!warmup) measured++
                log.frame(frameRecord(frame, tPre0, tPre1, tQ, tM0, tM1, tP1, tDisp, dets, warmup, quality.holdReasons, quality))
                if (warmup && processed >= cfg.warmupFrames && (tP1 - tStart) / 1e9 >= cfg.warmupMinS) {
                    measureStart = SystemClock.elapsedRealtimeNanos()
                    sampler.phase = if (cfg.mode == "flight") "flight" else "measure"
                }

                // 이벤트(로컬 큐) — 검출 · 보류 프레임마다, 검출 없는 프레임은 시간창마다 1건
                val holds = quality.holdReasons
                val normalDue = (tP1 - lastNormalEventNs) / 1e9 >= cfg.normalEventWindowS
                val decision = EventAssembly.decide(classMap, eventDets, holds, normalDue)
                if (decision is EventAssembly.Decision.Make) {
                    if (eventDets.isEmpty() && holds.isEmpty()) lastNormalEventNs = tP1
                    val jpeg = ByteArrayOutputStream().also { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }.toByteArray()
                    val sha = sha256(jpeg)
                    if (cfg.saveEventFrames && frameBytesStored + jpeg.size <= cfg.frameStoreCapMb * 1024 * 1024) {
                        File(dir, "frames").apply { mkdirs() }.resolve("$sha.jpg").writeBytes(jpeg)
                        frameBytesStored += jpeg.size
                    }
                    val eventId = UUID.randomUUID().toString()
                    val offset = ZoneId.systemDefault().rules.getOffset(frame.wall)
                    val facts = EventAssembly.FrameFacts(frame.wall, offset, frame.index, frame.sourceRef,
                        bmp.width, bmp.height, sha, jpeg.size.toLong())
                    when (val r = EventAssembly.build(eventId, sessionFacts, facts, eventDets, decision.map, holds)) {
                        is EventAssembly.Outcome.Built -> if (queue.enqueue(r.eventId, r.body, sessionId, tP1)) eventsQueued++
                        // 계약에 맞지 않는 사건은 만들지 않는다(fail-closed). 세션은 계속하고 수 · 첫 사유 · 규칙별 수를 footer 에.
                        is EventAssembly.Outcome.Rejected -> rejects.add(r)
                    }
                }

                if (framePoller.checkStopped()) break
                val s = sampler.latest
                if (processed % 10 == 0L) {
                    ui?.status("${cfg.mode} ${sampler.phase} 처리 $processed · 큐 ${queue.count()} · " +
                        "온도 ${s.opt("battery_temp_c")} · 배터리 ${s.opt("battery_pct")}%")
                }
                if (cfg.durationS <= 0 && cfg.mode == "measure" && measured >= cfg.measureFrames) break
            }
            endReason = framePoller.endReason ?: "completed"
            if (stopRequested && endReason == "completed") endReason = "user_stop"
            footer.put("cold_start", JSONObject().put("sidecar_verify_ms", verifyMs)
                .put("create_ms", detector.createMs).put("first_infer_ms", firstInferMs ?: JSONObject.NULL))
                .put("measured_frames", measured).put("events_pending_total", queue.count())
            queue.close()
        } catch (e: Exception) {
            Log.e(TAG, "session failed", e)
            endReason = "error"
            footer.put("error", "${e.javaClass.simpleName}: ${e.message}")
        } finally {
            sampler.stop()
            runCatching { source?.let { footer.put("input_final", it.info()) } }  // 카메라 해상도 등은 첫 프레임 뒤에 정해진다
            runCatching { source?.close() }
            runCatching { detector?.close() }
            footer.put("end_reason", endReason).put("frames_processed", processed)
                .put("s1", JSONObject().put("enabled", false).put("reason", "s1Analysis=false"))
                .put("frames_dropped_pacing", droppedPacing).put("frames_dropped_camera", droppedCamera)
                .put("events_queued", eventsQueued).put("events_rejected", rejects.total)
                .put("event_reject_first_reason", rejects.firstMessage ?: JSONObject.NULL)
                .put("events_rejected_by_rule", JSONObject().also { o -> rejects.byRule().forEach { (k, v) -> o.put(k, v) } })
                .put("end_wall", OffsetDateTime.now().toString())
            log.footer(footer)
            log.close()
            ui?.status("끝: $endReason · 처리 $processed · 세션 $sessionId")
        }
    }

    private fun frameRecord(
        f: org.nova508.ondevice.input.Frame, tPre0: Long, tPre1: Long, tQ: Long, tM0: Long, tM1: Long, tP1: Long,
        tDisp: Long?, dets: List<org.nova508.ondevice.inference.Detection>, warmup: Boolean, holds: List<String>,
        q: org.nova508.ondevice.inference.Quality,
    ): JSONObject {
        fun ms(a: Long, b: Long) = (b - a) / 1e6
        val o = JSONObject().put("i", f.index).put("t_ns", tPre0).put("pts_us", f.ptsUs).put("warmup", warmup)
            .put("n_det", dets.size).put("dropped_before", f.droppedBefore)
            // 회전을 적용한 입력 프레임의 크기와 그 프레임의 COCO xywh 픽셀 좌표를 기록한다.
            // 기본 로그는 DETS_LOGGED개까지만 쓰고 데모 NMS 프로필을 적용한 로그는 검출 목록 전체를 쓴다.
            .put("src", JSONObject().put("w", f.bitmap.width).put("h", f.bitmap.height)
                .put("ref", f.sourceRef ?: JSONObject.NULL))
            .put("dets", JSONArray((if (nmsProfile == null) dets.take(DETS_LOGGED) else dets).map { d ->
                JSONArray(listOf(d.x, d.y, d.w, d.h, d.score, d.classIndex))
            }))
            .put("ms", JSONObject()
                .put("recv", if (f.recvValid) ms(f.tRecv0, f.tRecv1) else JSONObject.NULL)
                .put("decode", ms(f.tRecv1, f.tDec1))
                .put("pre", ms(tPre0, tPre1))
                .put("quality", ms(tPre1, tQ))
                .put("model", ms(tM0, tM1))
                .put("post", ms(tM1, tP1))
                .put("display", if (tDisp != null) ms(tP1, tDisp) else JSONObject.NULL)
                .put("e2e", if (tDisp != null) ms(f.tRecv0, tDisp) else ms(f.tRecv0, tP1)))
            .put("e2e_to", if (tDisp != null) "display" else "post")
            .put("quality", JSONObject().put("lap_var", q.laplacianVar).put("mean", q.meanLuma)
                .put("dark", q.darkFrac).put("sat", q.saturatedFrac))
            .put("hold", JSONArray(holds))
        return o
    }

    private fun header(
        sidecar: ModelSidecar, headerModel: JSONObject, det: LiteRtDetector, src: FrameSource,
        r: DeviceReadings, probe: Any, verifyMs: Double,
    ): JSONObject {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
        val mi = android.app.ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val b = r.battery()
        val cr = context.contentResolver
        return JSONObject()
            .put("schema", "nova508.c.session_header.v0")
            .put("session_id", sessionId)
            .put("created_wall", OffsetDateTime.now().toString())
            .put("config", cfg.toJson())
            .put("s1", JSONObject().put("enabled", false).put("reason", "s1Analysis=false"))
            .put("app", JSONObject().put("version", BuildConfig.VERSION_NAME).put("git_commit", BuildConfig.GIT_COMMIT)
                .put("build_type", BuildConfig.BUILD_TYPE).put("debuggable", BuildConfig.DEBUG))
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("device", Build.DEVICE).put("sdk_int", Build.VERSION.SDK_INT)
                .put("soc_manufacturer", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MANUFACTURER else "unknown")
                .put("soc_model", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unknown")
                .put("abi", Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown").put("total_ram_bytes", mi.totalMem)
                .put("is_emulator", Build.FINGERPRINT.contains("generic") || Build.HARDWARE.contains("ranchu")))
            .put("model", headerModel.put("sidecar_verify_ms", verifyMs).put("quality_thresholds", JSONObject()
                .put("version", thresholds.version).put("min_laplacian_var", thresholds.minLaplacianVar)
                .put("min_mean_luma", thresholds.minMeanLuma).put("max_mean_luma", thresholds.maxMeanLuma)
                .put("max_dark_frac", thresholds.maxDarkFrac).put("max_saturated_frac", thresholds.maxSaturatedFrac)))
            .put("runtime", det.info())
            .put("input", src.info().put("capture_source", src.captureSource))
            .put("conditions", JSONObject()
                .put("brightness", runCatching { Settings.System.getInt(cr, Settings.System.SCREEN_BRIGHTNESS) }.getOrNull() ?: JSONObject.NULL)
                .put("auto_brightness", runCatching { Settings.System.getInt(cr, Settings.System.SCREEN_BRIGHTNESS_MODE) == 1 }.getOrNull() ?: JSONObject.NULL)
                .put("airplane_mode", Settings.Global.getInt(cr, Settings.Global.AIRPLANE_MODE_ON, 0) == 1)
                .put("plugged_start", b.optBoolean("plugged"))
                .put("battery_pct_start", b.opt("battery_pct")).put("battery_temp_c_start", b.opt("battery_temp_c"))
                .put("thermal_status_start", r.thermalStatus())
                .put("sys_thermal_readable", r.sysThermalReadable()))
            .put("battery_probe", probe)
    }

    /** 배터리 계측 가능 여부 탐지: 앞 절반 idle, 뒤 절반 부하(모델 반복 실행), 5 Hz. */
    private fun batteryProbe(r: DeviceReadings, det: LiteRtDetector, w: Int, h: Int, sampler: ResourceSampler): JSONObject {
        sampler.phase = "probe"
        ui?.status("배터리 탐지 ${cfg.probeS}s")
        val samples = ArrayList<BatterySample>()
        var volt = false
        var cc = false
        val t0 = SystemClock.elapsedRealtimeNanos()
        val dummy = FloatArray(w * h * 3) { InputFiller.PAD }
        var load = false
        var next = t0
        while (!stopRequested) {
            val now = SystemClock.elapsedRealtimeNanos()
            val el = (now - t0) / 1e9
            if (el >= cfg.probeS) break
            load = el >= cfg.probeS / 2
            if (now >= next) {
                val b = r.battery()
                samples += BatterySample(now / 1_000_000, if (b.isNull("current_raw")) null else b.getInt("current_raw"), b.optBoolean("plugged"))
                volt = volt || !b.isNull("voltage_mv")
                cc = cc || (!b.isNull("charge_counter_uah") && b.getInt("charge_counter_uah") != 0)
                next = now + 200_000_000
            }
            if (load) det.run(dummy) else Thread.sleep(20)
        }
        val v = BatteryUnits.judge(samples, volt, cc)
        return JSONObject().put("samples", samples.size).put("current_supported", v.currentSupported)
            .put("unit_guess", v.unitGuess).put("discharge_sign", v.dischargeSign)
            .put("update_interval_ms", v.updateIntervalMs ?: JSONObject.NULL)
            .put("resolution", v.resolution ?: JSONObject.NULL).put("energy_mode", v.energyMode)
            .put("voltage_supported", volt).put("charge_counter_supported", cc)
            .put("note", "unit/sign are guesses — confirm once by plug/unplug")
    }

    private fun sleepUnlessStopped(seconds: Double) {
        val end = SystemClock.elapsedRealtime() + (seconds * 1000).toLong()
        while (!stopRequested && SystemClock.elapsedRealtime() < end) Thread.sleep(100)
    }

    private fun deviceId(): String {
        val prefs = context.getSharedPreferences("nova508", Context.MODE_PRIVATE)
        return prefs.getString("device_id", null) ?: ("dev-" + UUID.randomUUID().toString().take(8)).also {
            prefs.edit().putString("device_id", it).apply()
        }
    }

    companion object {
        const val TAG = "nova508"
        const val DETS_LOGGED = 50

        fun delegateName(applied: String) = when (applied) {
            "cpu" -> "cpu"
            "gpu" -> "gpu"
            else -> "other"
        }

        fun sha256(b: ByteArray): String =
            MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    }
}

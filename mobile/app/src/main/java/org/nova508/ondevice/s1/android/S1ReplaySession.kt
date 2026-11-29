package org.nova508.ondevice.s1.android

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import org.nova508.ondevice.events.EventQueue
import org.nova508.ondevice.inference.S1ReplayDetector
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.app.*
import org.nova508.ondevice.session.*
import java.io.ByteArrayOutputStream
import java.io.File
import java.time.Instant
import java.time.ZoneId
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** 합성 파일 입력의 재생 연결. LiteRT 모델 · 네트워크를 열지 않고 기존 사건 조립 함수를 사용한다. */
class S1ReplaySession(
    private val context: Context, private val cfg: SessionConfig, private val sessionId: String,
    private val sourceFactory: () -> FrameSource, private val ui: UiSink?, private val stopped: () -> Boolean,
) {
    fun run() {
        val root = requireNotNull(context.getExternalFilesDir(null))
        val log = SessionLog(File(root, "sessions/$sessionId"))
        File(root, "sessions/last_session.txt").writeText(sessionId)
        val queue = EventQueue(context)
        var db: AnalysisDb? = null
        var source: FrameSource? = null
        var work: S1SessionWork? = null
        val notes = Executors.newSingleThreadExecutor()
        val rejects = EventAssembly.RejectCounter()
        var processed = 0
        var queued = 0
        var end = "completed"
        val foot = JSONObject().put("session_id", sessionId)
        try {
            val assets = AndroidAssets(context.assets)
            val replay = S1ReplayDetector.load(assets)
            var session: S1Session = if (cfg.s1Analysis) S1SessionCheck.run(assets)
                else S1Session.Disabled("S1C_ANALYSIS_OFF", "session", "s1Analysis=false", emptyList())
            try {
                db = AnalysisDb(context, BlobFiles(File(context.filesDir, "s1/blobs")))
                AnalysisStartup.recover(db)
            } catch (e: Exception) {
                session = S1Session.Disabled("S1C_STORE_OPEN", "store", e.javaClass.simpleName, session.rows)
            }
            val store = db
            val analysis = S1SessionWork(session, store, queue::storedBody, { S1Clock.format(Instant.now()) },
                AnalysisActivity.platform(), { context.filesDir.usableSpace },
                note = { id, kind, code, stage, detail -> notes.execute {
                    runCatching { store?.sessionEvent(sessionId, id, kind, code, stage, detail, S1Clock.format(Instant.now())) }
                } }, onOutcome = { o ->
                    val receipts = runCatching { store?.receipts(o.requestId).orEmpty() }.getOrDefault(emptyList())
                    val state = Screen.of(o, receipts, true)
                    ui?.status("${Screen.BADGE} ${state.explanation} · ${state.storage}")
                })
            work = analysis
            source = sourceFactory()
            require(source.captureSource == "file_replay") { "replay requires actual file input" }
            val model = replay.modelRef()
            val s = EventAssembly.SessionFacts(cfg.origin, cfg.siteId, "SYN-replay-device", BuildConfig.VERSION_NAME,
                source.captureSource, cfg.zoneId, sessionId, model, replay.postprocess)
            val header = JSONObject().put("schema", "nova508.c.s1-replay-header.v1").put("session_id", sessionId)
                .put("created_wall", Instant.now().toString()).put("config", cfg.toJson()).put("measurement_eligible", false)
                .put("device", JSONObject().put("hardware", Build.HARDWARE).put("fingerprint", Build.FINGERPRINT)
                    .put("sdk_int", Build.VERSION.SDK_INT).put("platform", AnalysisActivity.platform()))
                .put("input", source.info().put("capture_source", source.captureSource))
                .put("model", JSONObject().put("model_id", model.modelId).put("model_version", model.modelVersion)
                    .put("artifact_sha256", model.artifactSha256).put("precision", model.precision)
                    .put("input_size", JSONArray(listOf(model.inputW, model.inputH))).put("runtime", model.runtime)
                    .put("delegate", model.delegate).put("class_map_version", model.classMapVersion))
                .put("s1", analysis.header(replay.sizeBytes)).put("server_send", false)
            log.header(header)
            ui?.status("${Screen.BADGE} ${Screen.REPLAY_NOTE}")
            val start = SystemClock.elapsedRealtimeNanos()
            var firstPts = -1L
            while (!replay.exhausted && !stopped()) {
                val frame = source.next(1000) ?: run { end = "input_ended_before_playlist"; break }
                val f = replay.next()!!
                val bmp = frame.bitmap
                require(bmp.width == f.width && bmp.height == f.height) { "replay image size ${f.id}: ${bmp.width}x${bmp.height}" }
                if (cfg.pacing == "realtime") {
                    if (firstPts < 0) firstPts = frame.ptsUs
                    val due = start + (frame.ptsUs - firstPts) * 1000
                    while (!stopped() && SystemClock.elapsedRealtimeNanos() < due) Thread.sleep(10)
                    if (stopped()) break
                }
                val decision = EventAssembly.decide(ClassMaps.E01_SCRATCH_NC1_V1, f.detections, f.holds, true)
                if (decision is EventAssembly.Decision.Make) {
                    val jpeg = ByteArrayOutputStream().also { check(bmp.compress(Bitmap.CompressFormat.JPEG, 90, it)) }.toByteArray()
                    val facts = EventAssembly.FrameFacts(frame.wall, ZoneId.systemDefault().rules.getOffset(frame.wall), frame.index,
                        frame.sourceRef, bmp.width, bmp.height, Hex.sha256(jpeg), jpeg.size.toLong())
                    when (val r = EventAssembly.build(UUID.randomUUID().toString(), s, facts, f.detections, decision.map, f.holds)) {
                        is EventAssembly.Outcome.Rejected -> rejects.add(r)
                        is EventAssembly.Outcome.Built -> {
                            val stored = queue.enqueue(r.eventId, r.body, sessionId, SystemClock.elapsedRealtimeNanos())
                            if (stored) queued++
                            analysis.afterEnqueue(stored, r.eventId)
                        }
                    }
                }
                processed++
                log.frame(JSONObject().put("i", frame.index).put("replay_id", f.id).put("n_det", f.detections.size)
                    .put("hold", JSONArray(f.holds)).put("event_source", S1Pipeline.REPLAY_SOURCE).put("measurement_eligible", false))
                if (cfg.overlay) ui?.show(bmp, f.detections) {}
            }
            if (stopped()) end = "user_stop"
            foot.put("playlist_frames", replay.frames.size).put("playlist_exhausted", replay.exhausted)
        } catch (e: Exception) {
            end = "error"
            foot.put("error", "${e.javaClass.simpleName}: ${e.message}")
        } finally {
            work?.stop()
            runCatching { source?.close() }
            foot.put("end_reason", end).put("frames_processed", processed).put("events_queued", queued)
                .put("events_rejected", rejects.total).put("events_rejected_by_rule", JSONObject(rejects.byRule()))
                .put("s1", work?.footer() ?: JSONObject().put("enabled", false).put("code", "S1C_REPLAY_START"))
                .put("measurement_eligible", false).put("server_send", false)
            log.footer(foot)
            log.close()
            val close = {
                notes.shutdown()
                while (!notes.awaitTermination(1, TimeUnit.DAYS)) Unit
                queue.close()
                db?.close()
                Unit
            }
            if (work == null) close() else work.closeWhenFinished(close)
            ui?.status("${Screen.BADGE} 재생 끝: $end · 사건 $queued · 분석 기록에서 확인")
        }
    }
}

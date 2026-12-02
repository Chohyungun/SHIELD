package org.nova508.ondevice.s1.android

import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteConstraintException
import android.graphics.Bitmap
import android.graphics.Color
import android.os.Bundle
import android.widget.TextView
import android.widget.LinearLayout
import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.events.EventQueue
import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.S1ReplayDetector
import org.nova508.ondevice.input.ImageFolderSource
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.app.*
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.pipeline.Receipt
import org.nova508.ondevice.session.EventAssembly
import org.nova508.ondevice.session.SessionConfig
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.time.Instant
import java.time.ZoneId
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** 호스트 확인용 debug 진입점. 경로와 동작은 고정 목록만 받으며 main/release에는 등록하지 않는다. */
class EmulatorCheckActivity : ProbeAnalysisScreen() {
    override val startsAnalysis = false
    private val paths by lazy { ProbeStorage(filesDir, getDatabasePath("event_queue.db").parentFile!!) }
    private val storageContext by lazy { ProbeContext(this, paths) }
    private val lifecycle = ProbeLifecycle(ProbeLease.owners)
    override fun closeStorage(close: () -> Unit) = lifecycle.closeStorage(close)
    override fun onDestroy() { lifecycle.destroy(); super.onDestroy() }
    private lateinit var output: File
    private val checks = JSONObject()
    private val observations = JSONObject()
    private fun check(name: String, ok: Boolean) { checks.put(name, ok) }
    private fun save(name: String, raw: ByteArray) { File(output, name).writeBytes(raw) }
    private fun saveJson(name: String, value: JSONObject) = save(name, value.toString(1).toByteArray())
    private fun source() = AndroidAssets(assets)
    private fun store() = AnalysisDb(storageContext, BlobFiles(paths.blobs))
    private fun clock() = S1Clock.format(Instant.now())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val label = TextView(this).apply { text = "[합성] 호스트 확인 중"; textSize = 18f }
        WindowContent.install(this, LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(context).apply { text = Screen.BADGE; textSize = 20f })
            addView(label)
        })
        val token = intent.getStringExtra("token") ?: ""
        val action = intent.getStringExtra("check") ?: ""
        if (!Regex("[a-f0-9]{32}").matches(token) || action !in ACTIONS) { finish(); return }
        output = File(filesDir, "s1/host/$token").apply { mkdirs() }
        Thread({
            val report = JSONObject().put("schema", "nova508.c.s1-emulator-probe.v1")
                .put("token", token).put("check", action)
            val acquired = lifecycle.start()
            try {
                if (!acquired) {
                    report.put("status", "refused").put("error", "another inspection is active")
                } else when (action) {
                    "bootstrap" -> {
                        paths.filesRoot.mkdirs()
                        paths.database("event_queue.db").parentFile!!.mkdirs()
                        val root = requireNotNull(getExternalFilesDir(null))
                        listOf("inputs/s1-check/png", "inputs/s1-check/exif", "sessions").forEach { File(root, it).mkdirs() }
                        check("ready", true)
                    }
                    "E1" -> migration()
                    "E2" -> queueRoundTrip()
                    "E3" -> orientation()
                    "E4" -> jpeg()
                    "config" -> config()
                    "E7" -> time()
                    "records" -> records()
                    "constraints" -> constraints()
                    "asset-failure" -> assetFailure()
                    "prepare" -> prepareRecovery()
                    "recover" -> recover()
                    "view" -> {
                        val ready = CountDownLatch(1)
                        var shown = false
                        var failure: Throwable? = null
                        runOnUiThread {
                            try { shown = lifecycle.handoff { showAnalysis(storageContext) } }
                            catch (t: Throwable) { failure = t }
                            finally { ready.countDown() }
                        }
                        check(ready.await(30, TimeUnit.SECONDS)) { "view handoff timed out" }
                        failure?.let { throw it }
                        check("launched", shown)
                        observations.put("storage", "isolated inspection records; not default replay records")
                    }
                }
                if (acquired) report.put("status", if ((0 until checks.length()).all { checks.getBoolean(checks.names()!!.getString(it)) }) "pass" else "fail")
            } catch (e: Exception) {
                report.put("status", "error").put("error", e.stackTraceToString())
            } finally { lifecycle.workerFinished() }
            report.put("checks", checks).put("observations", observations)
            // 결과가 반쯤 쓰인 상태를 호스트가 읽지 않게 같은 디렉터리에서 바꾼다.
            try {
                val tmp = File(output, "result.tmp")
                tmp.writeText(report.toString(1))
                check(tmp.renameTo(File(output, "result.json")))
            } finally { if (!lifecycle.keepsView()) runOnUiThread { finish() } }
        }, "s1-host-check").start()
    }

    private fun migration() {
        val file = storageContext.getDatabasePath("event_queue.db")
        require(!file.exists()) { "E1 requires cleared app data" }
        val body = "{\"legacy\":true,\"lexeme\":0.87500}"
        SQLiteDatabase.openOrCreateDatabase(file, null).use { db ->
            db.execSQL("CREATE TABLE events(event_id TEXT PRIMARY KEY, body TEXT NOT NULL, session_id TEXT, created_ns INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0, last_status INTEGER, dead_letter_reason TEXT)")
            db.execSQL("INSERT INTO events VALUES(?, ?, ?, ?, ?, ?, ?, ?)", arrayOf<Any>("SYN-legacy", body, "SYN-old", 7, "pending", 3, 503, "SYN-keep"))
            db.version = 1
        }
        save("before.db", file.readBytes())
        EventQueue(storageContext).use { queue ->
            val db = queue.readableDatabase
            check("version_2", db.version == 2)
            db.rawQuery("SELECT body, schema_version, state, attempts, last_status, dead_letter_reason, session_id, created_ns FROM events WHERE event_id='SYN-legacy'", null).use { c ->
                check("legacy_row", c.moveToFirst())
                check("body_unchanged", c.getString(0) == body)
                check("schema_null", c.isNull(1))
                check("metadata_unchanged", c.getString(2) == "pending" && c.getInt(3) == 3 && c.getInt(4) == 503 && c.getString(5) == "SYN-keep" && c.getString(6) == "SYN-old" && c.getLong(7) == 7L)
                check("legacy_not_selected", queue.storedBody("SYN-legacy") == null)
            }
        }
        save("after.db", file.readBytes())
    }

    private fun body(frameIndex: Int = 0, jpeg: ByteArray = byteArrayOf(1)): Pair<String, ByteArray> {
        val replay = S1ReplayDetector.load(source())
        val f = replay.frames[frameIndex]
        val id = UUID.randomUUID().toString()
        val now = Instant.now()
        val s = EventAssembly.SessionFacts("synthetic", "SYN-host", "SYN-host", "SYN-debug", "file_replay", "SYN-zone", "SYN-host", replay.modelRef(), replay.postprocess)
        val facts = EventAssembly.FrameFacts(now, ZoneId.systemDefault().rules.getOffset(now), frameIndex.toLong(), "SYN-input.png", 640, 480, Hex.sha256(jpeg), jpeg.size.toLong())
        val result = EventAssembly.build(id, s, facts, f.detections, ClassMaps.E01_SCRATCH_NC1_V1, f.holds) as EventAssembly.Outcome.Built
        return id to result.body.toByteArray(Charsets.UTF_8)
    }

    private fun queueRoundTrip() {
        val (id, raw) = body()
        EventQueue(storageContext).use { q ->
            check("inserted", q.enqueue(id, raw.toString(Charsets.UTF_8), "SYN-host", 1))
            val stored = requireNotNull(q.storedBody(id))
            check("same_bytes", stored.contentEquals(raw))
            check("no_delivery", !JSONObject(stored.toString(Charsets.UTF_8)).has("delivery"))
            val sent = InspectionEvent.withDelivery(stored.toString(Charsets.UTF_8), 1, null, "post_landing_sync")
            check("delivery_once", JSONObject(sent).getJSONObject("delivery").getInt("attempt") == 1)
            val duplicate = runCatching { InspectionEvent.withDelivery(sent, 2, null, "post_landing_sync") }.exceptionOrNull()
            check("duplicate_rejected", duplicate is InspectionEvent.EventRejected && duplicate.rule == "delivery.body")
            check("queue_unchanged", q.storedBody(id)!!.contentEquals(raw))
            save("body.json", raw); save("stored.json", stored); save("delivery.json", sent.toByteArray())
        }
    }

    private fun orientation() {
        // 기대값은 Orientation.matrixValues에서 계산하지 않고 네 모서리 위치를 독립 표로 둔다.
        val expected = listOf(listOf(32, 96, 160, 224), listOf(96, 32, 224, 160), listOf(224, 160, 96, 32),
            listOf(160, 224, 32, 96), listOf(32, 160, 96, 224), listOf(160, 32, 224, 96),
            listOf(224, 96, 160, 32), listOf(96, 224, 32, 160))
        val rows = JSONArray()
        ImageFolderSource(File(getExternalFilesDir(null), "inputs/s1-check/exif"), false).use { input ->
            observations.put("source", input.info())
            for (i in 0..7) {
                val f = requireNotNull(input.next(1000)); val b = f.bitmap
                val values = listOf(b.getPixel(16, 16), b.getPixel(b.width - 17, 16), b.getPixel(16, b.height - 17), b.getPixel(b.width - 17, b.height - 17)).map { Color.red(it) }
                val sizeOk = b.width == (if (i < 4) 640 else 480) && b.height == (if (i < 4) 480 else 640)
                check("orientation_${i + 1}", sizeOk && values.zip(expected[i]).all { (a, e) -> kotlin.math.abs(a - e) <= 3 })
                rows.put(JSONObject().put("orientation", i + 1).put("width", b.width).put("height", b.height).put("corners", JSONArray(values)))
                File(output, "orientation-${i + 1}.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) }
                b.recycle()
            }
            check("exhausted", input.next(1000) == null)
        }
        observations.put("frames", rows)
    }

    private fun jpeg() {
        ImageFolderSource(File(getExternalFilesDir(null), "inputs/s1-check/png"), false).use { input ->
            val f = requireNotNull(input.next(1000))
            val bytes = ByteArrayOutputStream().also { check(f.bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it)) }.toByteArray()
            val (_, raw) = body(jpeg = bytes)
            save("frame.jpg", bytes); save("event.json", raw)
            val image = JSONObject(raw.toString(Charsets.UTF_8)).getJSONObject("image")
            check("jpeg_sha", image.getString("sha256") == Hex.sha256(bytes))
            check("jpeg_size", image.getLong("bytes") == bytes.size.toLong())
            check("dimensions", image.getInt("width") == f.bitmap.width && image.getInt("height") == f.bitmap.height)
            observations.put("scope", "ImageFolderSource → JPEG → EventAssembly; replay session does not retain JPEG files")
            f.bitmap.recycle()
        }
    }

    private fun config() {
        try { observations.put("config", SessionConfig.fromIntent(intent).toJson()).put("accepted", true) }
        catch (e: IllegalArgumentException) { observations.put("accepted", false).put("rejection", e.message) }
        check("parsed", true)
    }

    private fun time() {
        val now = Instant.now(); val zone = ZoneId.systemDefault(); val offset = zone.rules.getOffset(now)
        val value = InspectionEvent.timestamp(now, offset)
        observations.put("zone", zone.id).put("instant", now.toString()).put("offset_seconds", offset.totalSeconds).put("captured_at", value)
        check("current_offset", java.time.OffsetDateTime.parse(value).offset == offset)
        check("same_instant_micros", java.time.OffsetDateTime.parse(value).toInstant() == now.truncatedTo(java.time.temporal.ChronoUnit.MICROS))
    }

    private fun records() {
        val session = S1SessionCheck.run(source()) as S1Session.Enabled
        val (id, raw) = body(2)
        val rows = JSONArray()
        EventQueue(storageContext).use { queue ->
            queue.enqueue(id, raw.toString(Charsets.UTF_8), "SYN-host", 1)
            store().use { db ->
                for (preset in session.stubs.presets) {
                    val name = (preset["preset_id"] as JStr).value
                    val first = AnalysisRequests.fresh(id, ContextChoice.Preset(name), null, queue::storedBody)
                    val env = PipelineEnv(session, db, ::clock, AnalysisActivity.platform(), "app_process", S1Pipeline.REPLAY_SOURCE, { filesDir.usableSpace }, CancelToken { false })
                    val a = S1Pipeline.run(first, env)
                    val saved = requireNotNull(db.readRecord(a.requestId))
                    val retry = AnalysisRequests.fresh(id, ContextChoice.Preset(name), a.requestId, queue::storedBody)
                    val b = S1Pipeline.run(retry, env)
                    val child = JSONObject(requireNotNull(db.readRecord(b.requestId)).toString(Charsets.UTF_8))
                    val ok = b.requestId != a.requestId && child.getString("parent_request_id") == a.requestId && db.readRecord(a.requestId)!!.contentEquals(saved)
                    check("retry_$name", ok)
                    rows.put(JSONObject().put("preset", name).put("parent", a.requestId).put("child", b.requestId).put("unchanged_sha256", Hex.sha256(saved)))
                }
                check("separate_db", storageContext.getDatabasePath("event_queue.db").canonicalPath != storageContext.getDatabasePath(AnalysisDb.NAME).canonicalPath)
            }
        }
        observations.put("rows", rows).put("scope", "same request/pipeline APIs as UI; no UI button or fault timing proof")
    }

    private fun prepareRecovery() {
        val session = S1SessionCheck.run(source()) as S1Session.Enabled
        val replay = S1ReplayDetector.load(source())
        val index = replay.frames.indexOfFirst { it.detections.size == 4 }
        val (id, raw) = body(index)
        val reserved = UUID.randomUUID().toString()
        store().use { db ->
            val outcome = S1Pipeline.run(AnalysisInput(id, raw, ContextChoice.Preset("E01-full"), UUID.randomUUID().toString()),
                PipelineEnv(session, db, ::clock, AnalysisActivity.platform(), "app_process", S1Pipeline.REPLAY_SOURCE, { filesDir.usableSpace }, CancelToken { false }))
            val record = requireNotNull(db.readRecord(outcome.requestId))
            val state = Screen.stored(record, db.receipts(outcome.requestId), db::readBlob, true, session.recordSchemas).state
            require(state.code != null && state.stage != null)
            check("reserved", db.reserve(reserved, id, null, clock()))
            val orphan = db.putBlob("SYN-orphan-restart".toByteArray())
            val temporary = File(paths.blobs, ".tmp-SYN-restart").apply { writeText("SYN-interrupted-write") }
            val expected = JSONObject().put("reserved", reserved).put("orphan", orphan).put("record_id", outcome.requestId)
                .put("temp", temporary.name).put("temp_sha256", Hex.sha256(temporary.readBytes()))
                .put("record_sha256", Hex.sha256(record)).put("code", state.code).put("stage", state.stage)
            paths.restart.writeText(expected.toString())
            observations.put("expected", expected)
        }
    }

    private fun constraints() {
        EventQueue(storageContext).use { queue ->
            queue.readableDatabase
            store().use { db ->
                db.writableDatabase
                check("separate_db", storageContext.getDatabasePath("event_queue.db").isFile && storageContext.getDatabasePath(AnalysisDb.NAME).isFile &&
                    storageContext.getDatabasePath("event_queue.db").canonicalPath != storageContext.getDatabasePath(AnalysisDb.NAME).canonicalPath)
                val id = UUID.randomUUID().toString(); val event = UUID.randomUUID().toString()
                val start = CountDownLatch(1); val pool = Executors.newFixedThreadPool(8)
                val wins = try {
                    val futures = (1..8).map { pool.submit<Boolean> { start.await(); db.reserve(id, event, null, clock()) } }
                    start.countDown()
                    futures.count { it.get(30, TimeUnit.SECONDS) }
                } finally { pool.shutdownNow(); pool.awaitTermination(30, TimeUnit.SECONDS) }
                check("one_reservation", wins == 1)
                check("duplicate_reservation", !db.reserve(id, event, null, clock()))
                // DB 트랜잭션 층만 시험하는 합성 바이트다. 레코드 계약 검증은 별도 시험에서 다룬다.
                val raw = "{\"synthetic_db_probe\":true}".toByteArray()
                fun receipt(request: String) = Receipt(request, 1, "persist", "pass", request, Hex.sha256(raw), raw.size.toLong(), null, null, clock())
                fun state(request: String) = db.readableDatabase.rawQuery("SELECT state FROM reservations WHERE request_id=?", arrayOf(request)).use { if (it.moveToFirst()) it.getString(0) else null }
                val persist = receipt(id)
                db.seal(id, event, clock(), raw, persist)
                check("atomic_seal", db.readRecord(id)!!.contentEquals(raw) && state(id) == "sealed" && db.receipts(id) == listOf(persist))
                check("receipt_unique", runCatching { db.appendReceipt(persist) }.exceptionOrNull() is SQLiteConstraintException)
                check("record_pk", runCatching { db.seal(id, event, clock(), raw, persist) }.exceptionOrNull() is SQLiteConstraintException)
                val rollback = UUID.randomUUID().toString()
                check(db.reserve(rollback, event, null, clock()))
                val duplicate = receipt(rollback)
                db.appendReceipt(duplicate)
                check("rollback_raised", runCatching { db.seal(rollback, event, clock(), raw, duplicate) }.exceptionOrNull() is SQLiteConstraintException)
                check("rollback_record", db.readRecord(rollback) == null)
                check("rollback_state", state(rollback) == "reserved")
                check("rollback_receipts", db.receipts(rollback) == listOf(duplicate))
                observations.put("concurrent_reservers", 8).put("successful_reservations", wins)
                    .put("scope", "actual SQLite PK/UNIQUE and rollback on receipt conflict; not power-loss durability")
            }
        }
    }

    private fun assetFailure() {
        val clean = source()
        val unreadable = mapOf("knowledge" to S1Assets.KNOWLEDGE.dir + "/", "map" to S1Assets.CLASS_MAP.dir + "/",
            "stub" to S1Assets.LLM.dir + "/" + S1Assets.STUB_SET, "profile" to S1Assets.PROFILES.dir + "/")
        // 로더 profile pin 이 읽히기는 하지만 한 바이트 다른 경우(누락과 따로 본다).
        val changed = mapOf("profile_changed" to S1Assets.PROFILES.dir + "/" + S1Assets.LOADER_PROFILE_PIN)
        EventQueue(storageContext).use { queue -> store().use { db ->
            for (name in unreadable.keys + changed.keys) {
                val broken = object : AssetSource by clean {
                    override fun open(path: String): InputStream {
                        unreadable[name]?.let { if (path.startsWith(it)) throw IOException("SYN-unreadable-$name") }
                        if (path == changed[name]) return ByteArrayInputStream(clean.open(path).use { it.readBytes() } + ' '.code.toByte())
                        return clean.open(path)
                    }
                }
                val session = S1SessionCheck.run(broken)
                check("disabled_$name", session is S1Session.Disabled)
                val work = S1SessionWork(session, db, queue::storedBody, ::clock, AnalysisActivity.platform(), { filesDir.usableSpace },
                    note = { id, kind, code, stage, detail -> db.sessionEvent("SYN-fault-$name", id, kind, code, stage, detail, clock()) })
                val before = queue.count()
                var queued = 0; var offered = 0
                ImageFolderSource(File(getExternalFilesDir(null), "inputs/s1-check/png"), false).use { input ->
                    for (i in 0..13) {
                        val f = requireNotNull(input.next(1000))
                        val jpeg = ByteArrayOutputStream().also { check(f.bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it)) }.toByteArray()
                        val (id, bytes) = body(i, jpeg)
                        val inserted = queue.enqueue(id, bytes.toString(Charsets.UTF_8), "SYN-fault-$name", i.toLong())
                        if (inserted) queued++
                        if (work.afterEnqueue(inserted, id)) offered++
                        f.bitmap.recycle()
                    }
                }
                work.stop()
                val header = work.header(S1ReplayDetector.load(clean).sizeBytes)
                val footer = work.footer()
                saveJson("$name-header.json", header); saveJson("$name-footer.json", footer)
                check("queue_continues_$name", queued == 14 && queue.count() - before == 14L)
                check("analysis_off_$name", !header.getBoolean("enabled") && offered == 0 && footer.getJSONObject("counts").getLong("skipped_disabled") == 14L)
            }
            check("no_records", db.readableDatabase.rawQuery("SELECT COUNT(*) FROM records", null).use { it.moveToFirst(); it.getInt(0) == 0 })
        } }
        observations.put("scope", "debug AssetSource read faults with production session check/work/queue and 14 actual image frames each")
    }

    private fun recover() {
        val before = JSONObject(paths.restart.readText())
        store().use { db ->
            AnalysisStartup.recover(db)
            db.readableDatabase.rawQuery("SELECT state FROM reservations WHERE request_id=?", arrayOf(before.getString("reserved"))).use {
                check("abandoned", it.moveToFirst() && it.getString(0) == "abandoned")
            }
            val orphan = before.getString("orphan")
            check("orphan_preserved", db.readBlob(orphan)?.let(Hex::sha256) == orphan && orphan in db.orphanBlobs())
            val notes = db.readableDatabase.rawQuery("SELECT detail FROM session_events WHERE kind='orphan_blobs'", null).use { c -> buildList { while (c.moveToNext()) add(c.getString(0)) } }
            check("orphan_logged", notes.any { orphan in it })
            val temporary = before.getString("temp")
            check("temp_preserved", temporary in db.leftoverTemps() && Hex.sha256(File(paths.blobs, temporary).readBytes()) == before.getString("temp_sha256"))
            val tempNotes = db.readableDatabase.rawQuery("SELECT detail FROM session_events WHERE kind='leftover_temps'", null).use { c -> buildList { while (c.moveToNext()) add(c.getString(0)) } }
            check("temp_logged", tempNotes.any { temporary in it })
            val id = before.getString("record_id"); val raw = requireNotNull(db.readRecord(id))
            val state = Screen.stored(raw, db.receipts(id), db::readBlob, true).state
            check("record_unchanged", Hex.sha256(raw) == before.getString("record_sha256"))
            check("same_code_stage", state.code == before.getString("code") && state.stage == before.getString("stage"))
            observations.put("code", state.code).put("stage", state.stage)
        }
    }

    companion object {
        private val ACTIONS = setOf("bootstrap", "E1", "E2", "E3", "E4", "config", "E7", "records", "constraints", "asset-failure", "prepare", "recover", "view")
    }
}

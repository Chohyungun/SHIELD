package org.nova508.ondevice.s1.android

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteConstraintException
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.app.BlobFiles
import org.nova508.ondevice.s1.app.ReceiptCodec
import org.nova508.ondevice.s1.pipeline.Receipt
import org.nova508.ondevice.s1.pipeline.RecordStore

/**
 * 분석 저장소 `s1_analysis.db` 판 1(검증 규칙 (B), 미니스펙 §9-3). 사건 큐(`event_queue.db`)와 다른 파일이다 — 분석 쪽
 * 결함이 큐 DB 를 잠그지 않는다. 큰 바이트는 [BlobFiles](앱 전용 폴더 `files/s1/blobs/`)에 내용 주소로 두고 표에는 sha 만 적는다.
 * - `records` 는 삽입만, `receipts` 는 추가만(UNIQUE(request_id, sequence)). 갱신은 `reservations.state` 뿐이다.
 * - 봉인은 한 트랜잭션: records 삽입 + reservations sealed + persist 영수증.
 * - 자동 삭제 없음. 판 올림 경로 없음(판 1).
 * 이 클래스는 SQLite(Android 런타임)라 JVM 시험이 닿지 않는다 — 순서 규칙은 [org.nova508.ondevice.s1.pipeline.RecordSealer] 와
 * 메모리 가짜 저장소로 시험하고, 실제 트랜잭션 · UNIQUE · 색인 동작은 에뮬레이터 확인 항목이다.
 */
class AnalysisDb(context: Context, private val blobs: BlobFiles, name: String = NAME) :
    SQLiteOpenHelper(context, name, null, VERSION), RecordStore {

    val storageKey: String = context.getDatabasePath(name).canonicalPath

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE reservations(
                 request_id TEXT PRIMARY KEY,
                 event_id TEXT NOT NULL,
                 parent_request_id TEXT,
                 state TEXT NOT NULL CHECK(state IN ('reserved','sealed','abandoned')),
                 reserved_at TEXT NOT NULL)""",
        )
        db.execSQL(
            """CREATE TABLE records(
                 request_id TEXT PRIMARY KEY,
                 event_id TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 record_sha256 TEXT NOT NULL,
                 record BLOB NOT NULL)""",
        )
        db.execSQL("CREATE INDEX records_event ON records(event_id)")
        db.execSQL(
            """CREATE TABLE receipts(
                 receipt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 request_id TEXT NOT NULL,
                 sequence INTEGER NOT NULL,
                 operation TEXT NOT NULL CHECK(operation IN ('persist','readback','fallback')),
                 result TEXT NOT NULL CHECK(result IN ('pass','fail')),
                 artifact_id TEXT,
                 artifact_sha256 TEXT,
                 artifact_size INTEGER,
                 missing_reason TEXT,
                 error_code TEXT,
                 recorded_at TEXT NOT NULL,
                 event_source TEXT,
                 receipt BLOB NOT NULL,
                 UNIQUE(request_id, sequence))""",
        )
        db.execSQL(
            """CREATE TABLE session_events(
                 row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id TEXT NOT NULL,
                 event_id TEXT,
                 kind TEXT NOT NULL,
                 code TEXT,
                 stage TEXT,
                 detail TEXT,
                 recorded_at TEXT NOT NULL)""",
        )
        db.execSQL("CREATE INDEX session_events_event ON session_events(event_id)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        throw IllegalStateException("s1_analysis.db has no upgrade path (version $VERSION)")
    }

    override fun requestIdKnown(requestId: String): Boolean =
        readableDatabase.rawQuery(
            "SELECT 1 FROM reservations WHERE request_id = ? UNION SELECT 1 FROM records WHERE request_id = ?",
            arrayOf(requestId, requestId),
        ).use { it.moveToFirst() }

    override fun reserve(requestId: String, eventId: String, parentRequestId: String?, reservedAt: String): Boolean = try {
        writableDatabase.insertOrThrow(
            "reservations", null,
            ContentValues().apply {
                put("request_id", requestId); put("event_id", eventId); put("parent_request_id", parentRequestId)
                put("state", "reserved"); put("reserved_at", reservedAt)
            },
        )
        true
    } catch (e: SQLiteConstraintException) {
        false
    }

    override fun putBlob(raw: ByteArray): String = blobs.put(raw)

    override fun readBlob(sha256: String): ByteArray? = blobs.read(sha256)

    override fun seal(requestId: String, eventId: String, createdAt: String, record: ByteArray, persist: Receipt) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            db.insertOrThrow(
                "records", null,
                ContentValues().apply {
                    put("request_id", requestId); put("event_id", eventId); put("created_at", createdAt)
                    put("record_sha256", Hex.sha256(record)); put("record", record)
                },
            )
            val n = db.update("reservations", ContentValues().apply { put("state", "sealed") }, "request_id = ? AND state = 'reserved'", arrayOf(requestId))
            check(n == 1) { "reservation not in reserved state" }
            insertReceipt(db, persist)
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    override fun readRecord(requestId: String): ByteArray? =
        readableDatabase.rawQuery("SELECT record FROM records WHERE request_id = ?", arrayOf(requestId)).use {
            if (it.moveToFirst()) it.getBlob(0) else null
        }

    override fun appendReceipt(receipt: Receipt) = insertReceipt(writableDatabase, receipt)

    private fun insertReceipt(db: SQLiteDatabase, r: Receipt) {
        db.insertOrThrow(
            "receipts", null,
            ContentValues().apply {
                put("request_id", r.requestId); put("sequence", r.sequence); put("operation", r.operation); put("result", r.result)
                put("artifact_id", r.artifactId); put("artifact_sha256", r.artifactSha256); put("artifact_size", r.artifactSize)
                put("missing_reason", r.missingReason); put("error_code", r.errorCode); put("recorded_at", r.recordedAt)
                put("event_source", r.eventSource); put("receipt", ReceiptCodec.bytes(r))
            },
        )
    }

    override fun receipts(requestId: String): List<Receipt> =
        readableDatabase.rawQuery(
            "SELECT request_id, sequence, operation, result, artifact_id, artifact_sha256, artifact_size, missing_reason, error_code, " +
                "recorded_at, event_source, receipt FROM receipts WHERE request_id = ? ORDER BY sequence",
            arrayOf(requestId),
        ).use { c ->
            val out = ArrayList<Receipt>()
            while (c.moveToNext()) {
                out += Receipt(
                    c.getString(0), c.getInt(1), c.getString(2), c.getString(3), c.getStringOrNull(4), c.getStringOrNull(5),
                    if (c.isNull(6)) null else c.getLong(6), c.getStringOrNull(7), c.getStringOrNull(8), c.getString(9), c.getStringOrNull(10),
                    ReceiptCodec.linkedSizes(c.getBlob(11)),
                )
            }
            out
        }

    private fun android.database.Cursor.getStringOrNull(i: Int): String? = if (isNull(i)) null else getString(i)

    // ---- 세션 기록 · 재조회 ----

    fun sessionEvent(sessionId: String, eventId: String?, kind: String, code: String?, stage: String?, detail: String?, at: String) {
        writableDatabase.insertOrThrow(
            "session_events", null,
            ContentValues().apply {
                put("session_id", sessionId); put("event_id", eventId); put("kind", kind); put("code", code); put("stage", stage)
                put("detail", detail); put("recorded_at", at)
            },
        )
    }

    /** 앱 시작 때 남은 `reserved` 예약을 `abandoned` 로 바꾼다(지우지 않는다). 바꾼 수. */
    fun abandonReserved(): Int = writableDatabase.update("reservations", ContentValues().apply { put("state", "abandoned") }, "state = 'reserved'", null)

    /** event_id 의 레코드: (request_id, created_at, record_sha256, parent_request_id) — created_at, request_id 순. */
    fun recordsForEvent(eventId: String): List<List<String?>> =
        readableDatabase.rawQuery(
            "SELECT r.request_id, r.created_at, r.record_sha256, v.parent_request_id FROM records r LEFT JOIN reservations v " +
                "ON v.request_id = r.request_id WHERE r.event_id = ? ORDER BY r.created_at, r.request_id",
            arrayOf(eventId),
        ).use { c ->
            val out = ArrayList<List<String?>>()
            while (c.moveToNext()) out += listOf(c.getString(0), c.getString(1), c.getString(2), c.getStringOrNull(3))
            out
        }

    /** 사건에 레코드가 없을 때의 사유(밀림 · 세션 비활성 · 공간 부족 · 진단). */
    fun sessionEventsFor(eventId: String): List<List<String?>> =
        readableDatabase.rawQuery(
            "SELECT kind, code, stage, detail, recorded_at FROM session_events WHERE event_id = ? ORDER BY row_id",
            arrayOf(eventId),
        ).use { c ->
            val out = ArrayList<List<String?>>()
            while (c.moveToNext()) out += listOf(c.getString(0), c.getStringOrNull(1), c.getStringOrNull(2), c.getStringOrNull(3), c.getString(4))
            out
        }

    fun leftoverTemps(): List<String> = blobs.leftoverTemps()

    /** 봉인 레코드의 Ref · fallback 영수증이 가리키지 않는 blob(목록만, 삭제 없음). */
    fun orphanBlobs(): List<String> {
        val known = HashSet<String>()
        readableDatabase.rawQuery("SELECT record FROM records", null).use { c -> while (c.moveToNext()) known += ReceiptCodec.refShas(c.getBlob(0)) }
        readableDatabase.rawQuery("SELECT receipt FROM receipts WHERE operation = 'fallback'", null).use { c ->
            while (c.moveToNext()) known += ReceiptCodec.fallbackShas(c.getBlob(0), blobs::read)
        }
        return blobs.orphans(known)
    }

    companion object {
        const val NAME = "s1_analysis.db"
        const val VERSION = 1
    }
}

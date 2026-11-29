package org.nova508.ondevice.demo.delivery

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/** 원문 큐와 독립된 DB. 원문·요청·응답 원문·자격값은 저장하지 않는다. */
class DeliveryDb(private val context: Context) : SQLiteOpenHelper(context, NAME, null, VERSION), DeliveryStore {
    override fun onConfigure(db: SQLiteDatabase) { db.setForeignKeyConstraintsEnabled(true) }
    override fun onCreate(db: SQLiteDatabase) {
        val ddl = context.assets.open("demo_delivery_schema.sql").bufferedReader().use { it.readText() }
        ddl.split("-- statement").map { it.trim() }.filter { it.isNotEmpty() }.forEach { db.execSQL(it) }
    }
    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        error("delivery database has no upgrade path")
    }

    override fun get(id: String) = read(readableDatabase, id)
    fun eventIds(): List<String> = readableDatabase.rawQuery("SELECT event_id FROM deliveries ORDER BY event_id", null).use { c ->
        buildList { while (c.moveToNext()) add(c.getString(0)) }
    }
    override fun verifyBody(id: String, sha: String?): DeliveryRecord? = transaction { db ->
        val old = read(db, id)
        val checked = DeliveryRules.verifyBody(old, sha)
        if (checked != null && checked != old) {
            check(db.update("deliveries", ContentValues().apply {
                put("state", checked.state.name); put("reason", checked.reason!!.name)
            }, "event_id=?", arrayOf(id)) == 1)
        }
        checked
    }
    private fun read(db: SQLiteDatabase, id: String): DeliveryRecord? = db.rawQuery(
        "SELECT d.event_id,d.local_body_sha256,d.attempts,d.state,d.http_status,d.reason," +
            "r.status,r.server_seq,r.body_sha256,r.received_at FROM deliveries d " +
            "LEFT JOIN server_receipts r ON r.event_id=d.event_id WHERE d.event_id=?", arrayOf(id),
    ).use { c ->
        if (!c.moveToFirst()) null else DeliveryRecord(c.getString(0), c.getString(1), c.getInt(2),
            DeliveryState.valueOf(c.getString(3)), if (c.isNull(4)) null else c.getInt(4),
            if (c.isNull(5)) null else DeliveryReason.valueOf(c.getString(5)),
            if (c.isNull(6)) null else ServerReceipt(c.getString(0), c.getString(6), c.getLong(7), c.getString(8), c.getString(9)))
    }

    override fun begin(id: String, sha: String): DeliveryStart = transaction { db ->
        val old = read(db, id)
        val occupied = db.rawQuery("SELECT 1 FROM deliveries WHERE state='SENDING' LIMIT 1", null).use { it.moveToFirst() }
        val start = DeliveryRules.begin(old, id, sha, occupied)
        val row = start.record
        if (row != null && row != old) {
            if (old == null) db.insertOrThrow("deliveries", null, values(row))
            else check(db.update("deliveries", values(row), "event_id=?", arrayOf(id)) == 1)
        }
        start
    }

    override fun finish(record: DeliveryRecord) = transaction { db ->
        val old = requireNotNull(read(db, record.eventId))
        check(old.state == DeliveryState.SENDING && old.attempts == record.attempts && old.localBodySha256 == record.localBodySha256)
        check(record.state != DeliveryState.SENDING)
        check((record.state == DeliveryState.ACKED) == (record.receipt != null))
        record.receipt?.let { r ->
            check(r.eventId == record.eventId)
            db.insertOrThrow("server_receipts", null, ContentValues().apply {
                put("event_id", r.eventId); put("attempt", record.attempts); put("status", r.status)
                put("server_seq", r.serverSeq); put("body_sha256", r.bodySha256); put("received_at", r.receivedAt)
            })
        }
        check(db.update("deliveries", values(record), "event_id=? AND state='SENDING' AND attempts=?",
            arrayOf(record.eventId, record.attempts.toString())) == 1)
    }

    /** 앱 프로세스의 singleton 초기화에서 딱 한 번. Activity 재생성 중 진행 요청은 복구하지 않는다. */
    override fun recoverSending() {
        writableDatabase.execSQL("UPDATE deliveries SET state='UNCERTAIN',reason='INTERRUPTED' WHERE state='SENDING'")
    }

    private fun values(r: DeliveryRecord) = ContentValues().apply {
        put("event_id", r.eventId); put("local_body_sha256", r.localBodySha256); put("attempts", r.attempts)
        put("state", r.state.name); if (r.httpStatus == null) putNull("http_status") else put("http_status", r.httpStatus)
        if (r.reason == null) putNull("reason") else put("reason", r.reason.name)
    }

    private fun <T> transaction(block: (SQLiteDatabase) -> T): T {
        val db = writableDatabase
        db.beginTransaction()
        try { val result = block(db); db.setTransactionSuccessful(); return result }
        finally { db.endTransaction() }
    }

    companion object { const val NAME = "demo_delivery.db"; const val VERSION = 1 }
}

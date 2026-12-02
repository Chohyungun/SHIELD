package org.nova508.ondevice.demo.report

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONObject

/** All derived state is private. The original event_queue.db and capture files remain read-only. */
internal class ReportState(context: Context, mode: GenerationMode) : SQLiteOpenHelper(context,
    if (mode == GenerationMode.REHEARSAL) "report_rehearsal.db" else "report_bundles.db", null, 1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("""CREATE TABLE bundles(id TEXT PRIMARY KEY, source_sha TEXT NOT NULL, generation TEXT NOT NULL,
            explanation TEXT, manifest BLOB, receipt TEXT)""")
    }
    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) = error("지원하지 않는 묶음 DB 판본")

    data class Row(val generation: String, val explanation: JSONObject?, val manifest: ByteArray?, val receipt: JSONObject?)
    fun recover() {
        writableDatabase.execSQL("UPDATE bundles SET generation='중단됨 · 다시 생성 가능' WHERE generation='생성 중'")
    }
    @Synchronized fun row(bundle: ReportBundle): Row {
        val db = writableDatabase
        db.insertWithOnConflict("bundles", null, ContentValues().apply {
            put("id", bundle.id); put("source_sha", bundle.fingerprint); put("generation", "미생성")
        }, SQLiteDatabase.CONFLICT_IGNORE)
        // Photos missing on the first scan can be restored before submission. A frozen upload is immutable.
        db.update("bundles", ContentValues().apply {
            put("source_sha", bundle.fingerprint); put("generation", "미생성"); putNull("explanation")
        }, "id=? AND source_sha<>? AND manifest IS NULL", arrayOf(bundle.id, bundle.fingerprint))
        return db.rawQuery("SELECT source_sha,generation,explanation,manifest,receipt FROM bundles WHERE id=?",
            arrayOf(bundle.id)).use { c ->
            check(c.moveToFirst())
            check(c.getString(0) == bundle.fingerprint) { "묶음 원본 변경 · 기존 기록 보존" }
            Row(c.getString(1), c.getString(2)?.let(::JSONObject), if (c.isNull(3)) null else c.getBlob(3),
                c.getString(4)?.let(::JSONObject))
        }
    }
    fun generated(bundle: ReportBundle, state: String, explanation: JSONObject?) {
        check(writableDatabase.update("bundles", ContentValues().apply {
            put("generation", state); put("explanation", explanation?.let(::canonical))
        }, "id=? AND source_sha=? AND manifest IS NULL", arrayOf(bundle.id, bundle.fingerprint)) == 1)
    }

    /** Retried uploads reuse exact bytes, even after death between HTTP commit and receipt persistence. */
    @Synchronized fun freeze(bundle: ReportBundle, make: (Row) -> ByteArray): ByteArray {
        val row = row(bundle)
        row.manifest?.let { return it }
        val bytes = make(row)
        check(writableDatabase.update("bundles", ContentValues().apply { put("manifest", bytes) },
            "id=? AND manifest IS NULL", arrayOf(bundle.id)) == 1)
        return bytes
    }
    fun received(bundle: ReportBundle, receipt: JSONObject) {
        check(writableDatabase.update("bundles", ContentValues().apply { put("receipt", canonical(receipt)) },
            "id=? AND source_sha=? AND manifest IS NOT NULL", arrayOf(bundle.id, bundle.fingerprint)) == 1)
    }
}

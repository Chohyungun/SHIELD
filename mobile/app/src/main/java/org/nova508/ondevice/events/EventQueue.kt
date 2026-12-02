package org.nova508.ondevice.events

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/**
 * 네트워크가 끊겨도 사건 본문을 로컬에 보관한다. 전송을 재시도할 때 쓸 수 있도록 직렬화한 바이트를 그대로 둔다.
 *
 * DB 판 2는 `schema_version` 열을 추가한다. 판 1의 행은 NULL(v0 본문)로 남고 body와 state를 보존한다.
 * 전송 대상은 별도 전송 코드에서 v0.2로 제한한다.
 * 이 판 올림은 JVM 시험으로 확인할 수 없다(SQLite 는 Android 런타임). 실폰 설치 전에 에뮬레이터 확인이 선행 조건이다.
 */
class EventQueue(context: Context) : SQLiteOpenHelper(context, "event_queue.db", null, DB_VERSION) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE events(
                 event_id TEXT PRIMARY KEY,
                 body TEXT NOT NULL,
                 session_id TEXT,
                 created_ns INTEGER NOT NULL,
                 state TEXT NOT NULL DEFAULT 'pending',
                 attempts INTEGER NOT NULL DEFAULT 0,
                 last_status INTEGER,
                 dead_letter_reason TEXT,
                 schema_version TEXT)"""
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) db.execSQL("ALTER TABLE events ADD COLUMN schema_version TEXT")
    }

    /** 같은 event_id 가 이미 있으면 넣지 않는다(본문 불변). 넣었으면 true. */
    fun enqueue(eventId: String, body: String, sessionId: String, createdNs: Long): Boolean {
        val v = ContentValues().apply {
            put("event_id", eventId); put("body", body); put("session_id", sessionId); put("created_ns", createdNs)
            put("schema_version", InspectionEvent.SCHEMA)
        }
        return writableDatabase.insertWithOnConflict("events", null, v, SQLiteDatabase.CONFLICT_IGNORE) != -1L
    }

    fun count(state: String = "pending"): Long =
        readableDatabase.rawQuery("SELECT COUNT(*) FROM events WHERE state = ?", arrayOf(state)).use {
            it.moveToFirst(); it.getLong(0)
        }

    /** 분석의 원천: delivery를 붙이지 않은 큐 본문을 UTF-8로 그대로 다시 읽는다. */
    fun storedBody(eventId: String): ByteArray? =
        readableDatabase.rawQuery("SELECT body FROM events WHERE event_id = ? AND schema_version = ?",
            arrayOf(eventId, InspectionEvent.SCHEMA)).use {
            if (it.moveToFirst()) it.getString(0).toByteArray(Charsets.UTF_8) else null
        }

    /** Iterate one historical capture without loading unrelated sessions or changing delivery state. */
    fun visitSession(sessionId: String, visit: (String, String) -> Unit) {
        readableDatabase.rawQuery("SELECT event_id, body, schema_version FROM events WHERE session_id=? ORDER BY created_ns,event_id",
            arrayOf(sessionId)).use { cursor ->
            while (cursor.moveToNext()) {
                require(cursor.getString(2) == InspectionEvent.SCHEMA) { "지원하지 않는 사건 판본" }
                visit(cursor.getString(0), cursor.getString(1))
            }
        }
    }

    fun eventIds(): List<String> =
        readableDatabase.rawQuery("SELECT event_id FROM events WHERE schema_version = ? ORDER BY created_ns DESC, event_id",
            arrayOf(InspectionEvent.SCHEMA)).use { c ->
            buildList { while (c.moveToNext()) add(c.getString(0)) }
        }

    companion object {
        const val DB_VERSION = 2
    }
}

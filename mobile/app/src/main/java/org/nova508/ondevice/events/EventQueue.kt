package org.nova508.ondevice.events

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/**
 * 폰 로컬 이벤트 큐(1024b — 비행 중 단절이 기본). 직렬화한 본문 바이트를 그대로 보관하고 재시도 때 같은
 * 바이트를 보낸다(D §8-2). 동기화 워커 · 응답 처리(D §3-1) 는 D API 시험 가능 뒤 붙인다.
 *
 * DB 판 2(검증 규칙): `schema_version` 열을 더한다. 과거(판 1) 행은 NULL(= v0 본문)로 남고 body · state 는
 * 건드리지 않는다 — 자동 변환 · 삭제 · 전송 0. 나중에 붙일 전송 워커는 v0.2 행만 고른다.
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

    fun eventIds(): List<String> =
        readableDatabase.rawQuery("SELECT event_id FROM events WHERE schema_version = ? ORDER BY created_ns DESC, event_id",
            arrayOf(InspectionEvent.SCHEMA)).use { c ->
            buildList { while (c.moveToNext()) add(c.getString(0)) }
        }

    companion object {
        const val DB_VERSION = 2
    }
}

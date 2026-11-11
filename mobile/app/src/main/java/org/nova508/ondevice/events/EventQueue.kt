package org.nova508.ondevice.events

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/**
 * 폰 로컬 이벤트 큐(1024b — 비행 중 단절이 기본). 직렬화한 본문 바이트를 그대로 보관하고 재시도 때 같은
 * 바이트를 보낸다(D §8-2). 동기화 워커 · 응답 처리(D §3-1) 는 D API 시험 가능 뒤 붙인다.
 */
class EventQueue(context: Context) : SQLiteOpenHelper(context, "event_queue.db", null, 1) {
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
                 dead_letter_reason TEXT)"""
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}

    /** 같은 event_id 가 이미 있으면 넣지 않는다(본문 불변). 넣었으면 true. */
    fun enqueue(eventId: String, body: String, sessionId: String, createdNs: Long): Boolean {
        val v = ContentValues().apply {
            put("event_id", eventId); put("body", body); put("session_id", sessionId); put("created_ns", createdNs)
        }
        return writableDatabase.insertWithOnConflict("events", null, v, SQLiteDatabase.CONFLICT_IGNORE) != -1L
    }

    fun count(state: String = "pending"): Long =
        readableDatabase.rawQuery("SELECT COUNT(*) FROM events WHERE state = ?", arrayOf(state)).use {
            it.moveToFirst(); it.getLong(0)
        }
}

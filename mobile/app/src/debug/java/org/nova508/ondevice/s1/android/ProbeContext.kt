package org.nova508.ondevice.s1.android

import android.content.Context
import android.content.ContextWrapper
import android.database.DatabaseErrorHandler
import android.database.sqlite.SQLiteDatabase
import org.nova508.ondevice.s1.app.ProbeStorage
import java.io.File

/** SQLiteOpenHelper도 전용 DB 경로를 쓰게 한다. 기본 DB나 blob은 열지 않는다. */
class ProbeContext(base: Context, private val paths: ProbeStorage) : ContextWrapper(base) {
    override fun getApplicationContext(): Context = this
    override fun getFilesDir(): File = paths.filesRoot.apply { mkdirs() }
    override fun getDatabasePath(name: String): File = paths.database(name).also { it.parentFile!!.mkdirs() }
    override fun openOrCreateDatabase(name: String, mode: Int, factory: SQLiteDatabase.CursorFactory?): SQLiteDatabase =
        SQLiteDatabase.openOrCreateDatabase(getDatabasePath(name), factory)
    override fun openOrCreateDatabase(name: String, mode: Int, factory: SQLiteDatabase.CursorFactory?, errorHandler: DatabaseErrorHandler?): SQLiteDatabase =
        SQLiteDatabase.openOrCreateDatabase(getDatabasePath(name).path, factory, errorHandler)
}

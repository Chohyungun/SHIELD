package org.nova508.ondevice.s1.android

import org.nova508.ondevice.s1.app.S1Clock
import org.nova508.ondevice.s1.app.StartupRecovery
import java.time.Instant

/** 저장소마다 첫 진입에서만 복구한다. 임시 파일과 고아 blob은 목록만 기록한다. */
object AnalysisStartup {
    private val recovery = StartupRecovery()
    fun recover(db: AnalysisDb) = recovery.recover(db.storageKey, db::abandonReserved, db::orphanBlobs, db::leftoverTemps) { kind, detail ->
        db.sessionEvent("SYN-startup", null, kind, null, "store", detail, S1Clock.format(Instant.now()))
    }
}

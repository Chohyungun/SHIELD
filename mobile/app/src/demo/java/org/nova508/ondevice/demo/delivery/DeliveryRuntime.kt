package org.nova508.ondevice.demo.delivery

import android.content.Context
import org.nova508.ondevice.demo.DemoSessionSummary
import org.nova508.ondevice.events.EventQueue
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class DemoSnapshot(val session: String?, val events: List<DemoEventChoice>, val summary: DemoSessionSummary)

/** Activity 수명과 분리한다. 프로세스 시작 때만 sending을 복구하며 자격값은 보관하지 않는다. */
class DeliveryRuntime private constructor(private val context: Context) {
    private val db = DeliveryDb(context).also { it.recoverSending() }
    private val http = LoopbackHttp()
    private val sender = DeliverySender(db, { id -> EventQueue(context).use { it.storedBody(id) } }, http::post)
    private val submitted = AtomicBoolean(false)
    private val session = AtomicBoolean(false)
    val io = Executors.newSingleThreadExecutor()
    val busy: Boolean get() = submitted.get()
    val sessionBusy: Boolean get() = session.get()

    @Synchronized fun beginSession(): Boolean {
        if (busy || sessionBusy) return false
        session.set(true)
        return true
    }
    fun endSession() { session.set(false) }

    /** Report indexing, model inference and USB transfers share the camera/send exclusion. */
    @Synchronized fun reportWork(done: () -> Unit, job: () -> Unit): Boolean {
        if (sessionBusy || !submitted.compareAndSet(false, true)) return false
        try {
            io.execute {
                try { job() } finally { submitted.set(false); done() }
            }
        } catch (_: java.util.concurrent.RejectedExecutionException) { submitted.set(false); return false }
        return true
    }

    fun record(id: String) = sender.inspect(id)
    fun snapshot(session: String? = null): DemoSnapshot {
        val sid = session ?: context.getExternalFilesDir(null)?.let { File(it, "sessions/last_session.txt") }
            ?.takeIf(File::isFile)?.readText()?.trim()
        return EventQueue(context).use { queue ->
            val bodies = queue.eventIds().mapNotNull { id -> queue.storedBody(id)?.let { id to it } }.toMap()
            // JSON 파싱/세션 필터보다 먼저 확인한다. 손상·누락된 전송 이력을 목록에서 숨기지 않는다.
            val records = db.eventIds().mapNotNull { id -> db.verifyBody(id, bodies[id]?.let { DeliveryRules.sha256(it) }) }
            val events = DemoEvents.choices(sid, bodies, records)
            val validBodies = events.asSequence().filterNot { it.integrityIssue }.mapNotNull { bodies[it.id] }
            DemoSnapshot(sid, events, DemoSessionSummary.fromBodies(sid.orEmpty(), validBodies))
        }
    }

    /** 실행 큐에 넣기 전 선점. 연속 탭을 뒤에 쌓아 자동 재전송처럼 실행하지 않는다. */
    @Synchronized fun send(id: String, settings: LoopbackConnection, done: (DeliveryResult) -> Unit): Boolean {
        if (sessionBusy || !submitted.compareAndSet(false, true)) { settings.close(); return false }
        try {
            io.execute {
                val result = try { sender.send(id, settings) }
                    catch (_: Exception) { DeliveryResult(problem = DeliveryReason.STORAGE) }
                    finally { settings.close(); submitted.set(false) }
                done(result)
            }
        } catch (_: Exception) { settings.close(); submitted.set(false); return false }
        return true
    }

    companion object {
        @Volatile private var instance: DeliveryRuntime? = null
        fun get(context: Context): DeliveryRuntime = instance ?: synchronized(this) {
            instance ?: DeliveryRuntime(context.applicationContext).also { instance = it }
        }
    }
}

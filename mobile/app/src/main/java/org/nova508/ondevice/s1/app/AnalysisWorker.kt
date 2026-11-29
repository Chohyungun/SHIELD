package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.explain.CancelToken
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 분석 작업 스레드 하나 · 유한 대기열(미니스펙 §10, 용량 16 은 제안값). 검출 스레드는 [offer] 만 부르고 기다리지 않는다.
 * - 대기열이 차면 false — 호출자가 `skipped_backlog` 로 남긴다(조용히 버리지 않는다).
 * - 작업 하나의 예외(OutOfMemoryError 포함)는 [onFailure] 로 넘기고 스레드는 계속 돈다(분석 결함이 검출 · 큐로 번지지 않는다).
 * - [stop]: 새 작업을 받지 않고, 진행 중 작업을 [graceMillis] 기다린 뒤 [cancel] 을 켠다. 남은 대기 작업은 `skipped_session_end` 로 돌려준다.
 * `java.util.concurrent` 만 써서 JVM 에서 시험한다. 낮은 스레드 우선순위는 [threadPriority] 로 받는다(Android 는 백그라운드 값).
 */
class AnalysisWorker(
    capacity: Int = CAPACITY,
    private val graceMillis: Long = GRACE_MILLIS,
    private val threadPriority: Int = Thread.MIN_PRIORITY,
    private val onFailure: (String, Throwable) -> Unit,
    private val job: (String, CancelToken) -> Unit,
) {
    private val stopping = AtomicBoolean(false)
    private val cancelled = AtomicBoolean(false)
    val cancel: CancelToken = CancelToken { cancelled.get() }
    private val queue = ArrayBlockingQueue<Runnable>(capacity)
    private val ids = java.util.concurrent.ConcurrentHashMap<Runnable, String>()
    private val pool = ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS, queue) { r ->
        Thread(r, "s1-analysis").also { it.priority = threadPriority; it.isDaemon = true }
    }

    /** 대기열에 넣었으면 true. 차 있거나 멈추는 중이면 false. */
    @Synchronized fun offer(eventId: String): Boolean {
        if (stopping.get()) return false
        val r = object : Runnable { override fun run() {
            try {
                job(eventId, cancel)
            } catch (t: Throwable) {
                if (t is VirtualMachineError && t !is OutOfMemoryError) throw t
                runCatching { onFailure(eventId, t) }
            } finally {
                ids.remove(this)
            }
        } }
        ids[r] = eventId
        return try {
            pool.execute(r)
            true
        } catch (e: java.util.concurrent.RejectedExecutionException) {
            ids.remove(r)
            false
        }
    }

    /** 멈춤: 남은 대기 event_id 목록을 돌려준다(호출자가 `skipped_session_end` 로 남긴다). */
    fun stop(): List<String> {
        val left = ArrayList<Runnable>()
        synchronized(this) {
            stopping.set(true)
            queue.drainTo(left)
            pool.shutdown()
        }
        if (!pool.awaitTermination(graceMillis, TimeUnit.MILLISECONDS)) {
            cancelled.set(true)
            pool.awaitTermination(graceMillis, TimeUnit.MILLISECONDS)
        }
        return left.mapNotNull { ids.remove(it) }
    }

    val cancelRequested: Boolean get() = cancelled.get()
    val terminated: Boolean get() = pool.isTerminated

    /** 저장소가 아직 쓰이는 동안 닫지 않는다. 종료가 늦으면 별도 정리 스레드가 맡는다. */
    fun whenTerminated(action: () -> Unit) {
        if (terminated) action() else Thread({
            while (!pool.awaitTermination(1, TimeUnit.DAYS)) Unit
            action()
        }, "s1-store-close").also { it.isDaemon = true; it.start() }
    }

    companion object {
        const val CAPACITY = 16
        const val GRACE_MILLIS = 5_000L
        const val SKIPPED_BACKLOG = "skipped_backlog"
        const val SKIPPED_SESSION_END = "skipped_session_end"
        const val JOB_FAILED = "S1C_ANALYSIS_JOB"
    }
}

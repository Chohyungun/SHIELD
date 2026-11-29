package org.nova508.ondevice.s1.app

/** 프로세스 내 검사 소유권. 늦은 콜백은 다른 소유자의 lease를 풀 수 없다. */
class ProbeOwners {
    private var current: Any? = null
    @Synchronized fun acquire(owner: Any): Boolean {
        if (current != null) return false
        current = owner
        return true
    }
    @Synchronized fun release(owner: Any) { if (current === owner) current = null }
}

/** 모든 획득·인계·종료 전이는 같은 잠금 아래에서 실행한다. show는 UI 스레드에서만 호출한다. */
class ProbeLifecycle(private val owners: ProbeOwners) {
    private enum class Phase { NEW, WORKER, VIEW, DONE }
    private val owner = Any()
    private var phase = Phase.NEW
    private var destroyed = false

    @Synchronized fun start(): Boolean {
        if (destroyed || phase != Phase.NEW || !owners.acquire(owner)) return false
        phase = Phase.WORKER
        return true
    }
    @Synchronized fun handoff(show: () -> Unit): Boolean {
        if (destroyed || phase != Phase.WORKER) return false
        show()
        phase = Phase.VIEW
        return true
    }
    @Synchronized fun destroy() { destroyed = true }
    @Synchronized fun workerFinished() { if (phase == Phase.WORKER) release() }
    @Synchronized fun storageClosed() { if (phase == Phase.VIEW) release() }
    fun closeStorage(close: () -> Unit) { try { close() } finally { storageClosed() } }
    @Synchronized fun keepsView(): Boolean = phase == Phase.VIEW && !destroyed
    private fun release() { phase = Phase.DONE; owners.release(owner) }
}

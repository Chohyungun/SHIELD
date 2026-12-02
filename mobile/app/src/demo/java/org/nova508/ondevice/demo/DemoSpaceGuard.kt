package org.nova508.ondevice.demo

/** Leave space for flushing the log and event queue. Poll outside per-frame stage timers. */
internal class DemoSpaceGuard(private val nowMs: () -> Long, private val freeBytes: () -> Long) {
    private var nextCheck = Long.MIN_VALUE
    private var low = false
    fun low(): Boolean {
        val now = nowMs()
        if (now >= nextCheck) {
            low = freeBytes() < MIN_FREE_BYTES
            nextCheck = now + 1000L
        }
        return low
    }
    companion object { const val MIN_FREE_BYTES = 128L * 1024 * 1024 }
}

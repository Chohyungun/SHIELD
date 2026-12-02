package org.nova508.ondevice.demo.report

import java.io.File
import java.util.concurrent.CancellationException
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

internal class PhoneMemoryLow : Exception()

/** One call owns one child. The next model may start only after this one has exited. */
internal object PhoneModelProcess {
    fun invoke(output: File, timeoutMs: Long, limit: Int, cancelled: () -> Boolean,
               memoryLow: () -> Boolean, start: () -> Process): ByteArray {
        fun checkResources() {
            if (cancelled()) throw CancellationException()
            if (memoryLow()) throw PhoneMemoryLow()
        }
        checkResources()
        val started = System.nanoTime()
        val budget = TimeUnit.MILLISECONDS.toNanos(timeoutMs)
        val process = start()
        try {
            while (true) {
                val ended = process.waitFor(100, TimeUnit.MILLISECONDS)
                checkResources()
                if (System.nanoTime() - started >= budget) throw TimeoutException()
                check(output.length() <= limit)
                if (ended) break
            }
            check(process.exitValue() == 0 && output.length() in 1..limit)
            return output.readBytes().also { checkResources() }
        } finally {
            if (process.isAlive) {
                process.destroyForcibly()
                // Destruction is asynchronous. Reap also when the waiting worker was interrupted.
                var interrupted = false
                while (process.isAlive) {
                    try { process.waitFor() } catch (_: InterruptedException) { interrupted = true }
                }
                if (interrupted) Thread.currentThread().interrupt()
            }
        }
    }
}

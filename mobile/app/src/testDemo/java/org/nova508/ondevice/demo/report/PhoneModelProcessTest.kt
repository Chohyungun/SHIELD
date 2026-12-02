package org.nova508.ondevice.demo.report

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.util.concurrent.CancellationException
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

class PhoneModelProcessTest {
    @get:Rule val tmp = TemporaryFolder()
    private class Child(val code: Int = 0, val onPoll: () -> Boolean) : Process() {
        var running = true
        var killed = false
        override fun isAlive() = running
        override fun getOutputStream() = ByteArrayOutputStream()
        override fun getInputStream() = ByteArrayInputStream(byteArrayOf())
        override fun getErrorStream() = ByteArrayInputStream(byteArrayOf())
        override fun exitValue(): Int { check(!running); return code }
        override fun destroy() { killed = true }
        override fun destroyForcibly(): Process { destroy(); return this }
        override fun waitFor(): Int { running = false; return code }
        override fun waitFor(timeout: Long, unit: TimeUnit): Boolean {
            if (onPoll()) running = false
            return !running
        }
    }

    @Test fun secondModelStartsOnlyAfterFirstExited() {
        val file = tmp.newFile().apply { writeBytes(byteArrayOf(4,3)) }
        val embed = Child { true }
        val generate = Child { true }
        for (p in listOf(embed,generate)) {
            val output = PhoneModelProcess.invoke(file,10000,2,{false},{false}) {
                if (p === generate) assertFalse(embed.isAlive)
                p
            }
            assertArrayEquals(byteArrayOf(4,3),output)
            assertFalse(p.isAlive)
        }
    }
    @Test fun cancellationMemoryPressureTimeoutAndNativeFailureDiscardPartialStdout() {
        val file = tmp.newFile().apply { writeText("partial") }
        for (kind in listOf("cancel","memory","timeout","exit")) {
            var polled = false
            val child = Child(3) { polled = true; kind == "exit" }
            val failure = assertThrows(Exception::class.java) {
                PhoneModelProcess.invoke(file,if (kind == "timeout") 0 else 10000,32,
                    { polled && kind == "cancel" }, { polled && kind == "memory" }) { child }
            }
            assertEquals(when(kind) {
                "cancel" -> CancellationException::class.java
                "memory" -> PhoneMemoryLow::class.java
                "timeout" -> TimeoutException::class.java
                else -> IllegalStateException::class.java
            },failure.javaClass)
            assertFalse(child.isAlive)
            assertEquals(kind != "exit",child.killed)
        }
        assertThrows(PhoneMemoryLow::class.java) {
            PhoneModelProcess.invoke(file,100,32,{false},{true}) { error("memory gate should precede load") }
        }
    }
}

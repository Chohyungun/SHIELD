package org.nova508.ondevice.demo

import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.demo.delivery.*
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

class LoopbackHttpTest {
    private class Fake(url: URL, val code: Int, val reply: ByteArray) : HttpURLConnection(url) {
        val sent = ByteArrayOutputStream()
        var disconnected = false
        var fixedLength = -1
        override fun connect() { error("fake has no network") }
        override fun disconnect() { disconnected = true }
        override fun usingProxy() = false
        override fun getOutputStream() = sent
        override fun getResponseCode() = code
        override fun getInputStream() = ByteArrayInputStream(reply)
        override fun getErrorStream() = ByteArrayInputStream(reply)
        override fun setFixedLengthStreamingMode(length: Int) { fixedLength = length }
    }

    @Test fun fixedLoopbackPostUsesOneConnectionAndNeverFollowsRedirects() {
        for (status in listOf(201, 200, 401, 403, 409, 413, 422, 503, 302)) {
            var calls = 0
            lateinit var fake: Fake
            val http = LoopbackHttp { url -> calls++; Fake(url, status, "{}".toByteArray()).also { fake = it } }
            val c = LoopbackConnection(8123, "fake-secret".toCharArray())
            assertEquals(status, http.post(c, "{}".toByteArray()).code)
            assertEquals("http://127.0.0.1:8123/api/v1/events", fake.url.toString())
            assertEquals("POST", fake.requestMethod)
            assertFalse(fake.instanceFollowRedirects)
            assertFalse(fake.useCaches)
            assertEquals("Bearer fake-secret", fake.getRequestProperty("Authorization"))
            assertEquals("application/json; charset=utf-8", fake.getRequestProperty("Content-Type"))
            assertEquals("close", fake.getRequestProperty("Connection"))
            assertEquals(2, fake.fixedLength)
            assertArrayEquals("{}".toByteArray(), fake.sent.toByteArray())
            assertTrue(fake.connectTimeout > 0 && fake.readTimeout > 0)
            assertEquals(1, calls)
            assertTrue(fake.disconnected)
            assertFalse(c.toString().contains("fake-secret"))
            c.close()
        }
    }

    @Test fun invalidPortAndHeaderInjectionAreRejectedWithoutOpeningAnything() {
        for (port in listOf(0, -1, 65536)) assertThrows(IllegalArgumentException::class.java) {
            LoopbackConnection(port, "fake".toCharArray())
        }
        for (token in listOf("", "fake\r\nInjected: yes", "two words", "한글"))
            assertThrows(IllegalArgumentException::class.java) { LoopbackConnection(8000, token.toCharArray()) }
    }

    @Test fun responseLimitAndClosedTokenFailSafely() {
        lateinit var fake: Fake
        val http = LoopbackHttp { url -> Fake(url, 201, ByteArray(20_000)).also { fake = it } }
        val c = LoopbackConnection(8000, "fake".toCharArray())
        assertThrows(java.io.IOException::class.java) { http.post(c, "{}".toByteArray()) }
        assertTrue(fake.disconnected)
        c.close()
        assertThrows(IllegalStateException::class.java) { c.authorization() }
    }
}

package org.nova508.ondevice.demo.delivery

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.Proxy
import java.net.URL

/** 호스트를 받지 않는다. 자격값은 요청 수명 동안의 메모리 사본이며 출력·직렬화하지 않는다. */
class LoopbackConnection(val port: Int, token: CharArray) : AutoCloseable {
    private val secret = token.copyOf()
    init {
        require(port in 1..65535) { "invalid port" }
        require(secret.size in 1..4096 && secret.all { it.code in 33..126 }) { "invalid token" }
    }
    fun url() = URL("http", "127.0.0.1", port, "/api/v1/events")
    internal fun authorization(): String {
        check(secret.isNotEmpty() && secret[0] != '\u0000') { "connection closed" }
        return "Bearer " + String(secret)
    }
    override fun close() { secret.fill('\u0000') }
    override fun toString() = "LoopbackConnection(port=$port, token=<hidden>)"
}

class HttpReply(val code: Int, val body: ByteArray) {
    override fun toString() = "HttpReply(code=$code, body=<hidden>)"
}

/** 소켓·서버가 필요 없는 opener 주입. 재시도 루프·리다이렉트·프록시·캐시를 사용하지 않는다. */
class LoopbackHttp(private val open: (URL) -> HttpURLConnection = {
    it.openConnection(Proxy.NO_PROXY) as HttpURLConnection
}) {
    fun post(settings: LoopbackConnection, bytes: ByteArray): HttpReply {
        require(bytes.size <= DeliveryRules.MAX_WIRE_BYTES) { "request too large" }
        val auth = settings.authorization()
        val connection = open(settings.url())
        try {
            connection.requestMethod = "POST"
            connection.instanceFollowRedirects = false
            connection.useCaches = false
            connection.connectTimeout = 10_000
            connection.readTimeout = 15_000
            connection.doOutput = true
            connection.setRequestProperty("Authorization", auth)
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            connection.setRequestProperty("Accept", "application/json")
            connection.setRequestProperty("Connection", "close")
            connection.setFixedLengthStreamingMode(bytes.size)
            connection.outputStream.use { it.write(bytes) }
            val code = connection.responseCode
            // 오류 메시지에는 토큰·본문 반사가 있을 수 있으므로 아예 읽거나 보관하지 않는다.
            if (code != 200 && code != 201) return HttpReply(code, byteArrayOf())
            val out = ByteArrayOutputStream()
            connection.inputStream.use { stream ->
                val buffer = ByteArray(2048)
                while (true) {
                    val n = stream.read(buffer)
                    if (n < 0) break
                    if (out.size() + n > DeliveryRules.MAX_RECEIPT_BYTES) throw IOException("receipt too large")
                    out.write(buffer, 0, n)
                }
            }
            return HttpReply(code, out.toByteArray())
        } finally { connection.disconnect() }
    }
}

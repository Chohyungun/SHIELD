package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.nova508.ondevice.demo.delivery.LoopbackConnection
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.Proxy
import java.net.URL

internal data class Reply(val code: Int, val json: JSONObject?)
internal fun interface BundleWire {
    fun request(method: String, path: String, mime: String?, size: Long, body: ((OutputStream) -> Unit)?): Reply
}

internal class UsbWire(private val settings: LoopbackConnection) : BundleWire {
    override fun request(method: String, path: String, mime: String?, size: Long, body: ((OutputStream) -> Unit)?): Reply {
        val conn = URL("http", "127.0.0.1", settings.port, path).openConnection(Proxy.NO_PROXY) as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.useCaches = false
            conn.instanceFollowRedirects = false
            conn.connectTimeout = 10_000
            conn.readTimeout = 30_000
            conn.setRequestProperty("Authorization", settings.authorization())
            conn.setRequestProperty("Accept", "application/json")
            if (body != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", mime)
                conn.setFixedLengthStreamingMode(size)
                conn.outputStream.use(body)
            }
            val status = conn.responseCode
            if (status !in 200..299) return Reply(status, null)
            val bytes = conn.inputStream.use { input ->
                val out = java.io.ByteArrayOutputStream()
                val buf = ByteArray(2048)
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    if (out.size() + n > 65536) throw IOException("서버 응답 크기 초과")
                    out.write(buf, 0, n)
                }
                out.toByteArray()
            }
            return Reply(status, if (bytes.isEmpty()) null else JSONObject(String(bytes, Charsets.UTF_8)))
        } finally {
            conn.disconnect()
        }
    }
}

internal class BundleUpload(private val wire: BundleWire, private val scratch: File) {
    fun send(bundle: ReportBundle, manifest: ByteArray, original: (String) -> File, freeze: () -> Unit = {}): JSONObject {
        val base = "/api/v1/bundles/${bundle.id}"
        val sha = manifest.sha256()
        fun sendJson(method: String, path: String, bytes: ByteArray) =
            wire.request(method, path, "application/json", bytes.size.toLong()) { it.write(bytes) }
        fun verified(info: JSONObject): JSONObject {
            require(info.getString("bundle_id") == bundle.id && info.getString("manifest_sha256") == sha) {
                "묶음 ID 또는 접수 지문 불일치"
            }
            return info
        }
        fun receipt(info: JSONObject): JSONObject? {
            val r = info.optJSONObject("receipt") ?: info
            if (r.isNull("report_id")) return null
            verified(r)
            require(r.getLong("report_id") > 0)
            return JSONObject().put("bundle_id", bundle.id).put("manifest_sha256", sha).put("report_id", r.getLong("report_id"))
        }
        val status = wire.request("GET", "$base/status", null, 0, null)
        val state = if (status.code == 404) {
            freeze()
            verified(requireNotNull(sendJson("PUT", "$base/manifest", manifest).ok().json))
        } else verified(requireNotNull(status.ok().json)).also { freeze() }
        if (state.getString("status") == "committed") return requireNotNull(receipt(state))
        require(state.getString("status") == "staged" && state.isNull("receipt"))
        val photos = bundle.photos.associateBy { it.getString("frame_sha256") }
        val missing = state.getJSONArray("missing_frame_sha256s")
        val received = state.getJSONArray("received_frame_sha256s")
        val partition = listOf(missing, received).flatMap { arr -> List(arr.length()) { arr.getString(it) } }
        require(partition.size == photos.size && partition.toSet() == photos.keys) { "서버 사진 목록 불일치" }
        for (i in 0 until missing.length()) {
            val id = missing.getString(i)
            val photo = requireNotNull(photos[id]) { "서버가 선언되지 않은 사진을 요청했습니다" }
            val expected = photo.getLong("bytes")
            val source = original(id)
            require(source.isFile && source.length() == expected) { "대표 사진 누락 또는 변경" }
            // The source is on shared external storage. Send only a verified snapshot of its bytes.
            val copy = File.createTempFile("bundle-frame-", ".tmp", scratch)
            try {
                source.inputStream().use { input -> copy.outputStream().use { out ->
                    val buf = ByteArray(65536)
                    var total = 0L
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        total += n
                        require(total <= expected) { "대표 사진 크기 변경" }
                        out.write(buf, 0, n)
                    }
                } }
                require(copy.length() == expected && copy.digest() == id) { "대표 사진 지문 불일치" }
                wire.request("PUT", "$base/frames/$id", "image/jpeg", expected) { out ->
                    copy.inputStream().use { it.copyTo(out) }
                }.ok()
            } finally { copy.delete() }
        }
        val commit = canonical(JSONObject().put("manifest_sha256", sha)).toByteArray()
        return requireNotNull(receipt(requireNotNull(sendJson("POST", "$base/commit", commit).ok().json))) { "확정 영수증 누락" }
    }

    private fun Reply.ok(): Reply {
        if (code !in 200..299) throw IOException(when (code) {
            401, 403 -> "USB 수집 토큰·승인 확인 필요"
            409 -> "서버 접수 내용 충돌 · 기존 보고서 보존"
            else -> "USB 접수 실패 · HTTP $code"
        })
        return this
    }
}

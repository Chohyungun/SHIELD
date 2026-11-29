package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.contract.LocalRecord
import org.nova508.ondevice.s1.contract.RecordSchemas
import org.nova508.ondevice.s1.contract.RecordVersions
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.json.*
import org.nova508.ondevice.s1.pipeline.Receipt

/**
 * 한 번 읽어 복사한 바이트를 검사하고 그 사본만 화면에 넘긴다. 검증 뒤 파일을 다시 열지 않는다.
 * 레코드 판은 닫힌 판별로 정한다(v0.2 · v0.3, 그 밖은 실패). schema 사본이 있으면 같은 사본으로 그 판의 계약 검사까지 한다 —
 * 저장된 레코드를 다른 판으로 바꾸거나 다시 쓰지 않는다.
 */
object StoredVerification {
    data class Issue(val ref: String, val reason: String)
    class Snapshot(val record: ByteArray, private val blobs: Map<String, ByteArray?>, val issues: List<Issue>) {
        fun read(sha: String): ByteArray? = blobs[sha]?.copyOf()
    }

    fun inspect(record: ByteArray, receipts: List<Receipt>, readBlob: (String) -> ByteArray?, schemas: RecordSchemas? = null): Snapshot {
        val raw = record.copyOf()
        val issues = ArrayList<Issue>()
        val blobs = LinkedHashMap<String, ByteArray?>()
        val readErrors = HashMap<String, String>()
        fun issue(ref: String, reason: String) { issues += Issue(ref, reason) }
        fun bytes(ref: String, sha: String?, size: Long?): ByteArray? {
            if (sha == null || !Hex.SHA256_RE.matches(sha)) { issue(ref, "invalid sha256"); return null }
            if (size == null || size < 0) { issue(ref, "expected size unavailable"); return null }
            if (!blobs.containsKey(sha)) {
                blobs[sha] = try { readBlob(sha)?.copyOf() } catch (e: Exception) {
                    readErrors[sha] = "readBlob ${e.javaClass.simpleName}"; null
                }
            }
            val b = blobs[sha]
            if (b == null) { issue(ref, readErrors[sha] ?: "missing blob"); return null }
            var good = true
            if (b.size.toLong() != size) { issue(ref, "size mismatch"); good = false }
            if (Hex.sha256(b) != sha) { issue(ref, "sha256 mismatch"); good = false }
            return b.takeIf { good }
        }
        fun obj(ref: String, b: ByteArray?): JObj? {
            if (b == null) return null
            return try { LJson.read(b) as JObj } catch (e: Exception) { issue(ref, "invalid JSON object"); null }
        }
        fun str(o: JObj?, key: String) = (o?.get(key) as? JStr)?.value
        fun refSize(o: JObj): Long? = try { (o["size_bytes"] as? JNum)?.bigInteger()?.longValueExact() } catch (_: Exception) { null }
        val persist = receipts.filter { it.operation == "persist" && it.result == "pass" }.maxByOrNull { it.sequence }
        if (persist == null) issue("record", "persist receipt missing")
        else {
            if (Hex.sha256(raw) != persist.artifactSha256) issue("record", "sha256 mismatch")
            if (raw.size.toLong() != persist.artifactSize) issue("record", "size mismatch")
        }
        if (issues.isNotEmpty()) return Snapshot(raw, blobs, issues)
        val r = obj("record", raw) ?: return Snapshot(raw, blobs, issues)
        val rid = str(r, "request_id")
        if (rid != persist?.requestId) issue("record", "request identity mismatch")
        try { RecordVersions.edition(raw) } catch (e: StrictFailure) { issue("record", "unknown record version") }
        val byId = LinkedHashMap<String, ByteArray>()
        for (name in listOf("event_body") + LocalRecord.REF_NAMES) {
            val value = r[name]
            if (value is JNull && name != "event_body") continue
            val ref = value as? JObj
            if (ref == null) issue(name, "missing Ref") else {
                val b = bytes(name, str(ref, "sha256"), refSize(ref))
                val id = str(ref, "artifact_id")
                if (b != null && id != null) byId[id] = b
            }
        }
        if (schemas != null && issues.isEmpty()) {
            try { RecordVersions.validate(raw, byId, null, schemas) } catch (e: StrictFailure) { issue("record", "contract ${e.code}/${e.stage}") }
        }
        val fb = receipts.filter { it.operation == "fallback" }.maxByOrNull { it.sequence }
        if (str(r, "fallback_signal") == "template_requested" && fb?.result == "pass") {
            val body = obj("fallback.receipt", bytes("fallback.receipt", fb.artifactSha256, fb.artifactSize))
            if (body != null) {
                if (str(body, "request_id") != rid || str(body, "mode") != "template" || body["valid"] != JBool(true)) issue("fallback.receipt", "identity or result mismatch")
                val validationSha = str(body, "validation_sha256")
                val validation = obj("fallback.validation", bytes("fallback.validation", validationSha, fb.linkedSizes[validationSha]))
                if (validation != null) {
                    if (str(validation, "request_id") != rid || validation["valid"] != JBool(true) ||
                        str(validation, "input_sha256") != str(r["request"] as? JObj, "sha256") ||
                        str(validation, "snapshot_sha256") != str(r["snapshot"] as? JObj, "sha256")) issue("fallback.validation", "identity or input mismatch")
                    for ((name, key) in listOf("fallback.raw_output" to "raw_output_sha256", "fallback.retrieval" to "retrieval_result_sha256")) {
                        val sha = str(validation, key)
                        bytes(name, sha, fb.linkedSizes[sha])
                    }
                }
            }
        }
        return Snapshot(raw, blobs, issues)
    }
}

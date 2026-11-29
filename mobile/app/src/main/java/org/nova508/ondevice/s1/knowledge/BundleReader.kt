package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonFailKind
import org.nova508.ondevice.s1.json.JsonReadFailure
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.StrictJsonReader
import org.nova508.ondevice.s1.json.UnicodeScalars
import java.math.BigInteger

/**
 * 묶음 6파일의 읽기 원천(미니스펙 §1-2). 순수 패키지는 파일 · assets 를 직접 열지 않는다 —
 * JVM 시험은 디렉터리 구현, 앱은 assets 구현(⑩)을 넘긴다.
 */
interface BundleSource {
    /** 묶음 경로나 그 상위에 심볼릭 링크가 있는가(D `read_bundle` 1단계). */
    fun hasSymlinkInPath(): Boolean

    fun isDirectory(): Boolean

    fun names(): Set<String>

    /** 링크가 아닌 일반 파일인가. */
    fun isRegularFile(name: String): Boolean

    fun read(name: String): ByteArray
}

/** 묶음을 쓰는 쪽이 알고 있는 외부 pin(D `load_knowledge_v1` 인자). */
data class BundlePins(
    val expectedManifestSha256: String?,
    val approvalPolicyRef: String?,
    val purpose: String,
    val allowSynthetic: Boolean,
)

class BundleDocuments(val docs: Map<String, JObj>, val raw: Map<String, ByteArray>, val profile: KnowledgeProfile = KnowledgeProfile.LEGACY)

/** D `strict_json` · `canonical` · `parse_document` · `read_bundle`(knowledge_v1_validation.py :35~:193) 이식. */
object BundleReader {
    private val MANIFEST_PIN = Regex("[0-9a-f]{64}")
    val EXPECTED_NAMES: Set<String> = (KnowledgeSchema.FILES + "manifest.json").toSet()

    /** `strict_json`: 실패는 모두 `K_JSON`. C 자원 가드(S1C)는 그대로 통과한다. */
    fun strictJson(raw: ByteArray, profile: KnowledgeProfile = KnowledgeProfile.LEGACY): JsonValue = try {
        StrictJsonReader.read(raw, if (profile == KnowledgeProfile.LOADER_V2) StrictJsonReader.Profile.D_LOADER_V2 else StrictJsonReader.Profile.GUARDED)
    } catch (e: JsonReadFailure) {
        val detail = if (e.kind == JsonFailKind.DUPLICATE) "duplicate key: ${e.detail}" else e.detail
        kfail("K_JSON", if (profile == KnowledgeProfile.LOADER_V2) UnicodeScalars.safeDetail(detail) else detail)
    }

    /** D `canonical`: 정수 ±(2^53−1) 밖이면 `K_SCHEMA`, 그다음 Python `json.dumps(sort_keys, ensure_ascii=False, compact)`. */
    fun canonical(v: JsonValue, profile: KnowledgeProfile = KnowledgeProfile.LEGACY): ByteArray {
        if (profile == KnowledgeProfile.LOADER_V2) {
            UnicodeScalars.violation(v, StrictJsonReader.MAX_DEPTH)?.let { kfail("K_JSON", it) }
        }
        checkRange(v)
        return CanonicalWriter.bytes(v, CanonicalWriter.Numbers.PY_INT)
    }

    private fun checkRange(v: JsonValue) {
        when (v) {
            is JNum -> if (v.isInt && v.bigInteger().abs() > KnowledgeSchema.MAX_INTEGER) {
                kfail("K_SCHEMA", "integer outside interoperable canonical range")
            }
            is JObj -> v.members.forEach { checkRange(it.second) }
            is JArr -> v.items.forEach { checkRange(it) }
            else -> Unit
        }
    }

    fun parseDocument(name: String, raw: ByteArray, profile: KnowledgeProfile = KnowledgeProfile.LEGACY): JObj {
        val obj = strictJson(raw, profile)
        if (!KnowledgeSchema.valid(name, obj)) kfail("K_SCHEMA", name)
        return obj as JObj
    }

    fun read(source: BundleSource, pins: BundlePins, profile: KnowledgeProfile = KnowledgeProfile.LEGACY): BundleDocuments {
        if (source.hasSymlinkInPath()) kfail("K_PATH", "symlink in bundle path")
        if (!source.isDirectory()) kfail("K_PATH", "bundle directory missing")
        if (source.names() != EXPECTED_NAMES) kfail("K_PATH", "bundle must contain exactly six fixed files")
        val raw = LinkedHashMap<String, ByteArray>()
        for (name in EXPECTED_NAMES.sorted()) {
            if (!source.isRegularFile(name)) kfail("K_PATH", "not a regular bundle file: $name")
            raw[name] = source.read(name)
        }
        val pin = pins.expectedManifestSha256 ?: ""
        if (!MANIFEST_PIN.matches(pin)) kfail("K_MANIFEST_HASH", "external expected hash required")
        if (Hex.sha256(raw.getValue("manifest.json")) != pin) kfail("K_MANIFEST_HASH", "manifest differs from external pin")
        val docs = LinkedHashMap<String, JObj>()
        if (profile == KnowledgeProfile.LEGACY) {
            for ((name, bytes) in raw) docs[name] = parseDocument(name, bytes)
        } else {
            for ((name, bytes) in raw) docs[name] = parseDocument(name, bytes, profile)
        }
        val manifest = docs.getValue("manifest.json")
        if ((manifest["synthetic"] as JBool).value && !pins.allowSynthetic) kfail("K_SYNTHETIC", "synthetic bundle rejected by production loader")
        if ((manifest["purpose"] as JStr).value != pins.purpose) kfail("K_PURPOSE", "bundle purpose differs from caller purpose")
        val policy = pins.approvalPolicyRef
        if (policy.isNullOrEmpty() || (docs.getValue("approvals.json")["approval_policy_ref"] as JStr).value != policy) {
            kfail("K_POLICY", "approval policy differs from external pin")
        }
        val files = manifest["files"] as JObj
        if (files.keys != KnowledgeSchema.FILES.toSet()) kfail("K_SCHEMA", "manifest file list differs")
        for (name in KnowledgeSchema.FILES) {
            val f = files[name] as JObj
            val bytes = raw.getValue(name)
            if ((f["file_sha256"] as JStr).value != Hex.sha256(bytes) ||
                (f["size_bytes"] as JNum).bigInteger() != BigInteger.valueOf(bytes.size.toLong())
            ) {
                kfail("K_FILE_HASH", name)
            }
        }
        val knowledge = docs.getValue("knowledge.json")
        if ((knowledge["knowledge_version"] as JStr).value != (manifest["knowledge_version"] as JStr).value) {
            kfail("K_SCHEMA", "knowledge version differs")
        }
        if (!countsEqual(manifest["counts"] as JObj, knowledge)) kfail("K_SCHEMA", "manifest area/kind counts differ")
        if ((manifest["inputs"] as JObj).keys != setOf("original", "ai_review")) kfail("K_SCHEMA", "input identities required")
        return BundleDocuments(docs, raw, profile)
    }

    private fun countsEqual(counts: JObj, knowledge: JObj): Boolean {
        if (counts.keys != KnowledgeSchema.AREAS.toSet()) return false
        return KnowledgeSchema.AREAS.all { area ->
            val entries = (knowledge["${area}_entries"] as JArr).items.map { it as JObj }
            val row = counts[area] as JObj
            row.keys == KnowledgeSchema.KINDS.toSet() && KnowledgeSchema.KINDS.all { kind ->
                (row[kind] as JNum).bigInteger() == BigInteger.valueOf(entries.count { (it["kind"] as JStr).value == kind }.toLong())
            }
        }
    }
}

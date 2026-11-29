package org.nova508.ondevice.s1.explain

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.json.DecimalLexeme
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.PyText
import java.math.BigInteger

/** 앱이 소유한 명시 맵(class_index → category_id). 모델 출력에서 만들지 않는다. */
class ClassMapArg(entries: Map<Long, Long>) {
    val entries: Map<BigInteger, BigInteger> = entries.entries.associate { BigInteger.valueOf(it.key) to BigInteger.valueOf(it.value) }
    fun categoryFor(classIndex: BigInteger): BigInteger? = entries[classIndex]

    companion object {
        val E01 = ClassMapArg(mapOf(0L to 302L))
    }
}

/** 요청 검사에 쓰는 지식 묶음 사실(L `kb.manifest_sha256` · `kb.policy`). */
data class BundleFacts(val manifestSha256: String, val policy: String)

/**
 * 언어모델 b23d8dc `statement_validation.request`(:96~:192) 이식 — strict A 단계의 요청 부분(미니스펙 §8-1).
 * 순서와 코드는 원본 그대로다. stage 는 parse 오류만 `parse`, 나머지는 기본 `validation`(admit 이 `admission` 으로 바꾼다).
 */
object RequestCheck {
    val REQUEST_KEYS = setOf(
        "schema_version", "request_id", "task", "event_id", "event_snapshot_sha256", "observations", "hold",
        "context", "question", "evidence_policy", "bundle_ref", "generation_config_sha256",
    )
    val CONTEXT = setOf("substrate", "coating_product", "inspection_area", "exposure", "depth_observation", "process_stage")
    val HOLD_REASONS = setOf("blur", "occlusion", "low_light", "overexposed", "low_confidence", "stream_lost", "other", "camera_error")
    private val SHA = Regex("[a-f0-9]{64}")

    fun request(raw: ByteArray, snapshotRaw: ByteArray, requestId: String, classMap: ClassMapArg, kb: BundleFacts): JObj {
        val reqV = LJson.parse(raw)
        val snapV = LJson.parse(snapshotRaw)
        val req = LJson.keys(reqV, REQUEST_KEYS)
        val snap = LJson.keys(snapV, setOf("event_id", "observations", "hold"))
        LJson.identifier(req["request_id"])
        LJson.identifier(req["event_id"])
        if (LJson.str(req["request_id"]) != requestId || !LJson.exact(req["event_id"], snap["event_id"])) {
            fail(LCode.CROSS_REQUEST_REF, "request/event mismatch")
        }
        if (LJson.str(req["schema_version"]) != S1Versions.REQUEST || LJson.str(req["task"]) !in setOf("report", "qa")) {
            fail(LCode.UNSUPPORTED_VERSION, "S1 request version/task unsupported")
        }
        if (LJson.str(req["evidence_policy"]) != "synthetic_fixture") fail(LCode.UNSUPPORTED_VERSION, "production unsupported")
        if (LJson.str(req["event_snapshot_sha256"]) != Hex.sha256(snapshotRaw)) fail(LCode.SNAPSHOT_HASH_MISMATCH, "exact snapshot bytes required")
        if (!LJson.exact(req["observations"], snap["observations"])) fail(LCode.NUMERIC_REWRITE, "observation type/token/order changed")
        if (!LJson.exact(req["hold"], snap["hold"])) fail(LCode.HOLD_RELEASE, "original hold changed")
        val hold = LJson.keys(req["hold"], setOf("flag", "reasons"))
        if (!holdValid(hold)) fail(LCode.INPUT_INVALID, "hold format/list mismatch")
        val observations = req["observations"] as? JArr ?: fail(LCode.INPUT_INVALID, "detection array required")
        observations.items.forEachIndexed { index, d ->
            val det = LJson.keys(d, setOf("detection_index", "class_index", "category_id", "score", "bbox_xywh"))
            val ints = listOf("detection_index", "class_index", "category_id").map { det[it] }
            if (ints.any { !LJson.isInt(it) } ||
                (det["detection_index"] as JNum).bigInteger() != BigInteger.valueOf(index.toLong()) ||
                classMap.categoryFor((det["class_index"] as JNum).bigInteger()) != (det["category_id"] as JNum).bigInteger()
            ) {
                fail(LCode.CLASS_MAP_MISMATCH, "detection index/explicit map mismatch")
            }
            val box = det["bbox_xywh"]
            val numbers = if (box is JArr) listOf(det["score"]!!) + box.items else emptyList()
            if (numbers.size != 5 || numbers.any { it !is JNum }) fail(LCode.TYPE_MISMATCH, "original numeric tokens required")
            val v = numbers.map { DecimalLexeme.of((it as JNum).lexeme) }
            if (v[0] < DecimalLexeme.ZERO || v[0] > DecimalLexeme.ONE ||
                v.drop(1).minOrNull()!! < DecimalLexeme.ZERO || v.drop(3).minOrNull()!! <= DecimalLexeme.ZERO
            ) {
                fail(LCode.INPUT_INVALID, "numeric range")
            }
        }
        val context = req["context"]
        if (context !is JObj || !CONTEXT.containsAll(context.keys)) fail(LCode.UNKNOWN_FIELD, "unregistered context")
        for ((_, c) in context.members) {
            val cell = LJson.keys(c, setOf("value", "origin"))
            val value = cell["value"]
            val origin = LJson.str(cell["origin"])
            val badValue = value !is JNull && (value !is JStr || PyText.isPyBlank(value.value))
            if (badValue || origin !in setOf("human", "unknown") || (value !is JNull && origin != "human")) {
                fail(LCode.INPUT_INVALID, "model/unknown context cannot be supplied as fact")
            }
        }
        val ref = LJson.keys(req["bundle_ref"], setOf("manifest_sha256", "approval_policy_ref", "synthetic"))
        val want = J.obj("manifest_sha256" to JStr(kb.manifestSha256), "approval_policy_ref" to JStr(kb.policy), "synthetic" to JBool(true))
        if (!LJson.exact(ref, want)) fail(LCode.BUNDLE_HASH_MISMATCH, "request differs from distribution")
        val gen = LJson.str(req["generation_config_sha256"])
        if (req["question"] !is JStr || gen == null || !SHA.matches(gen)) fail(LCode.INPUT_INVALID, "question/config hash")
        return req
    }

    private fun holdValid(hold: JObj): Boolean {
        val flag = hold["flag"] as? JBool ?: return false
        val reasons = hold["reasons"] as? JArr ?: return false
        if (reasons.items.any { it !is JStr || it.value.isEmpty() }) return false
        val names = reasons.items.map { (it as JStr).value }
        if (names.toSet().size != names.size) return false
        if (!HOLD_REASONS.containsAll(names)) return false
        return flag.value == names.isNotEmpty()
    }
}

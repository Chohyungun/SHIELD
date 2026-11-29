package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.DecimalLexeme
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import java.math.BigInteger

/**
 * snapshot 파생(`l-snapshot-token-preserving-v0.1`) — 언어모델 06302aa `derive_snapshot` :255(채택 전) 이식, 미니스펙 §5-2.
 * 입력은 큐에 저장된 사건 본문의 바이트다(메모리의 검출 객체를 다시 직렬화하지 않는다). 사건 v0.2 전체 검증을
 * 대신하지 않는다 — 소비하는 투영 필드만 다시 본다. 출력은 원래 lexeme 을 보존한 compact UTF-8, 끝 LF 없음.
 */
object SnapshotDeriver {
    private const val STAGE = "snapshot"
    private val CLASS_INDEX_MAX = BigInteger.valueOf(100_000)
    private val CATEGORY_MAX = BigInteger.valueOf(Int.MAX_VALUE.toLong())

    fun derive(eventRaw: ByteArray, classMap: ClassMapArg, classMapVersion: String): ByteArray {
        val event = LJson.read(eventRaw)
        if (event !is JObj || !event.keys.containsAll(setOf("schema_version", "event_id", "model", "detections", "hold"))) {
            fail(LCode.INPUT_INVALID, "event projection fields missing", STAGE)
        }
        if (LJson.str(event["schema_version"]) != S1Versions.EVENT) fail(LCode.UNSUPPORTED_VERSION, "event v0.2 required", STAGE)
        PhoneContract.uuid(event["event_id"], STAGE)
        val model = event["model"]
        if (model !is JObj || LJson.str(model["class_map_version"]) != classMapVersion) {
            fail(LCode.INPUT_INVALID, "event class map version mismatch", STAGE)
        }
        if (classMap.entries.isEmpty()) fail(LCode.TYPE_MISMATCH, "application-owned integer class map required", STAGE)
        for ((k, v) in classMap.entries) {
            PhoneContract.integer(J.int(k), BigInteger.ZERO, CLASS_INDEX_MAX, STAGE)
            PhoneContract.integer(J.int(v), BigInteger.ZERO, CATEGORY_MAX, STAGE)
        }
        val hold = PhoneContract.closed(event["hold"], setOf("flag", "reasons"), STAGE)
        if (!holdValid(hold)) fail(LCode.INPUT_INVALID, "invalid original hold", STAGE)
        val detections = event["detections"] as? JArr ?: fail(LCode.INPUT_INVALID, "detections array required", STAGE)
        val observations = ArrayList<JsonValue>()
        detections.items.forEachIndexed { i, d ->
            val det = PhoneContract.closed(d, setOf("class_index", "category_id", "score", "bbox_xywh"), STAGE)
            val ci = PhoneContract.integer(det["class_index"], BigInteger.ZERO, CLASS_INDEX_MAX, STAGE)
            val cat = PhoneContract.integer(det["category_id"], BigInteger.ZERO, CATEGORY_MAX, STAGE)
            if (classMap.categoryFor(ci) != cat) fail(LCode.INPUT_INVALID, "detection/class map mismatch", STAGE)
            val box = det["bbox_xywh"]
            if (box !is JArr || box.items.size != 4) fail(LCode.TYPE_MISMATCH, "bbox must have four numeric tokens", STAGE)
            val score = PhoneContract.decimal(det["score"], STAGE)
            val coords = box.items.map { PhoneContract.decimal(it, STAGE) }
            if (score < DecimalLexeme.ZERO || score > DecimalLexeme.ONE ||
                minOf(coords[0], coords[1]) < DecimalLexeme.MINUS_HALF || minOf(coords[2], coords[3]) <= DecimalLexeme.ZERO
            ) {
                fail(LCode.INPUT_INVALID, "event projection numeric range", STAGE)
            }
            observations.add(J.obj(listOf("detection_index" to J.int(i.toLong())) + det.members))
        }
        return PhoneContract.canonicalBytes(
            J.obj("event_id" to event["event_id"]!!, "observations" to JArr(observations), "hold" to hold),
        )
    }

    private fun holdValid(hold: JObj): Boolean {
        val flag = hold["flag"] as? JBool ?: return false
        val reasons = hold["reasons"] as? JArr ?: return false
        if (reasons.items.any { it !is JStr || it.value !in RequestCheck.HOLD_REASONS }) return false
        val names = reasons.items.map { (it as JStr).value }
        if (names.size != names.toSet().size) return false
        return flag.value == names.isNotEmpty()
    }
}

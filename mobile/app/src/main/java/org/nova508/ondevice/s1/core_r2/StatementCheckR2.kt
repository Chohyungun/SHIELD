package org.nova508.ondevice.s1.core_r2

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.explain.Uuid5
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import java.math.BigInteger

/**
 * 검사 본문의 관찰점: 0~3 은 네 검사(json · schema · references · semantic_support)가 시작되는 자리, 4 는 네 검사가 끝난 직후다.
 * 장애 주입 시험만 쓴다. 기본은 없음(null).
 */
fun interface ValidationProbe {
    fun at(phase: Int)
}

/**
 * 코어 r2 `statement_validation_r2.validate` · `strings` 이식. 네 검사와 draft 구성은 앞 판과 같고 raw 읽기만
 * [LJsonR2.parse] 로 바뀐다. 앞 판 본문([org.nova508.ondevice.s1.explain.StatementCheck])을 부르지 않는다.
 */
object StatementCheckR2 {
    val SECTIONS = setOf("observations", "causes", "checks", "actions")
    private val ASSERTIONS = setOf("observation", "candidate", "check", "abstention")
    private val STATEMENT_KEYS = setOf("section", "assertion", "text", "detection_handles", "evidence_handles", "limitation_codes")
    private val LISTS = listOf("detection_handles", "evidence_handles", "limitation_codes")
    private val CATEGORY_302 = BigInteger.valueOf(302)

    /** `strings(values)`: 문자열 목록이 아니면 TYPE_MISMATCH, 중복이면 UNKNOWN_ID. */
    fun strings(v: JsonValue?): List<String> {
        if (v !is JArr || v.items.any { it !is JStr }) fail(LCode.TYPE_MISMATCH, "string list required")
        val values = v.items.map { (it as JStr).value }
        if (values.toSet().size != values.size) fail(LCode.UNKNOWN_ID, "duplicate reference/limitation")
        return values
    }

    private fun s(o: JObj, k: String) = (o[k] as JStr).value

    /** L `encoded`(json.dumps sort_keys · ensure_ascii=False · compact): Python 객체 직렬화라 정수는 값으로 쓴다. */
    fun encoded(v: JsonValue): ByteArray = CanonicalWriter.bytes(v, CanonicalWriter.Numbers.PY_INT)

    fun validate(
        raw: ByteArray,
        req: JObj,
        retrieval: JObj,
        catalog: List<JObj>,
        support: Set<SupportBinding>,
        trace: MutableMap<String, String> = LinkedHashMap(),
        probe: ValidationProbe? = null,
    ): JObj {
        trace["json"] = "failed"; trace["schema"] = "not_run"; trace["references"] = "not_run"; trace["semantic_support"] = "not_run"
        probe?.at(0)
        val obj = LJsonR2.parse(raw)
        trace["json"] = "passed"; trace["schema"] = "failed"
        probe?.at(1)
        val root = LJson.keys(obj, setOf("statements"))
        val statements = root["statements"]
        if (statements !is JArr || statements.items.isEmpty()) fail(LCode.TYPE_MISMATCH, "statement list required")
        val observations = (req["observations"] as JArr).items.map { it as JObj }
        val detections = LinkedHashMap<String, JObj>()
        observations.forEachIndexed { i, d -> detections["d$i"] = J.obj("event_id" to req["event_id"]!!, "detection_index" to d["detection_index"]!!) }
        val evidence = LinkedHashMap<String, JObj>()
        (retrieval["items"] as JArr).items.forEach { e -> evidence[s(e as JObj, "handle")] = e }

        // C2: 모든 문장의 형식
        for (st in statements.items) {
            val o = LJson.keys(st, STATEMENT_KEYS)
            if (listOf("section", "assertion", "text").any { o[it] !is JStr } || s(o, "section") !in SECTIONS || s(o, "assertion") !in ASSERTIONS) {
                fail(LCode.TYPE_MISMATCH, "statement strings/registered enums required")
            }
            LISTS.forEach { strings(o[it]) }
        }
        trace["schema"] = "passed"; trace["references"] = "failed"
        probe?.at(2)
        // C3: 모든 문장의 참조 존재
        for (st in statements.items) {
            st as JObj
            if (!detections.keys.containsAll(strings(st["detection_handles"]))) fail(LCode.NEW_DEFECT, "unknown detection/other request")
            if (!evidence.keys.containsAll(strings(st["evidence_handles"]))) fail(LCode.UNKNOWN_ID, "evidence not retrieved")
        }
        trace["references"] = "passed"; trace["semantic_support"] = "failed"
        probe?.at(3)

        // C4: 문장마다 의미 지지
        val out = ArrayList<JsonValue>()
        val sections = HashSet<String>()
        val coverage = HashSet<String>()
        val seen = HashSet<String>()
        val context = req["context"] as JObj
        val holdFlag = ((req["hold"] as JObj)["flag"] as org.nova508.ondevice.s1.json.JBool).value
        statements.items.forEachIndexed { index, st ->
            val statement = LJson.keys(st, STATEMENT_KEYS)
            if (listOf("section", "assertion", "text").any { statement[it] !is JStr }) fail(LCode.TYPE_MISMATCH, "statement strings required")
            val c = catalog.firstOrNull { cat -> listOf("section", "assertion", "text").all { k -> LJson.exact(statement[k], cat[k]) } }
                ?: fail(if (PyText.containsPyDigit(s(statement, "text"))) LCode.NUMERIC_REWRITE else LCode.SUPPORT_UNVERIFIED, "unregistered statement")
            val dh = strings(statement["detection_handles"])
            val eh = strings(statement["evidence_handles"])
            val limits = strings(statement["limitation_codes"])
            if (limits.toSet() != (c["limitations"] as JArr).items.map { (it as JStr).value }.toSet()) {
                fail(LCode.SUPPORT_UNVERIFIED, "required limitation missing/unregistered")
            }
            if (!detections.keys.containsAll(dh)) fail(LCode.NEW_DEFECT, "unknown detection/other request")
            if (!evidence.keys.containsAll(eh)) fail(LCode.UNKNOWN_ID, "evidence not retrieved")
            val sortedCopy = JObj(statement.members.map { (k, v) ->
                if (k in LISTS) k to JArr(strings(v).sortedWith(PyText.CODE_POINT_ORDER).map { JStr(it) }) else k to v
            })
            if (!seen.add(Hex.sha256(encoded(sortedCopy)))) fail(LCode.UNKNOWN_ID, "duplicate statement")
            val section = s(c, "section")
            val assertion = s(c, "assertion")
            val role = s(c, "role")
            if (assertion == "candidate" && holdFlag) fail(LCode.HOLD_RELEASE, "candidate while held")
            if (section == "causes" && assertion != "abstention" && observations.any { (it["category_id"] as JNum).bigInteger() == CATEGORY_302 }) {
                fail(LCode.MISSING_EVIDENCE, "no scratch direct cause evidence")
            }
            when (role) {
                "snapshot" -> {
                    if (detections.isEmpty() || dh.toSet() != detections.keys || eh.isNotEmpty()) fail(LCode.MISSING_DETECTION, "all original observations required")
                    coverage.addAll(dh)
                }
                "empty" -> if (detections.isNotEmpty() || dh.isNotEmpty() || eh.isNotEmpty()) fail(LCode.NEW_DEFECT, "no-detection condition mismatch")
                "missing_context" -> if (eh.isNotEmpty() || RequestCheckR2.CONTEXT.all { k -> ((context[k] as? JObj)?.get("value") ?: JNull) !is JNull }) {
                    fail(LCode.SUPPORT_UNVERIFIED, "an actually missing condition is required")
                }
                "abstention" -> if (eh.isNotEmpty()) fail(LCode.SUPPORT_UNVERIFIED, "abstention cannot carry evidence")
                "confirm_context" -> if (eh.isNotEmpty() || context.members.none { (_, v) -> (v as JObj)["value"] !is JNull }) {
                    fail(LCode.SUPPORT_UNVERIFIED, "confirmation only for actually entered conditions")
                }
                "grounded", "scope_question" -> {
                    if (eh.isEmpty()) fail(LCode.MISSING_EVIDENCE, "per-statement evidence required")
                    for (handle in eh) {
                        val e = evidence.getValue(handle)
                        if (role == "scope_question") {
                            if (s(e, "applicability") != "unknown") fail(LCode.UNKNOWN_APPLICABILITY, "only unknown-condition questions")
                        } else {
                            if (s(e, "applicability") != "matched") fail(LCode.UNKNOWN_APPLICABILITY, "body requires matched")
                            val relations = (c["relations"] as JArr).items.map { (it as JStr).value }
                            if (s(e, "kind") != s(c, "kind") || s(e, "relation") !in relations) fail(LCode.WRONG_KIND, "kind/relation repurposed")
                            val binding = SupportBinding(
                                Hex.sha256(s(c, "text").toByteArray(Charsets.UTF_8)), s(e, "entry_id"), s(e, "entry_sha256"), section, assertion,
                            )
                            if (binding !in support) fail(LCode.SUPPORT_UNVERIFIED, "ID existence is not statement support")
                        }
                    }
                }
                else -> fail(LCode.SUPPORT_UNVERIFIED, "unregistered statement role")
            }
            if (role != "snapshot") {
                val domain = eh.map { evidence.getValue(it) }.filter { s(it, "area") == "domain" }
                if (domain.isNotEmpty()) {
                    val categories = domain.map { (it["category_id"] as JNum).bigInteger() }.toSet()
                    val referenced = dh.map { h ->
                        val idx = (detections.getValue(h)["detection_index"] as JNum).bigInteger().toInt()
                        (observations[idx]["category_id"] as JNum).bigInteger()
                    }.toSet()
                    if (dh.isEmpty() || categories != referenced) fail(LCode.DETECTION_CATEGORY_MISMATCH, "per-statement detection/domain category mismatch")
                } else if (dh.isNotEmpty()) {
                    fail(LCode.DETECTION_CATEGORY_MISMATCH, "this role does not allow detection links")
                }
            }
            sections.add(section)
            out.add(
                J.obj(
                    "statement_id" to JStr(Uuid5.statementId(s(req, "request_id"), index)),
                    "section" to JStr(section),
                    "assertion" to JStr(assertion),
                    "text" to c["text"]!!,
                    "detection_refs" to JArr(dh.map { detections.getValue(it) }),
                    "evidence_refs" to JArr(eh.map { h ->
                        val e = evidence.getValue(h)
                        J.obj(listOf("entry_id", "entry_sha256", "kind", "relation").map { it to e[it]!! })
                    }),
                    "limitations" to JArr(limits.map { JStr(it) }),
                ),
            )
        }
        if (sections != SECTIONS || coverage != detections.keys) fail(LCode.REQUIRED_ABSTENTION_MISSING, "four sections/observation coverage required")
        trace["semantic_support"] = "passed"
        probe?.at(4)
        return J.obj(
            "schema_version" to JStr(S1Versions.DRAFT),
            "request_id" to req["request_id"]!!,
            "event_id" to req["event_id"]!!,
            "event_snapshot_sha256" to req["event_snapshot_sha256"]!!,
            "retrieval_result_sha256" to JStr(Hex.sha256(encoded(retrieval))),
            "status" to JStr("draft"),
            "statements" to JArr(out),
        )
    }
}

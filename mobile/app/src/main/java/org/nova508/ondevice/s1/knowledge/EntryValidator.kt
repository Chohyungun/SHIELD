package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue

/**
 * D `entry_hash` :52 · `unique` :85 · `dependency_order` :94 · `validate_entries` :196 이식.
 * 전역 손상은 예외(`K_*`), 보통의 부적격은 항목별 사유 목록으로 돌려준다(D 와 같음).
 */
object EntryValidator {
    const val MAX_ENTRIES = 4096
    const val MAX_DEPENDENCIES = 16384
    const val MAX_DEPENDENCY_DEPTH = 128

    class Result(val entries: LinkedHashMap<String, JObj>, val approvals: LinkedHashMap<String, JObj>, val excluded: LinkedHashMap<String, MutableList<String>>)

    fun entryHash(entry: JObj, profile: KnowledgeProfile = KnowledgeProfile.LEGACY): String =
        Hex.sha256(BundleReader.canonical(JObj(entry.members.filter { it.first != "entry_sha256" }), profile))

    /** Python dict 키 동치: 문자열은 글자, 정수는 값. (pydantic 이 타입을 이미 확인했다.) */
    private fun pyKey(v: JsonValue?): String = when (v) {
        is JStr -> "s:" + v.value
        is JNum -> "n:" + (if (v.isInt) v.bigInteger().toString() else v.lexeme)
        is JBool -> "n:" + (if (v.value) "1" else "0")
        else -> "o:" + v.toString()
    }

    /** `unique(rows, key)`: 같은 키가 다시 나오면 `K_DUPLICATE`. 첫 등장 순서를 지킨다. */
    fun unique(rows: List<JObj>, key: String): LinkedHashMap<String, JObj> {
        val seen = HashSet<String>()
        val out = LinkedHashMap<String, JObj>()
        for (r in rows) {
            val k = pyKey(r[key])
            if (!seen.add(k)) kfail("K_DUPLICATE", "$key: ${r[key]}")
            out[(r[key] as? JStr)?.value ?: k] = r
        }
        return out
    }

    private fun deps(e: JObj): List<JObj> = (e["dependencies"] as JArr).items.map { it as JObj }
    private fun depId(d: JObj) = (d["entry_id"] as JStr).value

    /** 의존 먼저 순서(Kahn, 넣은 순서 유지). 크기 · 깊이 한도는 `K_DEPENDENCY_LIMIT`, 순환은 `K_DEPENDENCY_CYCLE`. */
    fun dependencyOrder(entries: LinkedHashMap<String, JObj>): List<String> {
        if (entries.size > MAX_ENTRIES || entries.values.sumOf { deps(it).size.toLong() } > MAX_DEPENDENCIES) {
            kfail("K_DEPENDENCY_LIMIT", "entry/edge budget exceeded")
        }
        val dependents = LinkedHashMap<String, MutableList<String>>()
        entries.keys.forEach { dependents[it] = ArrayList() }
        val remaining = LinkedHashMap<String, Int>()
        val depth = HashMap<String, Int>()
        entries.keys.forEach { depth[it] = 1 }
        for ((eid, e) in entries) {
            val ds = deps(e).map(::depId).filter { it in entries }
            remaining[eid] = ds.size
            for (target in ds) dependents.getValue(target).add(eid)
        }
        val queue = ArrayDeque(remaining.filter { it.value == 0 }.keys)
        val order = ArrayList<String>()
        while (queue.isNotEmpty()) {
            val eid = queue.removeFirst()
            if (depth.getValue(eid) > MAX_DEPENDENCY_DEPTH) kfail("K_DEPENDENCY_LIMIT", "dependency path exceeds 128 entries")
            order.add(eid)
            for (child in dependents.getValue(eid)) {
                depth[child] = maxOf(depth.getValue(child), depth.getValue(eid) + 1)
                remaining[child] = remaining.getValue(child) - 1
                if (remaining.getValue(child) == 0) queue.addLast(child)
            }
        }
        if (order.size != entries.size) kfail("K_DEPENDENCY_CYCLE", "cyclic dependencies")
        return order
    }

    private fun s(o: JObj, k: String) = (o[k] as JStr).value
    private fun obj(o: JObj, k: String) = o[k] as JObj
    private fun list(o: JObj, k: String) = (o[k] as JArr).items.map { it as JObj }
    private fun truthy(v: JsonValue?) = when (v) {
        null, is JNull -> false
        is JBool -> v.value
        is JStr -> v.value.isNotEmpty()
        else -> true
    }

    /** Python `==`(dict 는 키 순서 무시, 정수는 값). */
    fun pyEqual(a: JsonValue?, b: JsonValue?): Boolean = when {
        a is JObj && b is JObj -> a.keys == b.keys && a.keys.all { pyEqual(a[it], b[it]) }
        a is JArr && b is JArr -> a.items.size == b.items.size && a.items.indices.all { pyEqual(a.items[it], b.items[it]) }
        a is JNum && b is JNum && a.isInt && b.isInt -> a.bigInteger() == b.bigInteger()
        a is JStr && b is JStr -> a.value == b.value
        a is JBool && b is JBool -> a.value == b.value
        a is JNull && b is JNull -> true
        else -> false
    }

    fun validate(b: BundleDocuments): Result {
        val m = b.docs.getValue("manifest.json")
        val k = b.docs.getValue("knowledge.json")
        val entries = unique(KnowledgeSchema.AREAS.flatMap { list(k, "${it}_entries") }, "entry_id")
        val sources = unique(list(b.docs.getValue("sources.json"), "sources"), "source_id")
        val evidence = unique(list(b.docs.getValue("evidence.json"), "evidence"), "chunk_id")
        val rights = unique(list(b.docs.getValue("rights.json"), "rights"), "rights_id")
        val approvals = unique(list(b.docs.getValue("approvals.json"), "approvals"), "entry_id")
        val cm = obj(m, "class_map")
        val cats = (cm["registered_category_ids"] as JArr).items.map { (it as JNum).bigInteger() }
        if (cats.toSet().size != cats.size || cats.isEmpty()) kfail("K_CLASS_MAP", "registered category IDs must be unique and nonempty")
        val index = list(cm, "index_to_category")
        unique(index, "class_index")
        if (index.any { (it["category_id"] as JNum).bigInteger() !in cats }) kfail("K_CLASS_MAP", "unregistered category in index map")
        if (s(cm, "name") == "e01-scratch-nc1-v1" &&
            !pyEqual(cm["index_to_category"], J.arr(listOf(J.obj("class_index" to J.int(0), "category_id" to J.int(302)))))
        ) {
            kfail("K_CLASS_MAP", "E01 is index 0 -> category 302")
        }
        val files = obj(m, "files")
        val bindings = J.obj(listOf("sources", "evidence", "rights").map { n -> "${n}_sha256" to obj(files, "$n.json")["file_sha256"]!! })
        for (ev in evidence.values) {
            if (s(ev, "source_id") !in sources ||
                Hex.sha256(s(ev, "quote").toByteArray(Charsets.UTF_8)) != s(ev, "quote_sha256")
            ) {
                kfail("K_EVIDENCE", "source/quote mismatch: ${s(ev, "chunk_id")}")
            }
            b.profile.checkedTime(s(obj(ev, "validation"), "checked_at"))
        }
        for (r in rights.values) {
            if (s(r, "source_id") !in sources) kfail("K_RIGHTS", "unknown rights source")
            b.profile.checkedTime(s(r, "reviewed_at"))
        }
        for (a in approvals.values) {
            if (s(a, "entry_id") !in entries || !pyEqual(a["bindings"], bindings)) {
                kfail("K_APPROVAL_BINDING", "approval entry or bound sidecar differs")
            }
            if (s(a, "entry_sha256") != s(entries.getValue(s(a, "entry_id")), "entry_sha256")) {
                kfail("K_APPROVAL_BINDING", "approval binds a different entry hash")
            }
            (a["decided_at"] as? JStr)?.let { b.profile.checkedTime(it.value) }
        }
        val excluded = LinkedHashMap<String, MutableList<String>>()
        val inputs = obj(m, "inputs")
        for ((eid, e) in entries) {
            if (s(e, "entry_sha256") != entryHash(e, b.profile)) kfail("K_ENTRY_HASH", eid)
            val category = e["category_id"]
            if (category != null && category !is JNull && (category as JNum).bigInteger() !in cats) kfail("K_CLASS_MAP", "unregistered category: $eid")
            val constraints = obj(obj(e, "scope"), "constraints")
            if (constraints.members.any { it.second is JNull }) kfail("K_SCHEMA", "scope constraint cannot be null; omit it")
            val p = obj(e, "provenance")
            if (s(p, "original_file_sha256") != s(inputs, "original") || s(p, "ai_review_file_sha256") != s(inputs, "ai_review")) {
                kfail("K_INPUT_HASH", eid)
            }
            val src = sources[s(obj(e, "source"), "source_id")]
            val ev = evidence[s(e, "chunk_id")]
            val r = rights[s(e, "rights_id")]
            if (src == null || ev == null || r == null) kfail("K_EVIDENCE", "missing source/evidence/rights: $eid")
            val want = J.obj(
                listOf("source_id", "pdf_page", "printed_page", "section", "quote_sha256").map { it to ev[it]!! } +
                    ("pdf_sha256" to src["pdf_sha256"]!!),
            )
            if (!pyEqual(e["source"], want) || s(r, "source_id") != s(src, "source_id")) {
                kfail("K_EVIDENCE", "source/page/quote/rights mismatch: $eid")
            }
            val a = approvals[eid]
            val why = ArrayList<String>()
            if (a == null || s(a, "decision") != "approve") {
                why.add("K_NOT_APPROVED")
            } else if (s(a, "actor_type") != "human" || !listOf("approver", "role", "decided_at").all { truthy(a[it]) }) {
                why.add("K_NOT_HUMAN")
            } else if (s(a, "unresolved") != "none" || !listOf("semantic_review", "scope_review", "class_review").all { truthy(a[it]) }) {
                why.add("K_REVIEW_PENDING")
            } else if (constraints.size == 0 && !truthy(a["general_scope_approved"])) {
                why.add("K_SCOPE_APPROVAL")
            }
            if (s(obj(ev, "validation"), "result") != "pass") why.add("K_EXCERPT_PENDING")
            val purposes = (r["allowed_purposes"] as JArr).items.map { (it as JStr).value }
            val audience = (r["audience"] as JArr).items.map { (it as JStr).value }
            if (s(r, "status") != "allowed" || !truthy(r["conditions_satisfied"]) ||
                s(m, "purpose") !in purposes || s(m, "audience") !in audience
            ) {
                why.add("K_RIGHTS_DENIED")
            }
            if (why.isNotEmpty()) excluded[eid] = why
        }
        val order = dependencyOrder(entries)
        for ((eid, e) in entries) {
            unique(deps(e), "entry_id")
            for (dep in deps(e)) {
                val target = entries[depId(dep)]
                if (target == null) {
                    excluded.getOrPut(eid) { ArrayList() }.add("K_DEPENDENCY_MISSING")
                    continue
                }
                if (s(target, "entry_sha256") != s(dep, "entry_sha256")) kfail("K_DEPENDENCY_HASH", eid)
            }
        }
        for (eid in order) {
            if (eid !in excluded && deps(entries.getValue(eid)).any { depId(it) in excluded }) {
                excluded[eid] = mutableListOf("K_DEPENDENCY_UNAPPROVED")
            }
        }
        return Result(entries, approvals, excluded)
    }
}

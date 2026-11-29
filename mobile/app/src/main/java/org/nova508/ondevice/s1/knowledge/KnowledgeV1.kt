package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import org.nova508.ondevice.s1.json.UnicodeScalars

/** D `SelectedEntry`(knowledge_v1.py :27). payload · approval 은 검증된 JSON 트리 그대로(읽기 전용으로 다룬다). */
class SelectedEntry(
    val area: String,
    val payload: JObj,
    val approval: JObj,
    val knowledgeVersion: String,
    val approvalPolicyRef: String,
    val manifestSha256: String,
    val synthetic: Boolean,
) {
    val entryId: String get() = (payload["entry_id"] as JStr).value
    val entrySha256: String get() = (payload["entry_sha256"] as JStr).value
}

/** D `Selection`(:38). scope_issues 는 비적격 항목 ID → 사유 목록(이행 의존 포함, 정렬됨). */
class Selection(
    val eligible: List<SelectedEntry>,
    val unknownScope: List<SelectedEntry>,
    val outsideScope: List<SelectedEntry>,
    val context: JObj,
    val knowledgeVersion: String,
    val manifestSha256: String,
    val scopeIssues: LinkedHashMap<String, List<JObj>>,
)

/**
 * D `KnowledgeV1`(:51) 과 `load_knowledge_v1`(:158). 적재는 `read_bundle` → `validate_entries` → 부적격이 하나라도 있으면
 * `K_INELIGIBLE_BUNDLE`. 항목 순서는 영역(domain · common · extension) 순, 그 안에서 entry_id(code point) 순.
 */
class KnowledgeV1 private constructor(
    val entries: List<SelectedEntry>,
    val manifest: JObj,
    val manifestSha256: String,
    val profile: KnowledgeProfile,
) {
    /** `category_for_index`(:57): 정수(불 아님)만, 등록된 행만. 그 밖은 `K_QUERY`. */
    fun categoryForIndex(index: JsonValue?): JNum {
        if (index !is JNum || !index.isInt) kfail("K_QUERY", "class index must be an integer")
        for (row in (manifest["class_map"] as JObj)["index_to_category"].let { (it as JArr).items }) {
            row as JObj
            if ((row["class_index"] as JNum).bigInteger() == index.bigInteger()) return row["category_id"] as JNum
        }
        kfail("K_QUERY", "unregistered model class index")
    }

    fun selectDomain(categoryId: JsonValue?, kind: JsonValue?, context: JsonValue?): Selection {
        val registered = ((manifest["class_map"] as JObj)["registered_category_ids"] as JArr).items.map { (it as JNum).bigInteger() }
        if (categoryId !is JNum || !categoryId.isInt || categoryId.bigInteger() !in registered) {
            kfail("K_QUERY", "category ID required; model index is not a category")
        }
        return select("domain", listOf(categoryId), kind, context, true)
    }

    fun selectCommon(conceptIds: JsonValue?, kind: JsonValue?, context: JsonValue?): Selection {
        if (conceptIds !is JArr) kfail("K_QUERY", "explicit concept ID list required")
        return select("common", conceptIds.items, kind, context, true)
    }

    fun selectExtension(conceptIds: JsonValue?, kind: JsonValue?, context: JsonValue?, explicitlyEnabled: JsonValue?): Selection {
        if (explicitlyEnabled !is JBool || conceptIds !is JArr) kfail("K_QUERY", "explicit extension switch and concept ID list required")
        return select("extension", conceptIds.items, kind, context, explicitlyEnabled.value)
    }

    /** `_select`(:65~:137). 상태는 의존 순서로 계산하고(밖 > 미상 > 적격 상속), 묶음은 적재 순서로 채운다. */
    private fun select(area: String, ids: List<JsonValue>, kind: JsonValue?, context: JsonValue?, enabled: Boolean): Selection {
        if (kind !is JStr || kind.value !in KnowledgeSchema.KINDS || context !is JObj) {
            kfail("K_QUERY", "kind and explicit context are required")
        }
        if (context.members.any { (_, v) -> v !is JStr || PyText.isPyBlank(v.value) }) {
            kfail("K_QUERY", "context values must be nonempty exact strings")
        }
        if (profile == KnowledgeProfile.LOADER_V2) {
            for ((key, value) in context.members) {
                if (UnicodeScalars.hasLoneSurrogate(key)) kfail("K_QUERY", "lone surrogate in context key")
                if (UnicodeScalars.hasLoneSurrogate((value as JStr).value)) kfail("K_QUERY", "lone surrogate in context value")
            }
        }
        val byId = LinkedHashMap<String, SelectedEntry>()
        entries.forEach { byId[it.entryId] = it }
        val states = HashMap<String, String>()
        val ownIssues = HashMap<String, List<JObj>>()
        for (eid in EntryValidator.dependencyOrder(LinkedHashMap(byId.mapValues { it.value.payload }))) {
            val e = byId.getValue(eid)
            val issues = ArrayList<JObj>()
            if (e.area == "extension" && !(area == "extension" && enabled)) {
                issues.add(J.obj("entry_id" to JStr(eid), "condition" to JNull, "reason" to JStr("extension_disabled")))
            }
            val constraints = ((e.payload["scope"] as JObj)["constraints"] as JObj)
            for ((k, accepted) in constraints.members) {
                val values = (accepted as JArr).items.map { (it as JStr).value }
                val actual = context[k]
                if (actual == null || (actual as JStr).value !in values) {
                    issues.add(
                        J.obj(
                            "entry_id" to JStr(eid), "condition" to JStr(k),
                            "reason" to JStr(if (actual == null) "missing" else "mismatch"),
                            "accepted" to JArr(accepted.items), "actual" to (actual ?: JNull),
                        ),
                    )
                }
            }
            ownIssues[eid] = issues
            val values = issues.map { if ((it["reason"] as JStr).value == "mismatch") "outside_scope" else "unknown_scope" } +
                deps(e.payload).map { states.getValue(it) }
            states[eid] = when {
                "outside_scope" in values -> "outside_scope"
                "unknown_scope" in values -> "unknown_scope"
                else -> "eligible"
            }
        }
        val groups = linkedMapOf<String, MutableList<SelectedEntry>>(
            "eligible" to ArrayList(), "unknown_scope" to ArrayList(), "outside_scope" to ArrayList(),
        )
        val scopeIssues = LinkedHashMap<String, List<JObj>>()
        val key = if (area == "domain") "category_id" else "concept_id"
        if (enabled) {
            for (e in entries) {
                if (e.area == area && ids.any { EntryValidator.pyEqual(e.payload[key], it) } && (e.payload["kind"] as JStr).value == kind.value) {
                    val eid = e.entryId
                    val state = states.getValue(eid)
                    groups.getValue(state).add(e)
                    if (state != "eligible") {
                        val seen = HashSet<String>()
                        val pending = ArrayList<String>().apply { add(eid) }
                        val issues = ArrayList<JObj>()
                        while (pending.isNotEmpty()) {
                            val target = pending.removeAt(pending.size - 1)
                            if (!seen.add(target)) continue
                            issues.addAll(ownIssues.getValue(target))
                            pending.addAll(deps(byId.getValue(target).payload))
                        }
                        scopeIssues[eid] = issues.sortedWith(ISSUE_ORDER)
                    }
                }
            }
        }
        return Selection(
            groups.getValue("eligible"), groups.getValue("unknown_scope"), groups.getValue("outside_scope"), context,
            (manifest["knowledge_version"] as JStr).value, manifestSha256, scopeIssues,
        )
    }

    private fun deps(payload: JObj) = (payload["dependencies"] as JArr).items.map { ((it as JObj)["entry_id"] as JStr).value }

    /** D 적재 대조 기대의 `dependency_order`: 적재된 항목 순서로 다시 구한 의존 먼저 순서. */
    fun dependencyOrder(): List<String> =
        EntryValidator.dependencyOrder(LinkedHashMap(entries.associate { it.entryId to it.payload }))

    companion object {
        /** `(entry_id, condition or "", reason)` — Python 문자열 비교(code point). */
        private val ISSUE_ORDER = Comparator<JObj> { a, b ->
            fun parts(o: JObj) = listOf((o["entry_id"] as JStr).value, (o["condition"] as? JStr)?.value ?: "", (o["reason"] as JStr).value)
            val pa = parts(a)
            val pb = parts(b)
            pa.indices.map { PyText.compareCodePoints(pa[it], pb[it]) }.firstOrNull { it != 0 } ?: 0
        }

        fun load(source: BundleSource, pins: BundlePins): KnowledgeV1 = loadProfile(source, pins, KnowledgeProfile.LEGACY)

        /** 새 의미 계약을 명시적으로 선택한다. 실패 시 이전 profile 재시도는 없다. */
        fun loadV2(source: BundleSource, pins: BundlePins): KnowledgeV1 = loadProfile(source, pins, KnowledgeProfile.LOADER_V2)

        private fun loadProfile(source: BundleSource, pins: BundlePins, profile: KnowledgeProfile): KnowledgeV1 {
            val docs = BundleReader.read(source, pins, profile)
            val result = EntryValidator.validate(docs)
            if (result.excluded.isNotEmpty()) {
                throw KnowledgeError("K_INELIGIBLE_BUNDLE", result.excluded.toString(),
                    result.excluded.mapValues { (_, why) -> why.toList() })
            }
            val manifest = docs.docs.getValue("manifest.json")
            val knowledge = docs.docs.getValue("knowledge.json")
            val version = (knowledge["knowledge_version"] as JStr).value
            val synthetic = (manifest["synthetic"] as JBool).value
            val entries = KnowledgeSchema.AREAS.flatMap { area ->
                (knowledge["${area}_entries"] as org.nova508.ondevice.s1.json.JArr).items.map { it as JObj }
                    .sortedWith { a, b -> PyText.compareCodePoints((a["entry_id"] as JStr).value, (b["entry_id"] as JStr).value) }
                    .map { e ->
                        val id = (e["entry_id"] as JStr).value
                        SelectedEntry(area, e, result.approvals.getValue(id), version, pins.approvalPolicyRef!!, pins.expectedManifestSha256!!, synthetic)
                    }
            }
            return KnowledgeV1(entries, manifest, pins.expectedManifestSha256!!, profile)
        }
    }
}

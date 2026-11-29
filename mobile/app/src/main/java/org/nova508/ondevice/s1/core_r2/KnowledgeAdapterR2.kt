package org.nova508.ondevice.s1.core_r2

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.BundleFacts
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.DecimalLexeme
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import org.nova508.ondevice.s1.json.StrictJsonReader
import org.nova508.ondevice.s1.knowledge.EntryValidator
import org.nova508.ondevice.s1.knowledge.KnowledgeError
import org.nova508.ondevice.s1.knowledge.KnowledgeProfile
import org.nova508.ondevice.s1.knowledge.KnowledgeV1
import org.nova508.ondevice.s1.knowledge.Selection
import java.math.BigInteger

/**
 * 코어 r2 `knowledge_adapter_r2.KnowledgeAdapter` 이식: `from_validated` · `retrieve`.
 * 앞 판과 다른 점은 둘이다 — 로더 v2 로 읽은 [KnowledgeV1] 과 검증된 [LoaderIdentityR2] 만 받고,
 * 조회 설정의 `scope_authority` 를 상수가 아니라 신뢰한 로더 pin 에서 유도한다. Selection 내용 · 조회 순서는 같다.
 * 앞 판 본문([org.nova508.ondevice.s1.explain.KnowledgeAdapterPort])을 부르지 않는다.
 */
class KnowledgeAdapterR2 private constructor(
    val manifestSha256: String,
    val policy: String,
    val knowledgeVersion: String,
    /** `encoded(rows)` — 검사를 통과한 항목 행의 L canonical 바이트. [retrieve] 는 이 바이트를 다시 읽어 쓴다. */
    val entriesJson: ByteArray,
    val classMapJson: ByteArray,
    private val validatedPort: KnowledgeV1,
    /** 신뢰한 로더 pin 에서 유도한 출처 문자열([LoaderIdentityR2.scopeAuthority]). 앱 입력이 고르지 못한다. */
    val scopeAuthority: String,
) {
    val facts: BundleFacts get() = BundleFacts(manifestSha256, policy)

    /** analyze 의 `{r["class_index"]: r["category_id"] for r in json.loads(kb.class_map_json)["index_to_category"]}`. */
    fun classMap(): ClassMapArg {
        val rows = ((StrictJsonReader.read(classMapJson) as JObj)["index_to_category"] as JArr).items.map { it as JObj }
        val m = LinkedHashMap<Long, Long>()
        for (r in rows) m[(r["class_index"] as JNum).bigInteger().toLong()] = (r["category_id"] as JNum).bigInteger().toLong()
        return ClassMapArg(m)
    }

    fun retrieve(
        requestId: String,
        categoryIds: Collection<BigInteger>,
        context: JObj,
        commonConcepts: List<String> = listOf("GEN"),
        query: String = "",
    ): JObj {
        val rows = (StrictJsonReader.read(entriesJson) as JArr).items.map { it as JObj }
        val byId = LinkedHashMap<String, JObj>()
        for (r in rows) byId[((r["payload"] as JObj)["entry_id"] as JStr).value] = r
        val ctx = JObj(context.members.filter { (k, _) -> k in SCOPE_KEYS })
        val categories = categoryIds.toSortedSet().toList()
        val concepts = commonConcepts.toSortedSet(PyText.CODE_POINT_ORDER).toList()
        val states = HashMap<String, String>()
        val issues = HashMap<String, JArr>()
        var selections = 0
        try {
            for (kind in KINDS.sortedWith(PyText.CODE_POINT_ORDER)) {
                val selected = ArrayList<Selection>()
                for (category in categories) selected.add(validatedPort.selectDomain(J.int(category), JStr(kind), ctx))
                selected.add(validatedPort.selectCommon(JArr(concepts.map { JStr(it) }), JStr(kind), ctx))
                for (selection in selected) {
                    selections++
                    if (selection.manifestSha256 != manifestSha256 || selection.knowledgeVersion != knowledgeVersion ||
                        !EntryValidator.pyEqual(selection.context, ctx)
                    ) {
                        fail(LCode.BUNDLE_HASH_MISMATCH, "Selection version/context mismatch")
                    }
                    for ((bucket, list) in listOf(
                        "eligible" to selection.eligible, "unknown_scope" to selection.unknownScope, "outside_scope" to selection.outsideScope,
                    )) {
                        for (entry in list) {
                            val e = entry.payload
                            val eid = entry.entryId
                            val row = byId[eid]
                            if (row == null || !EntryValidator.pyEqual(e, row["payload"]) || eid in states) {
                                fail(LCode.EVIDENCE_VERSION_MISMATCH, "Selection entry mismatch/duplicate")
                            }
                            states[eid] = bucket
                            val own = JArr(selection.scopeIssues[eid] ?: emptyList())
                            issues[eid] = own
                            if ((bucket == "eligible") != own.items.isEmpty()) fail(LCode.UNKNOWN_APPLICABILITY, "Selection bucket/scope reason mismatch")
                        }
                    }
                }
            }
        } catch (e: KnowledgeError) {
            // D 오류를 빈 결과나 v0 로 바꾸지 않는다.
            throw StrictFailure(e.code, e.message ?: e.code, "knowledge")
        }
        val items = ArrayList<JsonValue>()
        val excluded = ArrayList<JsonValue>()
        for (eid in byId.keys.sortedWith(PyText.CODE_POINT_ORDER)) {
            val row = byId.getValue(eid)
            val bucket = states[eid]
            val state = when (bucket) {
                "eligible" -> "matched"
                "unknown_scope" -> "unknown"
                "outside_scope" -> "outside"
                else -> null
            }
            val e = row["payload"] as JObj
            val area = (row["area"] as JStr).value
            val kind = (e["kind"] as JStr).value
            val reason = when {
                area == "extension" -> "extension_disabled"
                area == "domain" && (e["category_id"] as JNum).bigInteger() !in categoryIds -> "different_category"
                area == "common" && (e["concept_id"] as JStr).value !in commonConcepts -> "unrequested_concept"
                area == "common" && kind == "cause" -> "common_not_direct_cause"
                kind == "cause" && (e["category_id"] as? JNum)?.takeIf { it.isInt }?.bigInteger() == CATEGORY_302 -> "scratch_direct_cause_unavailable"
                state == "outside" -> "outside"
                else -> null
            }
            if (reason != null) {
                excluded.add(
                    J.obj(
                        "entry_id" to JStr(eid), "reason" to JStr(reason),
                        "selection_bucket" to (bucket?.let { JStr(it) } ?: JNull),
                        "scope_issues" to (issues[eid] ?: JArr(emptyList())),
                    ),
                )
                continue
            }
            if (bucket == null) fail(LCode.UNKNOWN_APPLICABILITY, "entry absent from D Selection")
            val matched = state == "matched"
            items.add(
                J.obj(
                    "handle" to JStr("e${items.size}"),
                    "entry_id" to JStr(eid),
                    "entry_sha256" to e["entry_sha256"]!!,
                    "kind" to e["kind"]!!,
                    "relation" to e["relation"]!!,
                    "area" to JStr(area),
                    "category_id" to (if (area == "domain") e["category_id"]!! else JNull),
                    "applicability" to JStr(state!!),
                    "source" to e["source"]!!,
                    "scope" to (if (matched) e["scope"]!! else JNull),
                    "selection_bucket" to JStr(bucket),
                    "scope_issues" to issues.getValue(eid),
                    "dependencies" to e["dependencies"]!!,
                    "text" to (if (matched) e["text"]!! else JNull),
                    "rank" to J.int((items.size + 1).toLong()),
                    "score" to JNull,
                ),
            )
        }
        val queryRecord = J.obj(
            "schema" to JStr(S1Versions.QUERY),
            "question_as_data" to JStr(query),
            "category_ids" to JArr(categories.map { J.int(it) }),
            "context" to ctx,
            "common_concepts" to JArr(concepts.map { JStr(it) }),
        )
        val config = J.obj(
            "schema" to JStr(S1Versions.RETRIEVAL),
            "scope_authority" to JStr(scopeAuthority),
            "scope_keys" to JArr(SCOPE_KEYS.sortedWith(PyText.CODE_POINT_ORDER).map { JStr(it) }),
            "class_map_sha256" to JStr(Hex.sha256(classMapJson)),
            "ranking_mode" to JStr("synthetic_id_order_not_embedding"),
            "extension_enabled" to JBool(false),
            "parent_reference_enabled" to JBool(false),
            "scratch_direct_cause_enabled" to JBool(false),
            "common_cause_enabled" to JBool(false),
        )
        return J.obj(
            "request_id" to JStr(requestId),
            "knowledge_version" to JStr(knowledgeVersion),
            "manifest_sha256" to JStr(manifestSha256),
            "approval_policy_ref" to JStr(policy),
            "synthetic" to JBool(true),
            "ranking_mode" to JStr("synthetic_id_order_not_embedding"),
            "query" to queryRecord,
            "query_sha256" to JStr(Hex.sha256(encoded(queryRecord))),
            "retrieval_config" to config,
            "retrieval_config_sha256" to JStr(Hex.sha256(encoded(config))),
            "index_sha256" to JNull,
            "index_reason" to JStr("not_applicable_synthetic_id_order_no_embedding_index"),
            "items" to JArr(items),
            "excluded" to JArr(excluded),
            "selection_calls" to J.int(selections.toLong()),
        )
    }

    companion object {
        val KINDS = setOf("definition", "observation", "check", "cause", "action")
        val SCOPE_KEYS = setOf("substrate", "coating_product", "inspection_area", "exposure", "process_stage")
        private val RELATIONS = mapOf("domain" to "direct", "common" to "common_reference", "extension" to "extension_reference")
        private val CATEGORY_302 = BigInteger.valueOf(302)
        private val MAX_EXACT = BigInteger.valueOf(9007199254740991L)

        /** L `encoded`: sort_keys · ensure_ascii=False · compact · allow_nan=False. 정수는 Python `str(int)`. */
        fun encoded(v: JsonValue): ByteArray = CanonicalWriter.bytes(v, CanonicalWriter.Numbers.PY_INT)

        /** `bounded_integers`: bool 이 아닌 정수의 절댓값이 2^53−1 을 넘으면 TYPE_MISMATCH. */
        private fun boundedIntegers(v: JsonValue?) {
            when (v) {
                is JNum -> if (v.isInt && v.bigInteger().abs() > MAX_EXACT) fail(LCode.TYPE_MISMATCH, "outside S1 cross-language exact integer range")
                is JObj -> v.members.forEach { boundedIntegers(it.second) }
                is JArr -> v.items.forEach { boundedIntegers(it) }
                else -> {}
            }
        }

        /** Python 참거짓(`all(a.get(k) ...)`): 없음 · null · false · 0 · 빈 문자열 · 빈 목록 · 빈 객체가 거짓. */
        private fun truthy(v: JsonValue?): Boolean = when (v) {
            null, is JNull -> false
            is JBool -> v.value
            is JStr -> v.value.isNotEmpty()
            is JNum -> if (v.isInt) v.bigInteger().signum() != 0 else DecimalLexeme.of(v.lexeme).compareTo(DecimalLexeme.ZERO) != 0
            is JArr -> v.items.isNotEmpty()
            is JObj -> v.size > 0
        }

        private fun isTrue(v: JsonValue?) = v is JBool && v.value

        private fun strEq(v: JsonValue?, s: String) = v is JStr && v.value == s

        fun fromValidated(
            kb: KnowledgeV1,
            expectedManifestSha256: String,
            policy: String,
            loader: LoaderIdentityR2,
            mode: String = "synthetic_fixture",
        ): KnowledgeAdapterR2 {
            if (mode != "synthetic_fixture") fail(LCode.UNSUPPORTED_VERSION, "production adapter unsupported", "knowledge")
            // 로더 v2 로 읽은 객체만 받는다. 앞 판 로더의 객체는 내용이 같아도 거부한다.
            if (kb.profile != KnowledgeProfile.LOADER_V2) fail(LCode.UNSUPPORTED_VERSION, "pinned loader-v2 object required", "knowledge")
            loader.verifySources()
            val m = kb.manifest
            boundedIntegers(m)
            if (kb.manifestSha256 != expectedManifestSha256 || !isTrue(m["synthetic"]) || !strEq(m["purpose"], "phone_distribution")) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "synthetic phone bundle pin/purpose mismatch", "knowledge")
            }
            val version = m["knowledge_version"]
            val rows = ArrayList<JsonValue>()
            val ids = HashSet<String>()
            for (selected in kb.entries) {
                val e = selected.payload
                val a = selected.approval
                boundedIntegers(e)
                if (!selected.synthetic || selected.manifestSha256 != expectedManifestSha256 ||
                    selected.approvalPolicyRef != policy || !strEq(version, selected.knowledgeVersion)
                ) {
                    fail(LCode.BUNDLE_HASH_MISMATCH, "entry/bundle version mismatch")
                }
                val eid = (e["entry_id"] as JStr).value
                if (!ids.add(eid)) fail(LCode.UNKNOWN_ID, "duplicate knowledge ID")
                val body = JObj(e.members.filter { it.first != "entry_sha256" })
                if (!strEq(e["entry_sha256"], Hex.sha256(encoded(body)))) fail(LCode.EVIDENCE_VERSION_MISMATCH, "D canonical entry hash mismatch")
                if (selected.area !in RELATIONS || !strEq(e["relation"], RELATIONS.getValue(selected.area)) ||
                    (e["kind"] as? JStr)?.value !in KINDS
                ) {
                    fail(LCode.RELATION_DISABLED, "area/kind/relation mismatch")
                }
                if (!strEq(a["decision"], "approve") || !strEq(a["actor_type"], "human") || !strEq(a["unresolved"], "none") ||
                    !listOf("semantic_review", "scope_review", "class_review").all { isTrue(a[it]) } ||
                    !listOf("approver", "role", "decided_at").all { truthy(a[it]) }
                ) {
                    fail(LCode.UNAPPROVED_EVIDENCE, "synthetic ledger conditions not met")
                }
                if (((e["scope"] as JObj)["constraints"] as JObj).size == 0 && !isTrue(a["general_scope_approved"])) {
                    fail(LCode.UNKNOWN_APPLICABILITY, "no general-scope approval")
                }
                rows.add(J.obj("area" to JStr(selected.area), "payload" to e, "approval" to a))
            }
            return KnowledgeAdapterR2(
                expectedManifestSha256, policy, (version as JStr).value, encoded(JArr(rows)),
                encoded(m["class_map"]!!), kb, loader.scopeAuthority,
            )
        }
    }
}

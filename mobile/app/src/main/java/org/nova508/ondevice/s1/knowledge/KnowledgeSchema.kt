package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import java.math.BigInteger

/**
 * D `knowledge_v1_schema.py` 의 pydantic strict 모델(`extra="forbid", strict=True`)을 JSON 트리 검사로 옮긴다
 * (미니스펙 §3-3). 실패는 모두 `K_SCHEMA` 하나라 어느 필드가 먼저인지는 결과에 영향이 없다.
 * pydantic 2.14.1 동작(C 가 따로 확인): 정수 칸은 JSON 정수만(실수 · `1e0` · bool · 문자열 거부, `-0` 은 0),
 * 문자열 칸은 JSON 문자열만, 길이는 code point, `Text` 의 `\S` 는 Unicode White_Space 가 아닌 글자 하나 이상,
 * 정규식 `^…$` 는 끝 줄바꿈을 받지 않음, `X | None` 은 키 필수(null 허용), 기본값이 있는 칸만 생략 가능,
 * `tuple[...]` 은 JSON 배열, `Field(min_length=1)` 은 null 이 아닐 때 항목 1개 이상.
 */
object KnowledgeSchema {
    val MAX_INTEGER: BigInteger = BigInteger.TWO.pow(53) - BigInteger.ONE
    val KINDS = listOf("definition", "observation", "check", "cause", "action")
    val AREAS = listOf("domain", "common", "extension")
    val FILES = listOf("knowledge.json", "sources.json", "evidence.json", "rights.json", "approvals.json")

    fun interface Spec {
        fun ok(v: JsonValue): Boolean
    }

    private val IDENT = Regex("[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
    private val SHA = Regex("[a-f0-9]{64}")

    private val text = Spec { it is JStr && PyText.codePointLength(it.value) >= 1 && PyText.hasNonWhiteSpace(it.value) }
    private fun textMax(n: Int) = Spec { text.ok(it) && PyText.codePointLength((it as JStr).value) <= n }
    private val ident = Spec { it is JStr && IDENT.matches(it.value) }
    private val sha = Spec { it is JStr && SHA.matches(it.value) }
    private val positive = Spec { it is JNum && it.isInt && it.bigInteger() > BigInteger.ZERO && it.bigInteger() <= MAX_INTEGER }
    private val nonnegative = Spec { it is JNum && it.isInt && it.bigInteger() >= BigInteger.ZERO && it.bigInteger() <= MAX_INTEGER }
    private val bool = Spec { it is JBool }
    private fun literal(vararg values: String) = Spec { it is JStr && it.value in values }
    private fun nullable(inner: Spec) = Spec { it is JNull || inner.ok(it) }
    private fun tuple(item: Spec, minLength: Int = 0) = Spec { it is JArr && it.items.size >= minLength && it.items.all(item::ok) }

    private class Field(val name: String, val spec: Spec, val required: Boolean)

    private fun req(name: String, spec: Spec) = Field(name, spec, true)
    private fun opt(name: String, spec: Spec) = Field(name, spec, false)

    private fun model(vararg fields: Field) = Spec { v ->
        if (v !is JObj) return@Spec false
        val byName = fields.associateBy { it.name }
        if (!byName.keys.containsAll(v.keys)) return@Spec false
        fields.all { f -> if (!v.has(f.name)) !f.required else f.spec.ok(v[f.name]!!) }
    }

    private val constraintValue = nullable(tuple(text, minLength = 1))
    private val constraints = model(
        opt("substrate", constraintValue), opt("coating_product", constraintValue), opt("inspection_area", constraintValue),
        opt("exposure", constraintValue), opt("process_stage", constraintValue),
    )
    private val scope = model(req("summary", text), req("constraints", constraints))
    private val sourceRef = model(
        req("source_id", ident), req("pdf_sha256", sha), req("pdf_page", positive), req("printed_page", nullable(text)),
        req("section", nullable(text)), req("quote_sha256", sha),
    )
    private val dependency = model(req("entry_id", ident), req("entry_sha256", sha))
    private val provenance = model(
        req("original_row_id", text), req("original_file_sha256", sha), req("ai_review_ref", text),
        req("ai_review_file_sha256", sha), req("model", nullable(text)), req("run", nullable(text)), req("shard", nullable(text)),
    )
    private val entryFields = arrayOf(
        req("entry_id", ident), req("entry_sha256", sha), req("chunk_id", ident), req("kind", literal(*KINDS.toTypedArray())),
        req("text", text), req("scope", scope), req("source", sourceRef), req("rights_id", ident),
        req("dependencies", tuple(dependency)), req("provenance", provenance),
    )
    private val domainEntry = model(*entryFields, req("category_id", positive), req("relation", literal("direct")))
    private val commonEntry = model(*entryFields, req("concept_id", ident), req("relation", literal("common_reference")))
    private val extensionEntry = model(*entryFields, req("concept_id", ident), req("relation", literal("extension_reference")))

    private val knowledgeDoc = model(
        req("schema_version", literal("nova508.knowledge.v1")), req("knowledge_version", text),
        req("domain_entries", tuple(domainEntry)), req("common_entries", tuple(commonEntry)),
        req("extension_entries", tuple(extensionEntry)),
    )
    private val source = model(
        req("source_id", ident), req("title", text), req("publisher", text), req("edition", text), req("url", text),
        req("pdf_sha256", sha), req("page_system", literal("pdf_1_based_with_optional_printed_label")),
    )
    private val sources = model(req("schema_version", literal("nova508.knowledge_sources.v1")), req("sources", tuple(source)))
    private val evidenceValidation = model(
        req("method", literal("nova508.excerpt.nfkc-hyphen-v1")), req("extractor", text),
        req("result", literal("pass", "fail", "pending")), req("reviewer", text), req("checked_at", text),
    )
    private val evidence = model(
        req("chunk_id", ident), req("source_id", ident), req("pdf_page", positive), req("printed_page", nullable(text)),
        req("section", nullable(text)), req("quote", textMax(400)), req("quote_sha256", sha), req("validation", evidenceValidation),
    )
    private val evidenceDoc = model(req("schema_version", literal("nova508.knowledge_evidence.v1")), req("evidence", tuple(evidence)))
    private val right = model(
        req("rights_id", ident), req("source_id", ident), req("evidence_ref", text), req("evidence_file_sha256", sha),
        req("allowed_purposes", tuple(literal("rag_index", "phone_distribution", "sft", "internal_review"))),
        req("audience", tuple(text)), req("conditions_satisfied", bool), req("reviewed_by", text), req("reviewed_at", text),
        req("status", literal("allowed", "denied", "unknown")),
    )
    private val rightsDoc = model(req("schema_version", literal("nova508.knowledge_rights.v1")), req("rights", tuple(right)))
    private val bindings = model(req("sources_sha256", sha), req("evidence_sha256", sha), req("rights_sha256", sha))
    private val approval = model(
        req("entry_id", ident), req("entry_sha256", sha), req("decision", literal("approve", "reject", "pending")),
        req("approver", nullable(text)), req("role", nullable(text)), req("actor_type", literal("human", "ai", "none")),
        req("decided_at", nullable(text)), req("semantic_review", bool), req("scope_review", bool), req("class_review", bool),
        req("general_scope_approved", bool), req("unresolved", literal("none", "fix", "drop")), req("bindings", bindings),
    )
    private val approvals = model(
        req("schema_version", literal("nova508.knowledge_approvals.v1")), req("approval_policy_ref", text),
        req("approvals", tuple(approval)),
    )
    private val fileIdentity = model(req("file_sha256", sha), req("size_bytes", nonnegative))
    private val classIndex = model(req("class_index", nonnegative), req("category_id", positive))
    private val classMap = model(
        req("name", text), req("file_sha256", sha), req("canonical_digest", nullable(sha)),
        req("registered_category_ids", tuple(positive)), req("index_to_category", tuple(classIndex)),
    )
    private val generator = model(req("version", text), req("config_sha256", sha))
    private val fileList = model(*FILES.map { req(it, fileIdentity) }.toTypedArray())
    private val kindCounts = model(*KINDS.map { req(it, nonnegative) }.toTypedArray())
    private val areaCounts = model(*AREAS.map { req(it, kindCounts) }.toTypedArray())
    private val inputs = model(req("original", sha), req("ai_review", sha))
    private val manifest = model(
        req("schema_version", literal("nova508.knowledge_bundle.v1")), req("knowledge_version", text), req("files", fileList),
        req("counts", areaCounts), req("class_map", classMap), req("generator", generator),
        req("purpose", literal("rag_index", "phone_distribution", "sft")), req("audience", text), req("synthetic", bool),
        req("inputs", inputs),
    )

    private val MODELS = mapOf(
        "knowledge.json" to knowledgeDoc, "sources.json" to sources, "evidence.json" to evidenceDoc,
        "rights.json" to rightsDoc, "approvals.json" to approvals, "manifest.json" to manifest,
    )

    /** pydantic `MODELS[name].model_validate_json(raw, strict=True)` 가 통과하는가. */
    fun valid(name: String, doc: JsonValue): Boolean = MODELS.getValue(name).ok(doc)
}

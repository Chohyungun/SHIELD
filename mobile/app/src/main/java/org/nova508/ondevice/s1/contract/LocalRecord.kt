package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.Analyze
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import java.math.BigInteger

/**
 * 로컬 레코드 `nova508.llm.analysis-local-record.v0.2`(R7): 생산([build] · [attemptRefs] · [buildBlocked]) 과 언어모델 5a4f1ae
 * `validate_local_record` v0.2 이식([validate], L 설계 §3.4). schema 사본은 sha 를 먼저 대조한 [ContractSchema] 로만 쓴다.
 * blocked 레코드는 L 규칙표(설계 §2.5, `build_blocked_record`)대로 만든다: 신원 · 설정은 C 신뢰 상태, Ref 는 admission 에
 * 실제로 건넨 바이트, 봉투 신원 거부(admission 4 · 5 · 6단계)는 레코드 없이 C 진단. 저장 뒤 손상 · 변조는 snapshot 투영
 * 필드 검사까지만 잡는다(게이트 Q7).
 */
object LocalRecord {
    const val STAGE = "local_record"
    const val VALIDATOR_CONTRACT_REF = "L:b23d8dc"
    val REF_NAMES = listOf("call", "request", "snapshot", "retrieval", "prompt", "raw_output", "attempt", "validation", "draft")
    val INPUT_REFS = listOf("call", "request", "snapshot")
    val EXECUTION_REFS = listOf("retrieval", "prompt", "raw_output", "attempt", "validation", "draft")
    const val NOT_PROVIDED = "not_provided"
    const val NOT_BUILT = "not_built"
    const val NOT_RUN_REJECTED = "not_run_admission_rejected"
    const val NOT_PRODUCED = "not_produced_in_attempt"
    private val CALENDAR = Regex("([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})\\.[0-9]{6}Z")
    private val AUDIT_PREFIXES = listOf("prompt", "validation", "query", "retrieval_config", "retrieval_result", "index", "knowledge_manifest")
    private val SHA = Regex("[a-f0-9]{64}")

    /** `_plain`: 정수 token 을 `integer()`(기본 stage `admission`) 로 통과시킨 Python int 로 — `-0` 은 `0` 이 된다. */
    fun plain(v: JsonValue): JsonValue = when (v) {
        is JNum -> if (v.isInt) JNum(PhoneContract.integer(v).toString(), true) else v
        is JObj -> JObj(v.members.map { (k, x) -> k to plain(x) })
        is JArr -> JArr(v.items.map { plain(it) })
        else -> v
    }

    private fun str(v: JsonValue?) = (v as? JStr)?.value
    private fun isNull(v: JsonValue?) = v == null || v is JNull

    /** Python `a != b`(같은 타입의 문자열 · null 비교 자리). */
    private fun differs(a: JsonValue?, b: JsonValue?) = !LJson.exact(a ?: JNull, b ?: JNull)

    /** `_calendar`(v0.2): ASCII 모양 전체 일치가 아니면 TYPE_MISMATCH, 연 1~9999 · 달력 · 시 0~23 · 분초 0~59 밖이면 INPUT_INVALID. */
    fun calendar(value: String, stage: String) {
        val m = CALENDAR.matchEntire(value) ?: fail(LCode.TYPE_MISMATCH, "timestamp shape", stage)
        val (y, mo, d, h, mi) = m.groupValues.drop(1).take(5).map { it.toInt() }
        val se = m.groupValues[6].toInt()
        val leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
        val days = intArrayOf(31, if (leap) 29 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        if (!(y in 1..9999 && mo in 1..12 && d >= 1 && d <= days[mo - 1] && h <= 23 && mi <= 59 && se <= 59)) {
            fail(LCode.INPUT_INVALID, "invalid calendar timestamp", stage)
        }
    }

    private fun resolve(ref: JsonValue?, artifacts: Map<String, ByteArray>): ByteArray {
        ref as JObj
        val raw = artifacts[str(ref["artifact_id"])] ?: fail(LCode.INPUT_INVALID, "artifact bytes unavailable", STAGE)
        if (Hex.sha256(raw) != str(ref["sha256"]) ||
            raw.size.toBigInteger() != PhoneContract.integer(ref["size_bytes"], minimum = BigInteger.ZERO, stage = STAGE)
        ) {
            fail(LCode.BUNDLE_HASH_MISMATCH, "artifact bytes/hash/size mismatch", STAGE)
        }
        return raw
    }

    fun validate(
        raw: ByteArray,
        artifacts: Map<String, ByteArray>,
        sealedRaw: ByteArray?,
        recordSchema: ContractSchema,
        callSchema: ContractSchema,
    ): JObj {
        val stage = STAGE
        if (sealedRaw != null && !raw.contentEquals(sealedRaw)) fail(LCode.INPUT_INVALID, "sealed record is immutable", stage)
        val record = LJson.read(raw)
        recordSchema.validate(record, stage)
        if (!PhoneContract.canonicalBytes(record).contentEquals(raw)) fail(LCode.INPUT_INVALID, "record bytes are not canonical", stage)
        val r = plain(record) as JObj
        if (LJson.exact(r["request_id"], r["parent_request_id"])) fail(LCode.CROSS_REQUEST_REF, "parent cannot be self", stage)
        if (differs(r["storage_receipt_key"], r["request_id"])) fail(LCode.CROSS_REQUEST_REF, "receipt key must be request ID", stage)
        if ((str(r["platform"]) == "jvm_test") != (str(r["execution_location"]) == "test_process")) {
            fail(LCode.INPUT_INVALID, "platform/location mismatch", stage)
        }
        calendar(str(r["created_at"])!!, stage)
        val resolved = LinkedHashMap<String, ByteArray>()
        for (k in listOf("event_body") + REF_NAMES) if (!isNull(r[k])) resolved[k] = resolve(r[k], artifacts)
        val event = LJson.read(resolved.getValue("event_body"))
        if (event !is JObj || differs(event["event_id"], r["event_id"]) || differs(event["schema_version"], r["event_schema_version"])) {
            fail(LCode.CROSS_REQUEST_REF, "record/event identity mismatch", stage)
        }
        if (isNull(r["attempt"])) {
            // blocked: 무결성만. 연결은 admission 이 이미 판정했고 admission_error 에 있다.
            if (str(r["terminal_state"]) != "blocked" || str(r["fallback_signal"]) != "blocked" || isNull(r["admission_error"])) {
                fail(LCode.INPUT_INVALID, "record without ATTEMPT must be an admission block", stage)
            }
            for (name in EXECUTION_REFS) {
                if (!isNull(r[name]) || str(r["${name}_reason"]) != NOT_RUN_REJECTED) {
                    fail(LCode.INPUT_INVALID, "admission rejection cannot invent execution artifacts", stage)
                }
            }
            val reasons = INPUT_REFS.filter { isNull(r[it]) }.associateWith { str(r["${it}_reason"]) }
            val allowed = mapOf("call" to setOf(NOT_BUILT), "request" to setOf(NOT_PROVIDED, NOT_BUILT), "snapshot" to setOf(NOT_PROVIDED, NOT_BUILT))
            if (reasons.any { (k, v) -> v !in allowed.getValue(k) }) fail(LCode.INPUT_INVALID, "invalid blocked null reason", stage)
            if (NOT_BUILT in reasons.values && (reasons.keys != INPUT_REFS.toSet() || reasons.values.toSet() != setOf(NOT_BUILT))) {
                fail(LCode.INPUT_INVALID, "not_built applies to call, request and snapshot together", stage)
            }
            return r
        }
        for (name in REF_NAMES) {
            if (isNull(r[name]) && str(r["${name}_reason"]) != NOT_PRODUCED) fail(LCode.INPUT_INVALID, "invalid attempt null reason: $name", stage)
        }
        if (!isNull(r["admission_error"]) || INPUT_REFS.any { isNull(r[it]) }) {
            fail(LCode.INPUT_INVALID, "attempt requires admitted input references", stage)
        }
        for (name in listOf("request", "snapshot", "call")) {
            val doc = LJson.read(resolved.getValue(name))
            if (doc !is JObj) fail(LCode.TYPE_MISMATCH, "linked object required", stage)
            val key = if (name == "request" || name == "call") "request_id" else "event_id"
            if (differs(doc[key], r[key])) fail(LCode.CROSS_REQUEST_REF, "linked input identity mismatch", stage)
            if (name == "request" && differs(doc["event_id"], r["event_id"])) fail(LCode.CROSS_REQUEST_REF, "request/event identity mismatch", stage)
            if (name == "request" && differs(doc["event_snapshot_sha256"], (r["snapshot"] as JObj)["sha256"])) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "request/snapshot hash mismatch", stage)
            }
            if (name == "call") {
                callSchema.validate(doc, stage)
                for (k in PhoneContract.PIN_NAMES + listOf("parent_request_id", "event_body", "request", "snapshot")) {
                    if (!doc.has(k) || !PhoneContract.equal(doc[k], r[k])) fail(LCode.INPUT_INVALID, "call/record binding mismatch: $k", stage)
                }
            }
        }
        val attempt = plain(LJson.read(resolved.getValue("attempt")))
        if (attempt !is JObj) fail(LCode.TYPE_MISMATCH, "ATTEMPT object required", stage)
        val required = setOf(
            "schema", "request_id", "parent_request_id", "generator_mode", "generator_location", "generation_state",
            "first_output_valid", "raw_validity", "draft", "fallback_signal", "errors", "validation_checks", "input_sha256",
            "snapshot_sha256", "policy_sha256", "support_ledger_sha256", "validation_version", "timings", "memory",
            "measurement_reason", "token_counter_mode", "budget_status", "tokens", "raw_output_sha256", "no_output_reason",
        ) + AUDIT_PREFIXES.flatMap { listOf("${it}_sha256", "${it}_reason") }
        if (!attempt.keys.containsAll(required) || (attempt.keys - required - setOf("finish_reason")).isNotEmpty()) {
            fail(LCode.TYPE_MISMATCH, "ATTEMPT v2 fields missing", stage)
        }
        for ((key, expected) in listOf(
            "timings" to JNull, "memory" to JNull,
            "measurement_reason" to JStr("synthetic_not_device_measurement"),
            "token_counter_mode" to JStr("injected_synthetic_counter_not_model_measurement"),
            "budget_status" to JStr("proposal_not_resource_gate"),
        )) {
            if (!PhoneContract.equal(attempt[key], expected)) fail(LCode.INPUT_INVALID, "synthetic audit marker mismatch: $key", stage)
        }
        val tokens = attempt["tokens"]
        if (tokens !is JObj || (tokens.keys - setOf("input", "output")).isNotEmpty()) fail(LCode.TYPE_MISMATCH, "synthetic token counts required", stage)
        for ((_, count) in tokens.members) PhoneContract.integer(count, minimum = BigInteger.ZERO, stage = stage)
        if (tokens.has("output") && !tokens.has("input")) fail(LCode.INPUT_INVALID, "output counter without input counter", stage)
        for (prefix in AUDIT_PREFIXES) {
            val digest = attempt["${prefix}_sha256"]
            val reason = attempt["${prefix}_reason"]
            if (digest is JNull) {
                if (reason !is JStr || reason.value.isEmpty()) fail(LCode.INPUT_INVALID, "missing audit hash reason: $prefix", stage)
            } else if (digest !is JStr || !SHA.matches(digest.value) || reason !is JNull) {
                fail(LCode.INPUT_INVALID, "invalid audit hash/reason: $prefix", stage)
            }
        }
        if (attempt["index_sha256"] !is JNull) fail(LCode.INPUT_INVALID, "S1 has no embedding index", stage)
        if ("retrieval" in resolved) {
            val retrieval = plain(LJson.read(resolved.getValue("retrieval")))
            if (retrieval !is JObj) fail(LCode.TYPE_MISMATCH, "retrieval record required", stage)
            for (prefix in listOf("query", "retrieval_config")) {
                if (!retrieval.has(prefix) || !retrieval.has("${prefix}_sha256") ||
                    differs(JStr(Hex.sha256(PhoneContract.canonicalBytes(retrieval[prefix]!!))), attempt["${prefix}_sha256"]) ||
                    differs(retrieval["${prefix}_sha256"], attempt["${prefix}_sha256"])
                ) {
                    fail(LCode.BUNDLE_HASH_MISMATCH, "retrieval identity mismatch: $prefix", stage)
                }
            }
            if (differs(attempt["knowledge_manifest_sha256"], (r["bundle_pin"] as JObj)["manifest_sha256"]) ||
                differs(attempt["retrieval_config_sha256"], (r["retrieval_pin"] as JObj)["config_sha256"]) ||
                differs(attempt["index_reason"], JStr("not_applicable_synthetic_id_order_no_embedding_index"))
            ) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "retrieval pins/index reason mismatch", stage)
            }
        } else if (listOf("query", "retrieval_config", "knowledge_manifest").any { attempt["${it}_sha256"] !is JNull }) {
            fail(LCode.INPUT_INVALID, "retrieval metadata without retrieval artifact", stage)
        }
        if (("raw_output" in resolved) != attempt.has("finish_reason")) fail(LCode.INPUT_INVALID, "finish field presence must match actual output", stage)
        for ((field, value) in listOf(
            "schema" to r["attempt_version"], "request_id" to r["request_id"], "parent_request_id" to r["parent_request_id"],
            "generator_mode" to r["generator_mode"], "generator_location" to r["generator_location"],
            "fallback_signal" to r["fallback_signal"], "validation_version" to r["validation_version"],
            "policy_sha256" to (r["generation_pin"] as JObj)["policy_sha256"],
            "support_ledger_sha256" to (r["generation_pin"] as JObj)["support_ledger_sha256"],
        )) {
            if (!PhoneContract.equal(attempt[field] ?: JNull, value)) fail(LCode.INPUT_INVALID, "ATTEMPT/record mismatch: $field", stage)
        }
        for ((name, prefix) in listOf(
            "request" to "input", "snapshot" to "snapshot", "retrieval" to "retrieval_result",
            "prompt" to "prompt", "raw_output" to "raw_output", "validation" to "validation",
        )) {
            val expected: JsonValue = resolved[name]?.let { JStr(Hex.sha256(it)) } ?: JNull
            if (!attempt.has("${prefix}_sha256") || differs(attempt["${prefix}_sha256"], expected)) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "ATTEMPT artifact hash mismatch: $name", stage)
            }
            val reasonKey = if (name == "raw_output") "no_output_reason" else "${prefix}_reason"
            if (expected is JNull && (attempt[reasonKey] !is JStr || (attempt[reasonKey] as JStr).value.isEmpty())) {
                fail(LCode.INPUT_INVALID, "missing unexecuted reason: $name", stage)
            }
        }
        val checks = PhoneContract.closed(attempt["validation_checks"], setOf("json", "schema", "references", "semantic_support"), stage)
        val errors = attempt["errors"]
        val first = attempt["first_output_valid"]
        if (checks.members.any { (_, v) -> str(v) !in setOf("passed", "failed", "not_run") } ||
            first !is JBool || errors !is JArr || errors.items.size > 1
        ) {
            fail(LCode.INPUT_INVALID, "invalid first-error/check record", stage)
        }
        if (str(attempt["generation_state"]) !in setOf("completed", "failed", "cancelled") ||
            str(attempt["raw_validity"]) !in setOf("valid", "invalid", "not_assessed") ||
            (!first.value && errors.items.size != 1)
        ) {
            fail(LCode.INPUT_INVALID, "invalid terminal/error state", stage)
        }
        for (error in errors.items) {
            val e = PhoneContract.closed(error, setOf("code", "stage", "reason", "path", "statement_ref"), stage)
            if (listOf("code", "stage", "reason").any { str(e[it]).isNullOrEmpty() } || e["path"] !is JNull || e["statement_ref"] !is JNull) {
                fail(LCode.INPUT_INVALID, "invalid legacy first-error shape", stage)
            }
        }
        val state = if (str(attempt["fallback_signal"]) == "blocked") "blocked" else str(attempt["generation_state"])
        if (str(r["terminal_state"]) != state) fail(LCode.INPUT_INVALID, "terminal state mismatch", stage)
        if (state == "completed") {
            if (!first.value || str(attempt["raw_validity"]) != "valid" || errors.items.isNotEmpty() || str(r["fallback_signal"]) != "none" ||
                listOf("retrieval", "prompt", "raw_output", "validation", "draft").any { it !in resolved } ||
                checks.members.any { (_, v) -> str(v) != "passed" }
            ) {
                fail(LCode.INPUT_INVALID, "completion requires validated first output", stage)
            }
            if (!PhoneContract.canonicalBytes(attempt["draft"]!!).contentEquals(resolved.getValue("draft"))) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "draft artifact/ATTEMPT mismatch", stage)
            }
            val draft = LJson.read(resolved.getValue("draft"))
            if (draft !is JObj || differs(draft["request_id"], r["request_id"]) || differs(draft["event_id"], r["event_id"]) ||
                differs(draft["event_snapshot_sha256"], (r["snapshot"] as JObj)["sha256"]) ||
                differs(draft["retrieval_result_sha256"], (r["retrieval"] as JObj)["sha256"]) ||
                differs(draft["schema_version"], JStr(S1Versions.DRAFT)) || differs(draft["status"], JStr("draft"))
            ) {
                fail(LCode.CROSS_REQUEST_REF, "draft identity mismatch", stage)
            }
        } else if (first.value || attempt["draft"] !is JNull || "draft" in resolved) {
            fail(LCode.INPUT_INVALID, "failed/cancelled/blocked draft must be null", stage)
        }
        if (state == "failed" && str(r["fallback_signal"]) != "template_requested") fail(LCode.INPUT_INVALID, "failed trusted attempt must request template", stage)
        if (state == "cancelled" && (str(r["fallback_signal"]) != "defer" || "validation" in resolved)) fail(LCode.INPUT_INVALID, "cancel must defer before strict", stage)
        if ("validation" in resolved) {
            if (listOf("raw_output", "prompt", "retrieval").any { it !in resolved }) fail(LCode.INPUT_INVALID, "validation requires executed raw/prompt/retrieval", stage)
            val validation = plain(LJson.read(resolved.getValue("validation")))
            if (validation !is JObj) fail(LCode.TYPE_MISMATCH, "VALIDATION object required", stage)
            val ordered = listOf("json", "schema", "references", "semantic_support").map { str(checks[it]) ?: "" }
            if (!first.value) {
                val allowed = (0 until 4).map { n -> List(n) { "passed" } + "failed" + List(3 - n) { "not_run" } }
                if (ordered !in allowed || str(attempt["raw_validity"]) != "invalid") fail(LCode.INPUT_INVALID, "failed validation trace/raw validity mismatch", stage)
            } else if (ordered != List(4) { "passed" } || str(attempt["raw_validity"]) != "valid") {
                fail(LCode.INPUT_INVALID, "successful validation trace/raw validity mismatch", stage)
            }
            val bindings = linkedMapOf(
                "schema" to r["validation_version"]!!, "request_id" to r["request_id"]!!,
                "canonicalization" to JStr(S1Versions.CANONICALIZATION), "valid" to first, "checks" to checks, "errors" to errors,
                "validator_sha256" to r["validator_artifact_sha256"]!!,
            )
            for (p in listOf("input", "snapshot", "prompt", "raw_output", "retrieval_result", "policy", "support_ledger")) {
                bindings["${p}_sha256"] = attempt["${p}_sha256"]!!
            }
            if (bindings.any { (k, v) -> !validation.has(k) || !PhoneContract.equal(validation[k], v) }) {
                fail(LCode.INPUT_INVALID, "VALIDATION/ATTEMPT/implementation mismatch", stage)
            }
        } else if (checks.members.any { (_, v) -> str(v) != "not_run" }) {
            fail(LCode.INPUT_INVALID, "strict checks without validation artifact", stage)
        }
        return r
    }

    // ---- 생산 ----

    /** 레코드 한 건의 입력. Ref 는 [CallEnvelope.artifactRef] 모양, null 이면 `reasons` 에 비지 않은 사유가 있어야 한다. */
    class Fields(
        val requestId: String,
        val parentRequestId: String?,
        val eventId: String,
        val eventBody: JObj,
        val serverBodySha256: String?,
        val createdAt: String,
        val platform: String,
        val executionLocation: String,
        val validatorArtifactSha256: String,
        val pins: TrustedPins,
        val terminalState: String,
        val admissionError: JObj?,
        val fallbackSignal: String,
        val refs: Map<String, JObj?>,
        val reasons: Map<String, String>,
    )

    /**
     * 필드를 schema 의 키 전부로 모아 L canonical 바이트로 쓴다. 판본 · 상수 필드와 schema 가 값을 정한 사유
     * (`parent_reason` = `initial_attempt`, `server_body_reason` = `not_computed_offline`)는 schema 그대로다.
     */
    fun build(f: Fields): ByteArray = build(f, RecordEdition.V02)

    /** 판을 고정한 생성. 판 문자열과 검증기 계약 표지는 [RecordEdition] 한 벌에서만 온다. */
    fun build(f: Fields, edition: RecordEdition): ByteArray {
        require(f.refs.keys == REF_NAMES.toSet()) { "Ref 9개 전부 필요" }
        val members = ArrayList<Pair<String, JsonValue>>()
        members += "schema_version" to JStr(edition.recordVersion)
        members += "request_id" to JStr(f.requestId)
        members += "parent_request_id" to (f.parentRequestId?.let { JStr(it) } ?: JNull)
        members += "parent_reason" to (if (f.parentRequestId == null) JStr("initial_attempt") else JNull)
        members += "event_id" to JStr(f.eventId)
        members += "event_schema_version" to JStr(S1Versions.EVENT)
        members += "event_body" to f.eventBody
        members += "server_body_sha256" to (f.serverBodySha256?.let { JStr(it) } ?: JNull)
        members += "server_body_reason" to (if (f.serverBodySha256 == null) JStr("not_computed_offline") else JNull)
        members += "snapshot_profile" to JStr(S1Versions.SNAPSHOT_PROFILE)
        members += "created_at" to JStr(f.createdAt)
        members += "platform" to JStr(f.platform)
        members += "execution_location" to JStr(f.executionLocation)
        members += "generator_mode" to JStr("synthetic_stub")
        members += "generator_location" to JStr("synthetic_local_stub")
        members += "model_sha256" to JNull
        members += "model_reason" to JStr("not_applicable_synthetic_stub")
        members += "validator_contract_ref" to JStr(edition.validatorContractRef)
        members += "validator_artifact_sha256" to JStr(f.validatorArtifactSha256)
        members += f.pins.asJson().members
        members += "attempt_version" to (if (f.refs["attempt"] != null) JStr(S1Versions.ATTEMPT) else JNull)
        members += "validation_version" to (if (f.refs["validation"] != null) JStr(S1Versions.VALIDATION) else JNull)
        members += "terminal_state" to JStr(f.terminalState)
        members += "admission_error" to (f.admissionError ?: JNull)
        members += "fallback_signal" to JStr(f.fallbackSignal)
        members += "storage_receipt_key" to JStr(f.requestId)
        for (name in REF_NAMES) {
            val ref = f.refs[name]
            members += name to (ref ?: JNull)
            members += "${name}_reason" to (if (ref == null) f.reasons[name]?.let { JStr(it) } ?: JNull else JNull)
        }
        return PhoneContract.canonicalBytes(JObj(members))
    }

    /**
     * analyze 뒤(ATTEMPT 가 있는 경로) 실제로 만든 바이트에서 Ref 와 종결 상태를 얻는다. 규칙은 [validate] 가 요구하는 것뿐이다:
     * call · request · snapshot · event_body Ref 는 봉투에 적힌 것 그대로, 종결 상태 = fallback 이 blocked 면 blocked 아니면
     * generation_state, draft 바이트 = ATTEMPT 의 draft 를 `_plain` 뒤 canonical 로 쓴 것(완료일 때만).
     * 없는 단계의 Ref 는 null 이고 사유는 호출자가 채운다.
     */
    class AttemptArtifacts(
        val eventBody: JObj,
        val refs: Map<String, JObj?>,
        val bytes: Map<String, ByteArray>,
        val terminalState: String,
        val fallbackSignal: String,
    )

    fun attemptRefs(
        requestId: String,
        callRaw: ByteArray,
        admitted: Map<String, ByteArray>,
        written: Map<String, ByteArray>,
        attempt: JObj,
    ): AttemptArtifacts {
        val call = LJson.read(callRaw) as JObj
        val byId = LinkedHashMap<String, ByteArray>()
        val refs = LinkedHashMap<String, JObj?>()
        REF_NAMES.forEach { refs[it] = null }
        val callId = CallEnvelope.artifactId("call")
        refs["call"] = CallEnvelope.artifactRef(callId, callRaw)
        byId[callId] = callRaw
        for (k in listOf("event_body", "request", "snapshot")) {
            val ref = call[k] as JObj
            val id = str(ref["artifact_id"])!!
            byId[id] = admitted.getValue(id)
            if (k != "event_body") refs[k] = ref
        }
        val files = linkedMapOf(
            "retrieval" to "RETRIEVAL.json", "prompt" to "PROMPT.bin", "raw_output" to "RAW_OUTPUT.bin",
            "attempt" to "ATTEMPT.json", "validation" to "VALIDATION.json",
        )
        for ((k, name) in files) {
            val raw = written[name] ?: continue
            val id = CallEnvelope.artifactId(k)
            refs[k] = CallEnvelope.artifactRef(id, raw)
            byId[id] = raw
        }
        val fallback = str(attempt["fallback_signal"])!!
        val state = if (fallback == "blocked") "blocked" else str(attempt["generation_state"])!!
        if (state == "completed") {
            val draft = PhoneContract.canonicalBytes(plain(attempt["draft"]!!))
            val id = CallEnvelope.artifactId("draft")
            refs["draft"] = CallEnvelope.artifactRef(id, draft)
            byId[id] = draft
        }
        return AttemptArtifacts(call["event_body"] as JObj, refs, byId, state, fallback)
    }
}

/** blocked 레코드의 C 신뢰 상태(L `c_state`): 신원 · 시각 · 실행 위치 · 검증기 묶음 hash. 봉투에서 읽지 않는다. */
class CState(
    val requestId: String,
    val parentRequestId: String?,
    val eventId: String,
    val createdAt: String,
    val platform: String,
    val executionLocation: String,
    val validatorArtifactSha256: String,
)

/**
 * blocked 레코드 생산(L 설계 §2.5 규칙표, 065bee9 `build_blocked_record`).
 * - 봉투가 있으면 admission v0.2 를 돌린다. 봉투 신원 단계(4 · 5 · 6) 거부면 레코드를 만들지 않는다([Outcome.NoRecord]: 앱은 C 진단으로 남긴다).
 *   그 밖의 거부는 저장 사건의 신원을 확인한 뒤 레코드를 만든다. request · snapshot은 필수 역할 ID 인자로
 *   실제 제공한 artifact를 찾는다. ID가 null이거나 바이트가 없으면 null + `not_provided`.
 * - 저장 사건을 읽을 수 없거나 신원·판본이 다르면 후보를 만들지 않는다. 내부 call/event ID는 제공된 ID와 충돌하지 않게 고른다.
 * - 봉투가 없으면(C 파이프라인이 봉투 전에 저장 사건의 snapshot 파생에 실패) 세 Ref 를 null + `not_built` 로 둔다.
 * - 실행 Ref 여섯은 null + `not_run_admission_rejected`, `admission_error` = {admit 의 stage, code, reason}.
 * 받은 입력이 blocked 사례가 아니면(통과했거나 파생이 성공) [IllegalArgumentException].
 */
object BlockedRecord {
    sealed class Outcome {
        class Record(val bytes: ByteArray, val checkArtifacts: Map<String, ByteArray>) : Outcome()
        class NoRecord(val code: String, val stage: String) : Outcome()
    }

    fun build(
        state: CState,
        storedEvent: ByteArray,
        trustedPins: TrustedPins,
        classMap: org.nova508.ondevice.s1.explain.ClassMapArg,
        callRaw: ByteArray?,
        artifacts: Map<String, ByteArray>,
        usedRequestIds: Set<String>,
        phoneCallSchema: ContractSchema,
        requestArtifactId: String?,
        snapshotArtifactId: String?,
        /** 레코드 판. admission 의 요청 검사 본문도 이 판의 것을 쓴다. */
        edition: RecordEdition = RecordEdition.V02,
    ): Outcome {
        val presented = LinkedHashMap<String, ByteArray>()
        val error: StrictFailure
        val refs = LinkedHashMap<String, Pair<JsonValue, String?>>()
        if (callRaw == null) {
            error = try {
                SnapshotDeriver.derive(storedEvent, classMap, (trustedPins.classMap["name"] as JStr).value)
                throw IllegalArgumentException("pre-envelope path requires a snapshot derivation failure")
            } catch (e: StrictFailure) {
                e.restaged("admission")
            }
            for (name in LocalRecord.INPUT_REFS) refs[name] = JNull to LocalRecord.NOT_BUILT
        } else {
            when (val o = CallEnvelope.evaluate(callRaw, artifacts, trustedPins.asJson(), classMap, usedRequestIds, phoneCallSchema, edition)) {
                is AdmissionOutcome.Accepted -> throw IllegalArgumentException("admitted input is not a blocked case")
                is AdmissionOutcome.Rejected -> {
                    if (o.identity) return Outcome.NoRecord(o.failure.code, o.failure.stage)
                    error = o.failure
                }
            }
            val roles = mapOf("request" to requestArtifactId, "snapshot" to snapshotArtifactId)
            for (id in roles.values) if (id != null) artifacts[id]?.let { presented[id] = it }
            val callId = freeId("call", presented)
            presented[callId] = callRaw
            refs["call"] = CallEnvelope.artifactRef(callId, callRaw) to null
            for ((name, id) in roles) {
                val raw = if (id == null) null else artifacts[id]
                refs[name] = raw?.let { CallEnvelope.artifactRef(id!!, it) to null } ?: (JNull to LocalRecord.NOT_PROVIDED)
            }
        }
        val event = try { LJson.read(storedEvent) } catch (e: StrictFailure) {
            return Outcome.NoRecord(e.code, e.stage)
        }
        if (event !is JObj || event["event_id"] != JStr(state.eventId) || event["schema_version"] != JStr(S1Versions.EVENT)) {
            return Outcome.NoRecord(LCode.CROSS_REQUEST_REF.name, "admission")
        }
        val eventId = freeId("event", presented)
        val s = state
        val members = ArrayList<Pair<String, JsonValue>>()
        members += "schema_version" to JStr(edition.recordVersion)
        members += "request_id" to JStr(s.requestId)
        members += "parent_request_id" to (s.parentRequestId?.let { JStr(it) } ?: JNull)
        members += "parent_reason" to (if (s.parentRequestId == null) JStr("initial_attempt") else JNull)
        members += "event_id" to JStr(s.eventId)
        members += "event_schema_version" to JStr(S1Versions.EVENT)
        members += "event_body" to CallEnvelope.artifactRef(eventId, storedEvent)
        members += "server_body_sha256" to JNull
        members += "server_body_reason" to JStr("not_computed_offline")
        members += "snapshot_profile" to JStr(S1Versions.SNAPSHOT_PROFILE)
        members += "created_at" to JStr(s.createdAt)
        members += "platform" to JStr(s.platform)
        members += "execution_location" to JStr(s.executionLocation)
        members += "generator_mode" to JStr("synthetic_stub")
        members += "generator_location" to JStr("synthetic_local_stub")
        members += "model_sha256" to JNull
        members += "model_reason" to JStr("not_applicable_synthetic_stub")
        members += "validator_contract_ref" to JStr(edition.validatorContractRef)
        members += "validator_artifact_sha256" to JStr(s.validatorArtifactSha256)
        members += trustedPins.asJson().members
        members += "attempt_version" to JNull
        members += "validation_version" to JNull
        members += "terminal_state" to JStr("blocked")
        members += "admission_error" to J.obj("stage" to JStr(error.stage), "code" to JStr(error.code), "reason" to JStr(reasonText(error.reason)))
        members += "fallback_signal" to JStr("blocked")
        members += "storage_receipt_key" to JStr(s.requestId)
        for (name in LocalRecord.INPUT_REFS) {
            val (ref, reason) = refs.getValue(name)
            members += name to ref
            members += "${name}_reason" to (reason?.let { JStr(it) } ?: JNull)
        }
        for (name in LocalRecord.EXECUTION_REFS) {
            members += name to JNull
            members += "${name}_reason" to JStr(LocalRecord.NOT_RUN_REJECTED)
        }
        val check = LinkedHashMap<String, ByteArray>()
        check[eventId] = storedEvent
        check.putAll(presented)
        return Outcome.Record(PhoneContract.canonicalBytes(JObj(members)), check)
    }

    private fun freeId(preferred: String, presented: Map<String, ByteArray>): String {
        var candidate = preferred
        var suffix = 0
        while (candidate in presented) { suffix++; candidate = "$preferred.$suffix" }
        return candidate
    }

    /** `_reason_text`: 빈 사유는 `unspecified`, 엄격 UTF-8 로 쓸 수 없는 사유(외톨이 서로게이트)는 `reason_not_utf8_encodable`. */
    fun reasonText(reason: String): String {
        val text = reason.ifEmpty { "unspecified" }
        return try {
            org.nova508.ondevice.s1.json.CanonicalWriter.encodeUtf8(text)
            text
        } catch (_: org.nova508.ondevice.s1.S1CFailure) {
            "reason_not_utf8_encodable"
        }
    }
}

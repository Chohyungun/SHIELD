"""S1 phone contract v0.2: reader limits, canonical inputs, blocked records, manifest rules.

v0.1 (llm/s1_phone_contract.py) is imported, never edited. The snapshot projection
itself is unchanged (profile l-snapshot-token-preserving-v0.1); v0.2 only adds the
reader profile nova508.s1.json-reader.v1 in front of every JSON input it owns and the
admission/record/manifest rules fixed by 검증 규칙. The adopted core (b23d8dc) is
called as-is; raw-output parsing inside the core has no reader limits (S2 item).
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from llm import s1_phone_contract as v01
from llm.knowledge_adapter import StrictFailure, sha
from llm.statement_validation import request

READER_PROFILE = "nova508.s1.json-reader.v1"
MAX_DEPTH = 64
MAX_NUMBER_TOKEN = 64
MAX_EXPONENT_DIGITS = 4
SNAPSHOT_PROFILE = v01.SNAPSHOT_PROFILE
CALL_VERSION = "nova508.llm.s1-call.v0.2"
RECORD_VERSION = "nova508.llm.analysis-local-record.v0.2"
MANIFEST_VERSION = "nova508.llm.s1-goldens.v0.2"
SCHEMAS = Path(__file__).parent / "contracts/s1_v02"
PIN_NAMES = v01.PIN_NAMES
REF_NAMES = v01.REF_NAMES
INPUT_REFS = ("call", "request", "snapshot")
EXECUTION_REFS = ("retrieval", "prompt", "raw_output", "attempt", "validation", "draft")
NOT_PROVIDED, NOT_BUILT = "not_provided", "not_built"
NOT_RUN_REJECTED = "not_run_admission_rejected"
NOT_PRODUCED = "not_produced_in_attempt"
# Envelope identity steps: a record keyed by this request_id cannot be created.
IDENTITY_STEPS = frozenset({4, 5, 6})
CALL_KEYS = (
    "schema_version",
    "snapshot_profile",
    "request_id",
    "parent_request_id",
    "event_body",
    "request",
    "snapshot",
    *PIN_NAMES,
)
NUMBER_CHARS = frozenset("0123456789+-.eE")
CALENDAR = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})\.[0-9]{6}Z")

fail = v01.fail
canonical_bytes = v01.canonical_bytes
artifact_ref = v01.artifact_ref
IntegerToken = v01.IntegerToken


class AdmissionRejection(StrictFailure):
    """StrictFailure carrying the 1-based admission v0.2 step that rejected."""

    def __init__(self, code, reason, *, stage, step):
        super().__init__(code, reason, stage=stage)
        self.step = step


def prescan(text: str):
    """Reader limits on decoded text; strings are skipped. Violation: INVALID_JSON/parse."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if c in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                fail("INVALID_JSON", "reader limit: nesting depth", "parse")
        elif c in "]}":
            depth = max(0, depth - 1)
        elif c == "-" or "0" <= c <= "9":
            j = i
            while j < n and text[j] in NUMBER_CHARS:
                j += 1
            token = text[i:j]
            if len(token) > MAX_NUMBER_TOKEN:
                fail("INVALID_JSON", "reader limit: number token length", "parse")
            e = min((k for k in (token.find("e"), token.find("E")) if k >= 0), default=-1)
            if e >= 0:
                k = e + 1
                if k < len(token) and token[k] in "+-":
                    k += 1
                digits = 0
                while k < len(token) and "0" <= token[k] <= "9":
                    digits, k = digits + 1, k + 1
                if digits > MAX_EXPONENT_DIGITS:
                    fail("INVALID_JSON", "reader limit: exponent digits", "parse")
            i = j
            continue
        i += 1


def read_json(raw: bytes):
    """Reader v1: strict UTF-8 decode > limits > position-ordered v0.1 parse rules."""
    if type(raw) is not bytes:
        fail("TYPE_MISMATCH", "JSON bytes required", "parse")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        fail("INVALID_JSON", str(exc), "parse")
    prescan(text)
    return v01.parse_json(raw)


def validate_schema(value, name, *, stage="admission"):
    if name not in ("phone_call", "analysis_local_record", "golden_manifest"):
        raise ValueError("unknown contract schema")
    schema = json.loads((SCHEMAS / f"{name}.v0.2.schema.json").read_bytes())
    v01._schema(value, schema, stage)


def derive_snapshot(event_raw: bytes, *, class_map: dict, class_map_version: str) -> bytes:
    """Reader v1 limits, then the unchanged v0.1 projection (same profile, same bytes)."""
    if type(event_raw) is not bytes:
        fail("TYPE_MISMATCH", "JSON bytes required", "parse")
    try:
        text = event_raw.decode("utf-8")
    except UnicodeError as exc:
        fail("INVALID_JSON", str(exc), "parse")
    prescan(text)
    return v01.derive_snapshot(event_raw, class_map=class_map, class_map_version=class_map_version)


def _restage(exc, step):
    stage = "parse" if exc.stage == "parse" else "admission"
    raise AdmissionRejection(exc.code, exc.reason, stage=stage, step=step) from None


def admit(
    call_raw: bytes,
    *,
    artifacts: dict,
    trusted_pins: dict,
    class_map: dict,
    used_request_ids=frozenset(),
) -> dict:
    """Admission v0.2, 15 steps, first failure only (minispec 18 §2.7)."""
    step = 1

    def guard(action, at):
        nonlocal step
        step = at
        try:
            return action()
        except AdmissionRejection:
            raise
        except StrictFailure as exc:
            _restage(exc, at)

    stage = "admission"
    call = guard(lambda: read_json(call_raw), 1)
    guard(lambda: v01._closed(call, CALL_KEYS, stage), 2)

    def version():
        if call["schema_version"] != CALL_VERSION or call["snapshot_profile"] != SNAPSHOT_PROFILE:
            fail("UNSUPPORTED_VERSION", "unsupported call/profile", stage)

    guard(version, 3)
    guard(lambda: v01._uuid(call["request_id"], stage), 4)

    def parent():
        if call["parent_request_id"] is not None:
            v01._uuid(call["parent_request_id"], stage)
            if call["parent_request_id"] == call["request_id"]:
                fail("CROSS_REQUEST_REF", "parent cannot be self", stage)

    guard(parent, 5)

    def reuse():
        if call["request_id"] in used_request_ids:
            fail("UNKNOWN_ID", "request ID already used", stage)

    guard(reuse, 6)
    guard(lambda: validate_schema(call, "phone_call"), 7)

    def call_canonical():
        if canonical_bytes(call) != call_raw:
            fail("INPUT_INVALID", "call bytes are not canonical", stage)

    guard(call_canonical, 8)
    raw = guard(
        lambda: {
            k: v01._resolve(call[k], artifacts, stage) for k in ("event_body", "request", "snapshot")
        },
        9,
    )
    derived = guard(
        lambda: derive_snapshot(
            raw["event_body"],
            class_map=class_map,
            class_map_version=call["class_map_pin"]["name"],
        ),
        10,
    )

    def snapshot_equal():
        if derived != raw["snapshot"]:
            fail("SNAPSHOT_HASH_MISMATCH", "snapshot is not the exact event projection", stage)

    guard(snapshot_equal, 11)

    def request_canonical():
        if canonical_bytes(read_json(raw["request"])) != raw["request"]:
            fail("INPUT_INVALID", "request bytes are not canonical", stage)

    guard(request_canonical, 12)
    req = guard(
        lambda: request(
            raw["request"],
            raw["snapshot"],
            request_id=call["request_id"],
            class_map=class_map,
            kb=SimpleNamespace(
                manifest_sha256=call["bundle_pin"]["manifest_sha256"],
                policy=call["bundle_pin"]["approval_policy_ref"],
            ),
        ),
        13,
    )

    def inner_pin():
        if req["generation_config_sha256"] != call["generation_pin"]["policy_sha256"]:
            fail("BUNDLE_HASH_MISMATCH", "inner generation pin mismatch", stage)

    guard(inner_pin, 14)

    def external_pins():
        if (
            type(trusted_pins) is not dict
            or set(trusted_pins) != set(PIN_NAMES)
            or any(not v01._equal(call[k], trusted_pins[k]) for k in PIN_NAMES)
        ):
            fail("BUNDLE_HASH_MISMATCH", "external application pin mismatch", stage)

    guard(external_pins, 15)
    return {
        "request_id": call["request_id"],
        "event_id": req["event_id"],
        "event_body_bytes_sha256": sha(raw["event_body"]),
        "snapshot_sha256": sha(derived),
        "request_sha256": sha(raw["request"]),
    }


def _reason_text(value):
    text = str(value) or "unspecified"
    try:
        text.encode("utf-8")
    except UnicodeError:
        return "reason_not_utf8_encodable"
    return text


def build_blocked_record(
    *,
    c_state: dict,
    stored_event: bytes,
    trusted_pins: dict,
    class_map: dict,
    call_raw: bytes | None = None,
    artifacts: dict | None = None,
    used_request_ids=frozenset(),
):
    """Blocked record per gate G5 (minispec 18 §2.5). Returns (record_bytes, check_artifacts),
    or (None, error) when the rejection is an envelope-identity step (no L record).

    Identity and configuration come from C's trusted state (c_state, trusted_pins), the
    event body from C's stored bytes; call/request/snapshot Refs point at bytes actually
    presented to admission. Raises ValueError when the input is not a blocked case.
    """
    artifacts = dict(artifacts or {})
    presented = {}
    if call_raw is None:
        try:
            derive_snapshot(
                stored_event,
                class_map=class_map,
                class_map_version=trusted_pins["class_map_pin"]["name"],
            )
        except StrictFailure as exc:
            code, reason = exc.code, exc.reason
            stage = "parse" if exc.stage == "parse" else "admission"
        else:
            raise ValueError("pre-envelope path requires a snapshot derivation failure")
        refs = {name: (None, NOT_BUILT) for name in INPUT_REFS}
    else:
        try:
            admit(
                call_raw,
                artifacts=artifacts,
                trusted_pins=trusted_pins,
                class_map=class_map,
                used_request_ids=used_request_ids,
            )
        except AdmissionRejection as exc:
            if exc.step in IDENTITY_STEPS:
                return None, {"code": exc.code, "stage": exc.stage}
            code, reason, stage = exc.code, exc.reason, exc.stage
        else:
            raise ValueError("admitted input is not a blocked case")
        presented = {"call": call_raw}
        for name in ("request", "snapshot"):
            if type(artifacts.get(name)) is bytes:
                presented[name] = artifacts[name]
        refs = {
            name: (artifact_ref(name, presented[name]), None)
            if name in presented
            else (None, NOT_PROVIDED)
            for name in INPUT_REFS
        }
    s = c_state
    record = {
        "schema_version": RECORD_VERSION,
        "request_id": s["request_id"],
        "parent_request_id": s["parent_request_id"],
        "parent_reason": "initial_attempt" if s["parent_request_id"] is None else None,
        "event_id": s["event_id"],
        "event_schema_version": "nova508.inspection_event.v0.2",
        "event_body": artifact_ref("event", stored_event),
        "server_body_sha256": None,
        "server_body_reason": "not_computed_offline",
        "snapshot_profile": SNAPSHOT_PROFILE,
        "created_at": s["created_at"],
        "platform": s["platform"],
        "execution_location": s["execution_location"],
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "model_sha256": None,
        "model_reason": "not_applicable_synthetic_stub",
        "validator_contract_ref": "L:b23d8dc",
        "validator_artifact_sha256": s["validator_artifact_sha256"],
        **{k: trusted_pins[k] for k in PIN_NAMES},
        "attempt_version": None,
        "validation_version": None,
        "terminal_state": "blocked",
        "admission_error": {"stage": stage, "code": code, "reason": _reason_text(reason)},
        "fallback_signal": "blocked",
        "storage_receipt_key": s["request_id"],
    }
    for name in INPUT_REFS:
        record[name], record[name + "_reason"] = refs[name]
    for name in EXECUTION_REFS:
        record[name], record[name + "_reason"] = None, NOT_RUN_REJECTED
    check_artifacts = {"event": stored_event, **presented}
    return canonical_bytes(record), check_artifacts


def _calendar(value, stage):
    m = CALENDAR.fullmatch(value)
    if m is None:
        fail("TYPE_MISMATCH", "timestamp shape", stage)
    year, month, day, hour, minute, second = (int(x) for x in m.groups())
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if not (
        1 <= year <= 9999
        and 1 <= month <= 12
        and 1 <= day <= days[month - 1]
        and hour <= 23
        and minute <= 59
        and second <= 59
    ):
        fail("INPUT_INVALID", "invalid calendar timestamp", stage)


def validate_local_record(raw: bytes, *, artifacts: dict, sealed_raw: bytes | None = None):
    """Record check v0.2. Order: sealed > reader > schema > canonical > parent/receipt >
    platform > calendar > Ref integrity > event identity > blocked or ATTEMPT branch."""
    stage = "local_record"
    if sealed_raw is not None and raw != sealed_raw:
        fail("INPUT_INVALID", "sealed record is immutable", stage)
    record = read_json(raw)
    validate_schema(record, "analysis_local_record", stage=stage)
    if canonical_bytes(record) != raw:
        fail("INPUT_INVALID", "record bytes are not canonical", stage)
    r = v01._plain(record)
    if r["request_id"] == r["parent_request_id"]:
        fail("CROSS_REQUEST_REF", "parent cannot be self", stage)
    if r["storage_receipt_key"] != r["request_id"]:
        fail("CROSS_REQUEST_REF", "receipt key must be request ID", stage)
    if (r["platform"] == "jvm_test") != (r["execution_location"] == "test_process"):
        fail("INPUT_INVALID", "platform/location mismatch", stage)
    _calendar(r["created_at"], stage)
    resolved = {
        k: v01._resolve(r[k], artifacts, stage)
        for k in ("event_body", *REF_NAMES)
        if r[k] is not None
    }
    event = read_json(resolved["event_body"])
    if (
        type(event) is not dict
        or event.get("event_id") != r["event_id"]
        or event.get("schema_version") != r["event_schema_version"]
    ):
        fail("CROSS_REQUEST_REF", "record/event identity mismatch", stage)
    if r["attempt"] is None:
        # Blocked: integrity only. Admission already judged linkage; admission_error holds it.
        if (
            r["terminal_state"] != "blocked"
            or r["fallback_signal"] != "blocked"
            or r["admission_error"] is None
        ):
            fail("INPUT_INVALID", "record without ATTEMPT must be an admission block", stage)
        for name in EXECUTION_REFS:
            if r[name] is not None or r[name + "_reason"] != NOT_RUN_REJECTED:
                fail("INPUT_INVALID", "admission rejection cannot invent execution artifacts", stage)
        reasons = {name: r[name + "_reason"] for name in INPUT_REFS if r[name] is None}
        allowed = {"call": {NOT_BUILT}, "request": {NOT_PROVIDED, NOT_BUILT}}
        allowed["snapshot"] = allowed["request"]
        if any(v not in allowed[k] for k, v in reasons.items()):
            fail("INPUT_INVALID", "invalid blocked null reason", stage)
        if NOT_BUILT in reasons.values() and (
            set(reasons) != set(INPUT_REFS) or set(reasons.values()) != {NOT_BUILT}
        ):
            fail("INPUT_INVALID", "not_built applies to call, request and snapshot together", stage)
        return r
    for name in REF_NAMES:
        if r[name] is None and r[name + "_reason"] != NOT_PRODUCED:
            fail("INPUT_INVALID", "invalid attempt null reason: " + name, stage)
    if r["admission_error"] is not None or any(r[k] is None for k in INPUT_REFS):
        fail("INPUT_INVALID", "attempt requires admitted input references", stage)
    for name in ("request", "snapshot", "call"):
        doc = read_json(resolved[name])
        if type(doc) is not dict:
            fail("TYPE_MISMATCH", "linked object required", stage)
        key = "request_id" if name in ("request", "call") else "event_id"
        if doc.get(key) != r[key]:
            fail("CROSS_REQUEST_REF", "linked input identity mismatch", stage)
        if name == "request" and doc.get("event_id") != r["event_id"]:
            fail("CROSS_REQUEST_REF", "request/event identity mismatch", stage)
        if name == "request" and doc.get("event_snapshot_sha256") != r["snapshot"]["sha256"]:
            fail("BUNDLE_HASH_MISMATCH", "request/snapshot hash mismatch", stage)
        if name == "call":
            validate_schema(doc, "phone_call", stage=stage)
            for key in (*PIN_NAMES, "parent_request_id", "event_body", "request", "snapshot"):
                if key not in doc or not v01._equal(doc[key], r[key]):
                    fail("INPUT_INVALID", "call/record binding mismatch: " + key, stage)
    return _attempt_branch(r, resolved, stage)


def _attempt_branch(r, resolved, stage):
    """ATTEMPT/VALIDATION rules copied from v0.1 (s1_phone_contract.py:482-704) unchanged
    except reader v1 parsing. v0.1 is not edited; this is the v0.2 copy."""
    attempt = v01._plain(read_json(resolved["attempt"]))
    if type(attempt) is not dict:
        fail("TYPE_MISMATCH", "ATTEMPT object required", stage)
    required = {
        "schema",
        "request_id",
        "parent_request_id",
        "generator_mode",
        "generator_location",
        "generation_state",
        "first_output_valid",
        "raw_validity",
        "draft",
        "fallback_signal",
        "errors",
        "validation_checks",
        "input_sha256",
        "snapshot_sha256",
        "policy_sha256",
        "support_ledger_sha256",
        "validation_version",
        "timings",
        "memory",
        "measurement_reason",
        "token_counter_mode",
        "budget_status",
        "tokens",
        "raw_output_sha256",
        "no_output_reason",
    }
    audit_prefixes = (
        "prompt",
        "validation",
        "query",
        "retrieval_config",
        "retrieval_result",
        "index",
        "knowledge_manifest",
    )
    required.update(
        k for prefix in audit_prefixes for k in (prefix + "_sha256", prefix + "_reason")
    )
    if not required <= attempt.keys() or attempt.keys() - required - {"finish_reason"}:
        fail("TYPE_MISMATCH", "ATTEMPT v2 fields missing", stage)
    for key, expected in {
        "timings": None,
        "memory": None,
        "measurement_reason": "synthetic_not_device_measurement",
        "token_counter_mode": "injected_synthetic_counter_not_model_measurement",
        "budget_status": "proposal_not_resource_gate",
    }.items():
        if not v01._equal(attempt[key], expected):
            fail("INPUT_INVALID", "synthetic audit marker mismatch: " + key, stage)
    if type(attempt["tokens"]) is not dict or set(attempt["tokens"]) - {"input", "output"}:
        fail("TYPE_MISMATCH", "synthetic token counts required", stage)
    for count in attempt["tokens"].values():
        v01.integer(count, minimum=0, stage=stage)
    if "output" in attempt["tokens"] and "input" not in attempt["tokens"]:
        fail("INPUT_INVALID", "output counter without input counter", stage)
    for prefix in audit_prefixes:
        digest, reason = attempt[prefix + "_sha256"], attempt[prefix + "_reason"]
        if digest is None:
            if type(reason) is not str or not reason:
                fail("INPUT_INVALID", "missing audit hash reason: " + prefix, stage)
        elif (
            type(digest) is not str
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or reason is not None
        ):
            fail("INPUT_INVALID", "invalid audit hash/reason: " + prefix, stage)
    if attempt["index_sha256"] is not None:
        fail("INPUT_INVALID", "S1 has no embedding index", stage)
    if "retrieval" in resolved:
        retrieval = v01._plain(read_json(resolved["retrieval"]))
        if type(retrieval) is not dict:
            fail("TYPE_MISMATCH", "retrieval record required", stage)
        for prefix in ("query", "retrieval_config"):
            if (
                prefix not in retrieval
                or prefix + "_sha256" not in retrieval
                or sha(canonical_bytes(retrieval[prefix])) != attempt[prefix + "_sha256"]
                or retrieval[prefix + "_sha256"] != attempt[prefix + "_sha256"]
            ):
                fail("BUNDLE_HASH_MISMATCH", "retrieval identity mismatch: " + prefix, stage)
        if (
            attempt["knowledge_manifest_sha256"] != r["bundle_pin"]["manifest_sha256"]
            or attempt["retrieval_config_sha256"] != r["retrieval_pin"]["config_sha256"]
            or attempt["index_reason"] != "not_applicable_synthetic_id_order_no_embedding_index"
        ):
            fail("BUNDLE_HASH_MISMATCH", "retrieval pins/index reason mismatch", stage)
    elif any(
        attempt[p + "_sha256"] is not None
        for p in ("query", "retrieval_config", "knowledge_manifest")
    ):
        fail("INPUT_INVALID", "retrieval metadata without retrieval artifact", stage)
    if ("raw_output" in resolved) != ("finish_reason" in attempt):
        fail("INPUT_INVALID", "finish field presence must match actual output", stage)
    for field, value in {
        "schema": r["attempt_version"],
        "request_id": r["request_id"],
        "parent_request_id": r["parent_request_id"],
        "generator_mode": r["generator_mode"],
        "generator_location": r["generator_location"],
        "fallback_signal": r["fallback_signal"],
        "validation_version": r["validation_version"],
        "policy_sha256": r["generation_pin"]["policy_sha256"],
        "support_ledger_sha256": r["generation_pin"]["support_ledger_sha256"],
    }.items():
        if not v01._equal(attempt.get(field), value):
            fail("INPUT_INVALID", "ATTEMPT/record mismatch: " + field, stage)
    hash_fields = {
        "request": "input",
        "snapshot": "snapshot",
        "retrieval": "retrieval_result",
        "prompt": "prompt",
        "raw_output": "raw_output",
        "validation": "validation",
    }
    for name, prefix in hash_fields.items():
        expected = sha(resolved[name]) if name in resolved else None
        if prefix + "_sha256" not in attempt or attempt[prefix + "_sha256"] != expected:
            fail("BUNDLE_HASH_MISMATCH", "ATTEMPT artifact hash mismatch: " + name, stage)
        reason_key = {"raw_output": "no_output_reason"}.get(name, prefix + "_reason")
        if expected is None and (
            type(attempt.get(reason_key)) is not str or not attempt[reason_key]
        ):
            fail("INPUT_INVALID", "missing unexecuted reason: " + name, stage)
    checks = attempt["validation_checks"]
    v01._closed(checks, {"json", "schema", "references", "semantic_support"}, stage)
    if (
        any(v not in ("passed", "failed", "not_run") for v in checks.values())
        or type(attempt["first_output_valid"]) is not bool
        or type(attempt["errors"]) is not list
        or len(attempt["errors"]) > 1
    ):
        fail("INPUT_INVALID", "invalid first-error/check record", stage)
    if (
        attempt["generation_state"] not in ("completed", "failed", "cancelled")
        or attempt["raw_validity"] not in ("valid", "invalid", "not_assessed")
        or (not attempt["first_output_valid"] and len(attempt["errors"]) != 1)
    ):
        fail("INPUT_INVALID", "invalid terminal/error state", stage)
    for error in attempt["errors"]:
        v01._closed(error, {"code", "stage", "reason", "path", "statement_ref"}, stage)
        if (
            any(type(error[k]) is not str or not error[k] for k in ("code", "stage", "reason"))
            or error["path"] is not None
            or error["statement_ref"] is not None
        ):
            fail("INPUT_INVALID", "invalid legacy first-error shape", stage)
    state = "blocked" if attempt["fallback_signal"] == "blocked" else attempt["generation_state"]
    if r["terminal_state"] != state:
        fail("INPUT_INVALID", "terminal state mismatch", stage)
    if state == "completed":
        if (
            not attempt["first_output_valid"]
            or attempt["raw_validity"] != "valid"
            or attempt["errors"]
            or r["fallback_signal"] != "none"
            or any(
                k not in resolved
                for k in ("retrieval", "prompt", "raw_output", "validation", "draft")
            )
            or any(v != "passed" for v in checks.values())
        ):
            fail("INPUT_INVALID", "completion requires validated first output", stage)
        if canonical_bytes(attempt["draft"]) != resolved["draft"]:
            fail("BUNDLE_HASH_MISMATCH", "draft artifact/ATTEMPT mismatch", stage)
        draft = read_json(resolved["draft"])
        if (
            type(draft) is not dict
            or draft.get("request_id") != r["request_id"]
            or draft.get("event_id") != r["event_id"]
            or draft.get("event_snapshot_sha256") != r["snapshot"]["sha256"]
            or draft.get("retrieval_result_sha256") != r["retrieval"]["sha256"]
            or draft.get("schema_version") != "nova508.llm.statement-draft.proposal.v1"
            or draft.get("status") != "draft"
        ):
            fail("CROSS_REQUEST_REF", "draft identity mismatch", stage)
    elif attempt["first_output_valid"] or attempt["draft"] is not None or "draft" in resolved:
        fail("INPUT_INVALID", "failed/cancelled/blocked draft must be null", stage)
    if state == "failed" and r["fallback_signal"] != "template_requested":
        fail("INPUT_INVALID", "failed trusted attempt must request template", stage)
    if state == "cancelled" and (r["fallback_signal"] != "defer" or "validation" in resolved):
        fail("INPUT_INVALID", "cancel must defer before strict", stage)
    if "validation" in resolved:
        if any(k not in resolved for k in ("raw_output", "prompt", "retrieval")):
            fail("INPUT_INVALID", "validation requires executed raw/prompt/retrieval", stage)
        validation = v01._plain(read_json(resolved["validation"]))
        if type(validation) is not dict:
            fail("TYPE_MISMATCH", "VALIDATION object required", stage)
        ordered = [checks[k] for k in ("json", "schema", "references", "semantic_support")]
        valid_trace = ["passed"] * 4 if attempt["first_output_valid"] else None
        if valid_trace is None:
            allowed = [["passed"] * n + ["failed"] + ["not_run"] * (3 - n) for n in range(4)]
            if ordered not in allowed or attempt["raw_validity"] != "invalid":
                fail("INPUT_INVALID", "failed validation trace/raw validity mismatch", stage)
        elif ordered != valid_trace or attempt["raw_validity"] != "valid":
            fail("INPUT_INVALID", "successful validation trace/raw validity mismatch", stage)
        bindings = {
            "schema": r["validation_version"],
            "request_id": r["request_id"],
            "canonicalization": "utf8_sorted_keys_compact_no_ascii_escape_no_normalization_v1",
            "valid": attempt["first_output_valid"],
            "checks": checks,
            "errors": attempt["errors"],
            "validator_sha256": r["validator_artifact_sha256"],
        }
        for prefix in (
            "input",
            "snapshot",
            "prompt",
            "raw_output",
            "retrieval_result",
            "policy",
            "support_ledger",
        ):
            bindings[prefix + "_sha256"] = attempt[prefix + "_sha256"]
        if any(k not in validation or not v01._equal(validation[k], v) for k, v in bindings.items()):
            fail("INPUT_INVALID", "VALIDATION/ATTEMPT/implementation mismatch", stage)
    elif any(v != "not_run" for v in checks.values()):
        fail("INPUT_INVALID", "strict checks without validation artifact", stage)
    return r


def _bundle_key(case, files):
    key = []
    for name, path in sorted(case["inputs"].items()):
        if name.endswith("_expected"):
            continue
        key.append((name, sha(files[path])))
    return tuple(key)


def _result_blocks(value):
    if type(value) is dict:
        if "valid" in value and "primary_code" in value and "stage" in value:
            yield value
        for child in value.values():
            yield from _result_blocks(child)


def validate_manifest(raw: bytes, *, files: dict):
    """Generic v0.2 package check driven by the manifest's own `layers` rules."""
    stage = "manifest"
    manifest = read_json(raw)
    validate_schema(manifest, "golden_manifest", stage=stage)
    if canonical_bytes(manifest) != raw:
        fail("INPUT_INVALID", "manifest bytes are not canonical", stage)
    m = v01._plain(manifest)
    if set(files) != set(m["files"]):
        fail("INPUT_INVALID", "package file set mismatch", stage)
    for path, ref in m["files"].items():
        p = PurePosixPath(path)
        if (
            not path
            or p.is_absolute()
            or str(p) != path
            or ".." in p.parts
            or "\\" in path
            or ":" in path
            or "\x00" in path
        ):
            fail("INPUT_INVALID", "safe relative POSIX file path required", stage)
        data = files[path]
        if type(data) is not bytes or sha(data) != ref["sha256"] or len(data) != ref["size_bytes"]:
            fail("BUNDLE_HASH_MISMATCH", "package byte integrity mismatch", stage)
    ids = [case["case_id"] for case in m["cases"]]
    if len(ids) != len(set(ids)):
        fail("UNKNOWN_ID", "duplicate case ID", stage)
    seen = {}
    for case in m["cases"]:
        layer = m["layers"].get(case["layer"])
        if layer is None or case["profile"] not in m["profiles"]:
            fail("UNKNOWN_ID", "case layer/profile not declared", stage)
        if case["mutation_of"] is not None and case["mutation_of"] not in ids:
            fail("UNKNOWN_ID", "unknown mutation parent", stage)
        names = set(case["inputs"])
        if not set(layer["inputs_required"]) <= names or names - set(
            layer["inputs_required"]
        ) - set(layer["inputs_optional"]):
            fail("INPUT_INVALID", "case inputs do not match layer rule", stage)
        if any(p not in files for p in case["inputs"].values()):
            fail("INPUT_INVALID", "case input missing from package", stage)
        if set(case["expected"]) != set(layer["expected_fields"]):
            fail("INPUT_INVALID", "expected fields do not match layer rule", stage)
        for block in _result_blocks(case["expected"]):
            if block["valid"] != (block["primary_code"] is None and block["stage"] is None):
                fail("INPUT_INVALID", "expected result/code/stage contradiction", stage)
            if not block["valid"] and (block["primary_code"] is None or block["stage"] is None):
                fail("INPUT_INVALID", "failed case needs first code and stage", stage)
        for name in names:
            if name == "controls" or name == "c_state":
                doc = read_json(files[case["inputs"][name]])
                refs = doc.get("artifact_files", {}) if type(doc) is dict else None
                if type(refs) is not dict or any(p not in files for p in refs.values()):
                    fail("INPUT_INVALID", "controls reference files outside package", stage)
        bundle = (case["layer"], _bundle_key(case, files))
        if bundle in seen:
            fail("INPUT_INVALID", "same input bundle in one layer: " + seen[bundle], stage)
        seen[bundle] = case["case_id"]
    return m

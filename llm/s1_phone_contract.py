"""S1 phase 1, pure byte contracts. No knowledge loading, generation or persistence.

E v0.2 validation belongs to C's event boundary. derive_snapshot validates the
projection it consumes; it is NOT a replacement for E's full event validator.
All trust arguments are application-owned, never decoded from model output.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from llm.knowledge_adapter import StrictFailure, sha
from llm.statement_validation import HOLD_REASONS, FloatToken, identifier, request

MAX_INTEGER = 2**53 - 1
SNAPSHOT_PROFILE = "l-snapshot-token-preserving-v0.1"
CALL_VERSION = "nova508.llm.s1-call.v0.1"
RECORD_VERSION = "nova508.llm.analysis-local-record.v0.1"
SCHEMAS = Path(__file__).parent / "contracts/s1"
PIN_NAMES = ("bundle_pin", "class_map_pin", "generation_pin", "retrieval_pin", "fixture_pin")
REF_NAMES = (
    "call",
    "request",
    "snapshot",
    "retrieval",
    "prompt",
    "raw_output",
    "attempt",
    "validation",
    "draft",
)
INT_PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")
NUMBER_PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")


class IntegerToken(str):
    """An integer lexeme, including -0. Never converted via float/Double."""


def fail(code, reason, stage):
    raise StrictFailure(code, reason, stage=stage)


def parse_json(raw: bytes):
    """Same close-object duplicate/nonfinite ordering as b23d8dc; retain integers too.

    Integer range checks follow parsing, so a later parser error is not hidden
    by an earlier out-of-range integer. Bounds apply at the consuming layer.
    """
    if type(raw) is not bytes:
        fail("TYPE_MISMATCH", "JSON bytes required", "parse")

    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                fail("DUPLICATE_JSON_KEY", key, "parse")
            result[key] = value
        return result

    def invalid(value):
        fail("NONFINITE_NUMBER", value, "parse")

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_int=IntegerToken,
            parse_float=FloatToken,
            parse_constant=invalid,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        fail("INVALID_JSON", str(exc), "parse")


def integer(value, *, minimum=-MAX_INTEGER, maximum=MAX_INTEGER, stage="admission"):
    if type(value) is IntegerToken:
        if not INT_PATTERN.fullmatch(value):
            fail("TYPE_MISMATCH", "integer token required", stage)
        digits = value.lstrip("-")
        limit = str(MAX_INTEGER)
        if len(digits) > len(limit) or (len(digits) == len(limit) and digits > limit):
            fail("TYPE_MISMATCH", "integer outside interoperable range", stage)
        value = int(value)
    if type(value) is not int or abs(value) > MAX_INTEGER:
        fail("TYPE_MISMATCH", "exact bounded integer required", stage)
    if not minimum <= value <= maximum:
        fail("INPUT_INVALID", "integer outside field range", stage)
    return value


def canonical_bytes(value) -> bytes:
    """Sorted code-point keys, compact UTF-8, exact numeric lexemes, no final LF."""

    def write(item):
        if type(item) is IntegerToken:
            integer(item, stage="canonical")
            return str(item)
        if type(item) is FloatToken:
            if not NUMBER_PATTERN.fullmatch(item):
                fail("TYPE_MISMATCH", "JSON number token required", "canonical")
            return str(item)
        if type(item) is int:
            return str(integer(item, stage="canonical"))
        if item is None or type(item) in (bool, str):
            return json.dumps(item, ensure_ascii=False, allow_nan=False)
        if type(item) is list:
            return "[" + ",".join(write(v) for v in item) + "]"
        if type(item) is dict and all(type(k) is str for k in item):
            return "{" + ",".join(write(k) + ":" + write(item[k]) for k in sorted(item)) + "}"
        fail("TYPE_MISMATCH", "unsupported canonical value (no Python float)", "canonical")

    try:
        return write(value).encode("utf-8")
    except UnicodeError as exc:
        fail("INVALID_JSON", str(exc), "canonical")


def _plain(value):
    if type(value) is IntegerToken:
        return integer(value)
    if type(value) is dict:
        return {k: _plain(v) for k, v in value.items()}
    if type(value) is list:
        return [_plain(v) for v in value]
    return value


def _equal(a, b):
    # bool must not compare equal to 1; tokens must not masquerade as strings.
    try:
        if type(a) is IntegerToken:
            a = integer(a)
        if type(b) is IntegerToken:
            b = integer(b)
    except StrictFailure:
        return False
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _closed(value, keys, stage):
    if type(value) is not dict or set(value) != set(keys):
        fail("TYPE_MISMATCH", "closed object keys required", stage)


def _uuid(value, stage):
    try:
        identifier(value)
    except StrictFailure as exc:
        fail(exc.code, exc.reason, stage)


def _schema(value, rule, stage, path="$"):
    """Validator for the exact standard JSON Schema subset used by our 3 files.

    This is not a general JSON Schema engine. Schema keyword coverage is tested.
    Semantic cross-artifact checks are separate and cannot be done by JSON Schema.
    """

    def reject():
        fail("TYPE_MISMATCH", "schema mismatch at " + path, stage)

    if "anyOf" in rule:
        for child in rule["anyOf"]:
            try:
                _schema(value, child, stage, path)
                break
            except StrictFailure:
                pass
        else:
            reject()
    if "const" in rule and not _equal(value, rule["const"]):
        reject()
    if "enum" in rule and not any(_equal(value, x) for x in rule["enum"]):
        reject()
    kind = rule.get("type")
    types = {
        "null": value is None,
        "boolean": type(value) is bool,
        "string": type(value) is str,
        "object": type(value) is dict,
        "array": type(value) is list,
        "integer": type(value) in (int, IntegerToken),
    }
    if kind and not types[kind]:
        reject()
    if kind == "integer":
        number = integer(value, stage=stage)
        if not rule.get("minimum", -MAX_INTEGER) <= number <= rule.get("maximum", MAX_INTEGER):
            reject()
    if type(value) is str:
        if len(value) < rule.get("minLength", 0):
            reject()
        if "pattern" in rule and re.fullmatch(rule["pattern"], value) is None:
            reject()
    if type(value) is dict:
        props = rule.get("properties", {})
        if set(rule.get("required", ())) - value.keys():
            reject()
        extra = value.keys() - props.keys()
        if extra and rule.get("additionalProperties") is False:
            reject()
        for key in sorted(value):
            child = props.get(key, rule.get("additionalProperties", {}))
            if isinstance(child, dict):
                _schema(value[key], child, stage, path + "." + key)
    if type(value) is list:
        if len(value) < rule.get("minItems", 0):
            reject()
        for i, item in enumerate(value):
            _schema(item, rule.get("items", {}), stage, f"{path}[{i}]")
    for child in rule.get("allOf", ()):
        _schema(value, child, stage, path)
    if "if" in rule:
        try:
            _schema(value, rule["if"], stage, path)
            branch = "then"
        except StrictFailure:
            branch = "else"
        _schema(value, rule.get(branch, {}), stage, path)


def validate_schema(value, name, *, stage="admission"):
    if name not in ("phone_call", "analysis_local_record", "golden_manifest"):
        raise ValueError("unknown contract schema")
    schema = json.loads((SCHEMAS / f"{name}.v0.1.schema.json").read_bytes())
    _schema(value, schema, stage)


def _decimal(value, stage):
    if type(value) in (int, IntegerToken):
        return Decimal(integer(value, stage=stage))
    if type(value) is not FloatToken or not NUMBER_PATTERN.fullmatch(value):
        fail("TYPE_MISMATCH", "numeric token required", stage)
    try:
        result = Decimal(value)
    except InvalidOperation:
        fail("INPUT_INVALID", "unsupported decimal exponent", stage)
    if not result.is_finite():
        fail("INPUT_INVALID", "finite decimal required", stage)
    return result


def derive_snapshot(event_raw: bytes, *, class_map: dict, class_map_version: str) -> bytes:
    """Project E-validated event bytes; independently validate consumed fields.

    Does not check excluded E fields (capture/image/device/delivery etc.). C must
    validate the complete E v0.2 event before calling. Negative x/y within E's
    0.5px tolerance are retained here; legacy L request() rejects them later.
    """
    stage = "snapshot"
    event = parse_json(event_raw)
    if (
        type(event) is not dict
        or not {"schema_version", "event_id", "model", "detections", "hold"} <= event.keys()
    ):
        fail("INPUT_INVALID", "event projection fields missing", stage)
    if event["schema_version"] != "nova508.inspection_event.v0.2":
        fail("UNSUPPORTED_VERSION", "event v0.2 required", stage)
    _uuid(event["event_id"], stage)
    if (
        type(event["model"]) is not dict
        or event["model"].get("class_map_version") != class_map_version
    ):
        fail("INPUT_INVALID", "event class map version mismatch", stage)
    if (
        type(class_map) is not dict
        or not class_map
        or any(type(k) is not int or type(v) is not int for k, v in class_map.items())
    ):
        fail("TYPE_MISMATCH", "application-owned integer class map required", stage)
    for k, v in class_map.items():
        integer(k, minimum=0, maximum=100000, stage=stage)
        integer(v, minimum=0, maximum=2**31 - 1, stage=stage)
    hold = event["hold"]
    _closed(hold, {"flag", "reasons"}, stage)
    if (
        type(hold["flag"]) is not bool
        or type(hold["reasons"]) is not list
        or any(type(x) is not str or x not in HOLD_REASONS for x in hold["reasons"])
        or len(hold["reasons"]) != len(set(hold["reasons"]))
        or hold["flag"] != bool(hold["reasons"])
    ):
        fail("INPUT_INVALID", "invalid original hold", stage)
    if type(event["detections"]) is not list:
        fail("INPUT_INVALID", "detections array required", stage)
    observations = []
    for i, det in enumerate(event["detections"]):
        _closed(det, {"class_index", "category_id", "score", "bbox_xywh"}, stage)
        ci = integer(det["class_index"], minimum=0, maximum=100000, stage=stage)
        cat = integer(det["category_id"], minimum=0, maximum=2**31 - 1, stage=stage)
        if class_map.get(ci) != cat:
            fail("INPUT_INVALID", "detection/class map mismatch", stage)
        box = det["bbox_xywh"]
        if type(box) is not list or len(box) != 4:
            fail("TYPE_MISMATCH", "bbox must have four numeric tokens", stage)
        score = _decimal(det["score"], stage)
        coords = [_decimal(x, stage) for x in box]
        if not 0 <= score <= 1 or min(coords[:2]) < Decimal("-0.5") or min(coords[2:]) <= 0:
            fail("INPUT_INVALID", "event projection numeric range", stage)
        observations.append({"detection_index": i, **det})
    return canonical_bytes(
        {"event_id": event["event_id"], "observations": observations, "hold": hold}
    )


def artifact_ref(artifact_id: str, raw: bytes) -> dict:
    if type(raw) is not bytes:
        raise TypeError("artifact bytes required")
    return {"artifact_id": artifact_id, "sha256": sha(raw), "size_bytes": len(raw)}


def _resolve(ref, artifacts, stage):
    raw = artifacts.get(ref["artifact_id"])
    if type(raw) is not bytes:
        fail("INPUT_INVALID", "artifact bytes unavailable", stage)
    if sha(raw) != ref["sha256"] or len(raw) != integer(ref["size_bytes"], minimum=0, stage=stage):
        fail("BUNDLE_HASH_MISMATCH", "artifact bytes/hash/size mismatch", stage)
    return raw


def admit(
    call_raw: bytes,
    *,
    artifacts: dict,
    trusted_pins: dict,
    class_map: dict,
    used_request_ids=frozenset(),
) -> dict:
    """Pure admission after C's E validation. No bundle loading or ID reservation.

    Caller must atomically reserve the new ID when persisting. Unit control pins
    can test equality, but an admitted envelope does not certify a D bundle.
    Order: envelope/IDs, artifact integrity, event/projection/request, external pins.
    """
    stage = "admission"
    call = parse_json(call_raw)
    _closed(
        call,
        {
            "schema_version",
            "snapshot_profile",
            "request_id",
            "parent_request_id",
            "event_body",
            "request",
            "snapshot",
            *PIN_NAMES,
        },
        stage,
    )
    if call["schema_version"] != CALL_VERSION or call["snapshot_profile"] != SNAPSHOT_PROFILE:
        fail("UNSUPPORTED_VERSION", "unsupported call/profile", stage)
    _uuid(call["request_id"], stage)
    if call["parent_request_id"] is not None:
        _uuid(call["parent_request_id"], stage)
        if call["parent_request_id"] == call["request_id"]:
            fail("CROSS_REQUEST_REF", "parent cannot be self", stage)
    if call["request_id"] in used_request_ids:
        fail("UNKNOWN_ID", "request ID already used", stage)
    validate_schema(call, "phone_call")
    raw = {k: _resolve(call[k], artifacts, stage) for k in ("event_body", "request", "snapshot")}
    try:
        derived = derive_snapshot(
            raw["event_body"],
            class_map=class_map,
            class_map_version=call["class_map_pin"]["name"],
        )
    except StrictFailure as exc:
        fail(exc.code, exc.reason, "parse" if exc.stage == "parse" else stage)
    if derived != raw["snapshot"]:
        fail("SNAPSHOT_HASH_MISMATCH", "snapshot is not the exact event projection", stage)
    try:
        req = request(
            raw["request"],
            raw["snapshot"],
            request_id=call["request_id"],
            class_map=class_map,
            kb=SimpleNamespace(
                manifest_sha256=call["bundle_pin"]["manifest_sha256"],
                policy=call["bundle_pin"]["approval_policy_ref"],
            ),
        )
    except StrictFailure as exc:
        fail(exc.code, exc.reason, "parse" if exc.stage == "parse" else stage)
    if req["generation_config_sha256"] != call["generation_pin"]["policy_sha256"]:
        fail("BUNDLE_HASH_MISMATCH", "inner generation pin mismatch", stage)
    if (
        type(trusted_pins) is not dict
        or set(trusted_pins) != set(PIN_NAMES)
        or any(not _equal(call[k], trusted_pins[k]) for k in PIN_NAMES)
    ):
        fail("BUNDLE_HASH_MISMATCH", "external application pin mismatch", stage)
    return {
        "request_id": call["request_id"],
        "event_id": req["event_id"],
        "event_body_bytes_sha256": sha(raw["event_body"]),
        "snapshot_sha256": sha(derived),
        "request_sha256": sha(raw["request"]),
    }


def validate_local_record(raw: bytes, *, artifacts: dict, sealed_raw: bytes | None = None):
    """Check logical record and referenced evidence; no persistence/receipt claims.

    sealed_raw is the prior immutable version, if one exists. C supplies actual
    artifact bytes; a Ref's mere presence never proves successful validation.
    """
    stage = "local_record"
    if sealed_raw is not None and raw != sealed_raw:
        fail("INPUT_INVALID", "sealed record is immutable", stage)
    record = parse_json(raw)
    validate_schema(record, "analysis_local_record", stage=stage)
    r = _plain(record)
    if r["request_id"] == r["parent_request_id"]:
        fail("CROSS_REQUEST_REF", "parent cannot be self", stage)
    if r["storage_receipt_key"] != r["request_id"]:
        fail("CROSS_REQUEST_REF", "receipt key must be request ID", stage)
    if (r["platform"] == "jvm_test") != (r["execution_location"] == "test_process"):
        fail("INPUT_INVALID", "platform/location mismatch", stage)
    try:
        datetime.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        fail("INPUT_INVALID", "invalid calendar timestamp", stage)
    resolved = {
        k: _resolve(r[k], artifacts, stage) for k in ("event_body", *REF_NAMES) if r[k] is not None
    }
    event = parse_json(resolved["event_body"])
    if (
        type(event) is not dict
        or event.get("event_id") != r["event_id"]
        or event.get("schema_version") != r["event_schema_version"]
    ):
        fail("CROSS_REQUEST_REF", "record/event identity mismatch", stage)
    for name in ("request", "snapshot", "call"):
        if name in resolved:
            doc = parse_json(resolved[name])
            if type(doc) is not dict:
                fail("TYPE_MISMATCH", "linked object required", stage)
            key = "request_id" if name in ("request", "call") else "event_id"
            if doc.get(key) != r[key]:
                fail("CROSS_REQUEST_REF", "linked input identity mismatch", stage)
            if name == "request" and doc.get("event_id") != r["event_id"]:
                fail("CROSS_REQUEST_REF", "request/event identity mismatch", stage)
            if (
                name == "request"
                and r["snapshot"] is not None
                and doc.get("event_snapshot_sha256") != r["snapshot"]["sha256"]
            ):
                fail("BUNDLE_HASH_MISMATCH", "request/snapshot hash mismatch", stage)
            if name == "call":
                validate_schema(doc, "phone_call", stage=stage)
                for key in (*PIN_NAMES, "parent_request_id", "event_body", "request", "snapshot"):
                    if key not in doc or not _equal(doc[key], r[key]):
                        fail("INPUT_INVALID", "call/record binding mismatch: " + key, stage)
    if "attempt" not in resolved:
        if (
            r["terminal_state"] != "blocked"
            or r["fallback_signal"] != "blocked"
            or r["admission_error"] is None
            or any(
                k in resolved for k in ("retrieval", "prompt", "raw_output", "validation", "draft")
            )
        ):
            fail("INPUT_INVALID", "admission rejection cannot invent execution artifacts", stage)
        return r
    if r["admission_error"] is not None or any(
        k not in resolved for k in ("call", "request", "snapshot")
    ):
        fail("INPUT_INVALID", "attempt requires admitted input references", stage)
    attempt = _plain(parse_json(resolved["attempt"]))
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
        if not _equal(attempt[key], expected):
            fail("INPUT_INVALID", "synthetic audit marker mismatch: " + key, stage)
    if type(attempt["tokens"]) is not dict or set(attempt["tokens"]) - {"input", "output"}:
        fail("TYPE_MISMATCH", "synthetic token counts required", stage)
    for count in attempt["tokens"].values():
        integer(count, minimum=0, stage=stage)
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
        retrieval = _plain(parse_json(resolved["retrieval"]))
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
        if not _equal(attempt.get(field), value):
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
    _closed(checks, {"json", "schema", "references", "semantic_support"}, stage)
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
        _closed(error, {"code", "stage", "reason", "path", "statement_ref"}, stage)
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
        draft = parse_json(resolved["draft"])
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
        validation = _plain(parse_json(resolved["validation"]))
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
        if any(k not in validation or not _equal(validation[k], v) for k, v in bindings.items()):
            fail("INPUT_INVALID", "VALIDATION/ATTEMPT/implementation mismatch", stage)
    elif any(v != "not_run" for v in checks.values()):
        fail("INPUT_INVALID", "strict checks without validation artifact", stage)
    return r


def validate_manifest(raw: bytes, *, files: dict):
    """Validate a complete phase-1 package supplied as bytes, without opening paths."""
    stage = "manifest"
    manifest = parse_json(raw)
    validate_schema(manifest, "golden_manifest", stage=stage)
    m = _plain(manifest)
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
    for case in m["cases"]:
        if case["mutation_of"] is not None and case["mutation_of"] not in ids:
            fail("UNKNOWN_ID", "unknown mutation parent", stage)
        required_inputs = {
            "snapshot": {"event"},
            "admission": {"call", "unit_controls"},
            "json_parse": {"raw"},
            "integer_boundary": {"raw"},
        }[case["layer"]]
        if not required_inputs <= case["inputs"].keys() or any(
            p not in files for p in case["inputs"].values()
        ):
            fail("INPUT_INVALID", "case input missing from package", stage)
        expected = case["expected"]
        if expected["valid"] != (expected["primary_code"] is None and expected["stage"] is None):
            fail("INPUT_INVALID", "expected result/code/stage contradiction", stage)
        if not expected["valid"] and (
            expected["primary_code"] is None or expected["stage"] is None
        ):
            fail("INPUT_INVALID", "failed case needs first code and stage", stage)
        if case["layer"] == "admission":
            controls = parse_json(files[case["inputs"]["unit_controls"]])
            if (
                type(controls) is not dict
                or type(controls.get("artifact_files")) is not dict
                or any(p not in files for p in controls["artifact_files"].values())
            ):
                fail("INPUT_INVALID", "unit controls reference files outside package", stage)
    return m

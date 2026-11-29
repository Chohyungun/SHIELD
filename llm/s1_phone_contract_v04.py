"""Sibling contract: record v0.3, unchanged call v0.2 and audit v2."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from llm import s1_phone_contract as v01
from llm.knowledge_adapter import StrictFailure, sha
from llm.s1_phone_contract_v02 import (
    CALL_KEYS,
    CALL_VERSION,
    EXECUTION_REFS,
    IDENTITY_STEPS,
    INPUT_REFS,
    NOT_BUILT,
    NOT_PRODUCED,
    NOT_PROVIDED,
    NOT_RUN_REJECTED,
    PIN_NAMES,
    REF_NAMES,
    SNAPSHOT_PROFILE,
    AdmissionRejection,
    _attempt_branch,
    _bundle_key,
    _calendar,
    _reason_text,
    _restage,
    _result_blocks,
    artifact_ref,
    canonical_bytes,
    derive_snapshot,
    fail,
    read_json,
    validate_schema,
)
from llm.statement_validation_r2 import request

RECORD_VERSION = "nova508.llm.analysis-local-record.v0.3"
RECORD_SCHEMA = Path(__file__).parent / "contracts/s1_r2/analysis_local_record.v0.3.schema.json"

MANIFEST_SCHEMA = Path(__file__).parent / "contracts/s1_v02/golden_manifest.v0.4.schema.json"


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


def _free_id(preferred, presented):
    candidate, suffix = preferred, 0
    while candidate in presented:
        suffix += 1
        candidate = preferred + "." + str(suffix)
    return candidate


def build_blocked_record(
    *,
    request_artifact_id: str | None,
    snapshot_artifact_id: str | None,
    c_state: dict,
    validator_contract_ref: str,
    stored_event: bytes,
    trusted_pins: dict,
    class_map: dict,
    call_raw: bytes | None = None,
    artifacts: dict | None = None,
    used_request_ids=frozenset(),
):
    """Successor to v0.2 build_blocked_record; wire record version is v0.3.

    Required role IDs refer to the supplied artifact map, independently of call bytes.
    None means that role was not supplied. Return (None, error) for rejected envelope
    identity or an unreadable/unbound stored event; never return an invalid event record.
    """
    for aid in (request_artifact_id, snapshot_artifact_id):
        if aid is not None and type(aid) is not str:
            raise TypeError("role artifact ID must be a string or None")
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
        roles = {"request": request_artifact_id, "snapshot": snapshot_artifact_id}
        for name, aid in roles.items():
            if aid is not None and type(artifacts.get(aid)) is bytes:
                presented[aid] = artifacts[aid]
        call_id = _free_id("call", presented)
        presented[call_id] = call_raw
        refs = {"call": (artifact_ref(call_id, call_raw), None)}
        for name, aid in roles.items():
            refs[name] = ((artifact_ref(aid, artifacts[aid]), None)
                          if aid is not None and type(artifacts.get(aid)) is bytes
                          else (None, NOT_PROVIDED))
    try:
        event = read_json(stored_event)
    except StrictFailure as exc:
        return None, {"code": exc.code, "stage": exc.stage}
    if (type(event) is not dict or event.get("event_id") != c_state["event_id"]
            or event.get("schema_version") != "nova508.inspection_event.v0.2"):
        return None, {"code": "CROSS_REQUEST_REF", "stage": "admission"}
    event_id = _free_id("event", presented)
    s = c_state
    record = {
        "schema_version": RECORD_VERSION,
        "request_id": s["request_id"],
        "parent_request_id": s["parent_request_id"],
        "parent_reason": "initial_attempt" if s["parent_request_id"] is None else None,
        "event_id": s["event_id"],
        "event_schema_version": "nova508.inspection_event.v0.2",
        "event_body": artifact_ref(event_id, stored_event),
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
        "validator_contract_ref": validator_contract_ref,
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
    check_artifacts = {event_id: stored_event, **presented}
    return canonical_bytes(record), check_artifacts



def validate_manifest(raw: bytes, *, files: dict):
    """Successor manifest checker; only the dataset enum comes from schema v0.3."""
    stage = "manifest"
    manifest = read_json(raw)
    v01._schema(manifest, json.loads(MANIFEST_SCHEMA.read_bytes()), stage)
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


def validate_local_record(raw: bytes, *, artifacts: dict, sealed_raw: bytes | None = None):
    """Record check v0.3. Order: sealed > reader > schema > canonical > parent/receipt >
    platform > calendar > Ref integrity > event identity > blocked or ATTEMPT branch."""
    stage = "local_record"
    if sealed_raw is not None and raw != sealed_raw:
        fail("INPUT_INVALID", "sealed record is immutable", stage)
    record = read_json(raw)
    v01._schema(record, json.loads(RECORD_SCHEMA.read_bytes()), stage)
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

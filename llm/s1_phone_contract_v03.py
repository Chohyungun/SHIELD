"""Review supplement to the v0.2 contract; all wire contracts remain unchanged."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from llm import s1_phone_contract as v01
from llm.knowledge_adapter import StrictFailure, sha
from llm.s1_phone_contract_v02 import (
    EXECUTION_REFS,
    IDENTITY_STEPS,
    INPUT_REFS,
    NOT_BUILT,
    NOT_PROVIDED,
    NOT_RUN_REJECTED,
    PIN_NAMES,
    RECORD_VERSION,
    SNAPSHOT_PROFILE,
    AdmissionRejection,
    _bundle_key,
    _reason_text,
    _result_blocks,
    admit,
    artifact_ref,
    canonical_bytes,
    derive_snapshot,
    fail,
    read_json,
)

MANIFEST_SCHEMA = Path(__file__).parent / "contracts/s1_v02/golden_manifest.v0.3.schema.json"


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
    stored_event: bytes,
    trusted_pins: dict,
    class_map: dict,
    call_raw: bytes | None = None,
    artifacts: dict | None = None,
    used_request_ids=frozenset(),
):
    """Successor to v0.2 build_blocked_record; wire record version stays v0.2.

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

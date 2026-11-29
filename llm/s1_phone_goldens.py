"""Offline phase-1 fixture producer. Writes only a new directory; no runtime bundle.

Admission controls below are explicit unit-test metadata with hashes of real
synthetic control bytes, NOT D bundle/policy/support deployment pins. Phase 2
knowledge/raw-output/strict/runtime cases are absent, not filled with placeholders.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.s1_phone_contract import (
    CALL_VERSION,
    SNAPSHOT_PROFILE,
    admit,
    artifact_ref,
    canonical_bytes,
    derive_snapshot,
    integer,
    parse_json,
    validate_schema,
)
from llm.statement_validation import parse as core_parse

ROOT = Path(__file__).resolve().parents[1]
DATASET = "s1-phone-phase1-v0.1"
L_COMMIT = "b23d8dc2bfd1221934ed555286c752ab93bc09e4"
D_COMMIT = "adea206aef9808386cfee07f853d50ceb816d057"
EVENT_ID = "11111111-1111-4111-8111-111111111111"
REQUEST_ID = "22222222-2222-4222-8222-222222222222"
MAP_NAME = "e01-scratch-nc1-v1"
MAP_SHA = "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"


def hand_snapshot(count=1, hold=False, *, score="0.750", x="-0.0", ci="0"):
    """Independent hand-specified bytes; never calls the production projection/writer."""
    detections = [
        '{"bbox_xywh":['
        + x
        + ',2.0,3E+0,4.000],"category_id":302,"class_index":'
        + ci
        + ',"detection_index":'
        + str(i)
        + ',"score":'
        + score
        + "}"
        for i in range(count)
    ]
    flag, reasons = ("true", '["overexposed"]') if hold else ("false", "[]")
    return (
        '{"event_id":"'
        + EVENT_ID
        + '","hold":{"flag":'
        + flag
        + ',"reasons":'
        + reasons
        + '},"observations":['
        + ",".join(detections)
        + "]}"
    ).encode()


def synthetic_event(count=1, hold=False, *, score="0.750", x="-0.0", ci="0"):
    """Full synthetic E-shaped source. Not C producer bytes (those are phase 2)."""
    base = {
        "schema_version": "nova508.inspection_event.v0.2",
        "event_id": EVENT_ID,
        "data_origin": "synthetic",
        "site": {"site_id": "SYN-L-phase1", "kind": "virtual"},
        "device": {"device_id": "SYN-L-unit", "model": None, "app_version": "SYN-phase1"},
        "capture": {
            "captured_at": "2026-11-16T00:00:00.000000Z",
            "source": "synthetic",
            "time_basis": "synthetic",
            "zone_id": "SYN-zone",
            "source_ref": "SYN-frame",
        },
        "image": {
            "sha256": sha(b"synthetic-image-metadata-only"),
            "width": 640,
            "height": 480,
            "content_type": "image/jpeg",
            "bytes": 1234,
        },
        "model": {
            "model_id": "SYN-no-model",
            "model_version": "SYN-phase1",
            "artifact_sha256": sha(b"synthetic-no-model-execution"),
            "precision": "fp32",
            "input_size": [640, 640],
            "runtime": "synthetic",
            "delegate": "cpu",
            "class_map_version": MAP_NAME,
        },
        "postprocess": {"score_threshold": 0, "nms_iou": 1, "max_det": 300},
        "hold": {"flag": hold, "reasons": ["overexposed"] if hold else []},
        "transfer": {"policy": "metadata", "uploads": []},
        "delivery": {"attempt": 1, "mode": "realtime", "sent_at": None},
    }
    # Literal insertion preserves source numeric spellings; no float constructor.
    det = (
        '{"class_index":'
        + ci
        + ',"category_id":302,"score":'
        + score
        + ',"bbox_xywh":['
        + x
        + ",2.0,3E+0,4.000]}"
    )
    return encoded(base)[:-1] + b',"detections":[' + ",".join([det] * count).encode() + b"]}"


def unit_admission(count=1, hold=False):
    """Synthetic pin equality controls only; no actual knowledge files are invented."""
    control = lambda name: sha(
        encoded({"purpose": "phase1_unit_control_not_deployment", "name": name})
    )
    pins = {
        "bundle_pin": {
            "manifest_sha256": control("bundle-metadata"),
            "approval_policy_ref": "SYN-unit-equality-only",
            "purpose": "phone_distribution",
            "allow_synthetic": True,
        },
        "class_map_pin": {"name": MAP_NAME, "file_sha256": MAP_SHA},
        "generation_pin": {
            "schema": "nova508.llm.statement-s1.v1",
            "policy_sha256": control("generation-metadata"),
            "support_ledger_sha256": control("support-metadata"),
        },
        "retrieval_pin": {
            "schema": "nova508.llm.synthetic-retrieval.v2",
            "config_sha256": control("retrieval-metadata"),
            "common_concepts": ["GEN"],
        },
        "fixture_pin": {
            "manifest_sha256": control("selector-metadata"),
            "case_id": "SYN-unit-control-only",
        },
    }
    event, snap = synthetic_event(count, hold), hand_snapshot(count, hold)
    req = {
        "schema_version": "nova508.phone_analysis.proposal.v1",
        "request_id": REQUEST_ID,
        "event_id": EVENT_ID,
        "task": "report",
        "question": "[합성] 단위 입력",
        "event_snapshot_sha256": sha(snap),
        "observations": parse_json(snap)["observations"],
        "hold": parse_json(snap)["hold"],
        "context": {
            k: {"value": None, "origin": "unknown"}
            for k in (
                "substrate",
                "coating_product",
                "inspection_area",
                "exposure",
                "process_stage",
                "depth_observation",
            )
        },
        "evidence_policy": "synthetic_fixture",
        "bundle_ref": {
            "manifest_sha256": pins["bundle_pin"]["manifest_sha256"],
            "approval_policy_ref": pins["bundle_pin"]["approval_policy_ref"],
            "synthetic": True,
        },
        "generation_config_sha256": pins["generation_pin"]["policy_sha256"],
    }
    artifacts = {"event": event, "snapshot": snap, "request": canonical_bytes(req)}
    call = {
        "schema_version": CALL_VERSION,
        "snapshot_profile": SNAPSHOT_PROFILE,
        "request_id": REQUEST_ID,
        "parent_request_id": None,
        **{
            k: artifact_ref(a, artifacts[a])
            for k, a in (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request"))
        },
        **pins,
    }
    return call, artifacts, copy.deepcopy(pins)


def observe(action):
    try:
        value = action()
        return {"valid": True, "primary_code": None, "stage": None}, value
    except StrictFailure as exc:
        return {"valid": False, "primary_code": exc.code, "stage": exc.stage}, None


def _d_integer_oracle(snapshot, values):
    snapshot = Path(snapshot).resolve()
    pin = json.loads((snapshot.parent / "D_SNAPSHOT.json").read_bytes())
    config = json.loads((ROOT / "configs/llm/statement_s1.json").read_bytes())
    if pin["commit"] != D_COMMIT or sha(encoded(pin["files"])) != config["d_snapshot_sha256"]:
        raise ValueError("D snapshot manifest pin mismatch")
    for item in pin["files"]:
        raw = (snapshot / item["path"]).read_bytes()
        if sha(raw) != item["sha256"] or len(raw) != item["size"]:
            raise ValueError("D snapshot source mismatch: " + item["path"])
    script = """import json,sys
from server.report.knowledge_v1_validation import canonical,KnowledgeV1Error
out=[]
for value in json.loads(sys.stdin.read()):
    try:
        raw=canonical({"n":value})
        out.append({"valid":True,"primary_code":None,"stage":None,"canonical":raw.decode()})
    except KnowledgeV1Error as exc:
        out.append({"valid":False,"primary_code":exc.code,"stage":"knowledge","canonical":None})
print(json.dumps(out))
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(snapshot))
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        input=json.dumps(values),
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=snapshot,
    )
    return json.loads(result.stdout), {
        "D/" + x["path"]: x["sha256"]
        for x in pin["files"]
        if x["path"].startswith("server/report/knowledge_v1")
    }


def build_phase1(destination: Path, *, d_snapshot: Path):
    """Refuse any existing destination; generate reproducibly from explicit sources."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    values = [2**53 - 2, 2**53 - 1, 2**53, -(2**53 - 2), -(2**53 - 1), -(2**53), 0]
    d_results, d_hashes = _d_integer_oracle(d_snapshot, values)
    # Pin the accepted L oracle instead of silently accepting a changed implementation.
    for name in ("llm/statement_validation.py", "llm/knowledge_adapter.py"):
        pinned = subprocess.run(
            ["git", "show", f"{L_COMMIT}:{name}"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        if (ROOT / name).read_bytes() != pinned:
            raise ValueError("accepted L source changed: " + name)
    blobs, cases = {}, []

    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("fixture path collision")
        blobs[path] = raw
        return path

    def add(
        cid,
        layer,
        inputs,
        expected,
        *,
        manual=True,
        oracle="manual_contract",
        snapshot=None,
        canonical=None,
        mutation=None,
        guards=None,
        detail=None,
    ):
        case = {
            "case_id": cid,
            "layer": layer,
            "profile": "e01_phone_demo"
            if layer in ("snapshot", "admission")
            else "parser_boundary",
            "inputs": inputs,
            "guards": guards or {},
            "mutation_of": mutation,
            "expected": {
                **expected,
                "snapshot_sha256": sha(snapshot) if snapshot else None,
                "canonical_sha256": sha(canonical) if canonical is not None else None,
                "draft_sha256": None,
                "first_output_valid": None,
                "not_run_reason": "phase1_no_generation",
                "manual": manual,
                "oracle": oracle,
                "error_detail": detail,
            },
        }
        cases.append(case)

    yes = {"valid": True, "primary_code": None, "stage": None}
    for n in range(4):
        for held in (False, True):
            cid = f"SNAP_E01_{n}_hold_{int(held)}"
            raw, expected = synthetic_event(n, held), hand_snapshot(n, held)
            add(
                cid,
                "snapshot",
                {
                    "event": put(f"{cid}/event.json", raw),
                    "snapshot_expected": put(f"{cid}/snapshot.json", expected),
                },
                yes,
                snapshot=expected,
                guards={"detection_count": n, "hold": held},
            )
    # 4 detections are valid snapshots. Stub guard rejection belongs to phase 2.
    for label, kwargs in [
        ("integer_negative_zero", {"ci": "-0"}),
        ("float_spelling", {"score": "7.5E-1"}),
        ("negative_xy_E_tolerance", {"x": "-0.25"}),
        ("four_detections_snapshot_only", {"count": 4}),
    ]:
        cid = "SNAP_" + label
        raw, expected = synthetic_event(**kwargs), hand_snapshot(**kwargs)
        add(
            cid,
            "snapshot",
            {
                "event": put(f"{cid}/event.json", raw),
                "snapshot_expected": put(f"{cid}/snapshot.json", expected),
            },
            yes,
            snapshot=expected,
        )
    base = synthetic_event()
    variants = [
        ("whitespace", b" \n" + base.replace(b",", b", ") + b"\n", None),
        ("excluded_capture", base.replace(b"SYN-frame", b"SYN-other-frame"), None),
        ("score_outside", base.replace(b"0.750", b"1.001"), "INPUT_INVALID"),
        ("class_decimal", base.replace(b'"class_index":0', b'"class_index":0.0'), "TYPE_MISMATCH"),
        ("class_bool", base.replace(b'"class_index":0', b'"class_index":true'), "TYPE_MISMATCH"),
        ("class_upper", base.replace(b'"class_index":0', b'"class_index":100001'), "INPUT_INVALID"),
        (
            "category_int32",
            base.replace(b'"category_id":302', b'"category_id":2147483648'),
            "INPUT_INVALID",
        ),
        (
            "integer_overflow",
            base.replace(b'"category_id":302', b'"category_id":9007199254740992'),
            "TYPE_MISMATCH",
        ),
        ("hold_contradiction", base.replace(b'"flag":false', b'"flag":true'), "INPUT_INVALID"),
    ]
    for label, raw, code in variants:
        cid = "SNAP_" + label
        exp = {"valid": code is None, "primary_code": code, "stage": "snapshot" if code else None}
        inputs = {"event": put(f"{cid}/event.json", raw)}
        snapshot = hand_snapshot() if code is None else None
        if snapshot:
            inputs["snapshot_expected"] = put(f"{cid}/snapshot.json", snapshot)
        add(cid, "snapshot", inputs, exp, snapshot=snapshot, mutation="SNAP_E01_1_hold_0")

    admission_cases = [
        "valid",
        "parent_self",
        "reuse",
        "version",
        "extra_key",
        "missing_ref",
        "bytes_tamper",
        "size_tamper",
        "snapshot_tamper",
        "request_float_rewrite",
        "request_cross_id",
        "request_hold_rewrite",
        "context_fabricated",
        "pin_mismatch",
        "inner_generation_pin",
        "negative_xy",
        "keys_before_bytes",
        "artifact_before_snapshot",
        "snapshot_before_pin",
        "duplicate_call",
    ]
    for label in admission_cases:
        call, artifacts, trust = unit_admission()
        code, stage, used = None, None, []
        if label == "parent_self":
            call["parent_request_id"] = REQUEST_ID
            code = "CROSS_REQUEST_REF"
        elif label == "reuse":
            used = [REQUEST_ID]
            code = "UNKNOWN_ID"
        elif label == "version":
            call["schema_version"] = "unsupported"
            code = "UNSUPPORTED_VERSION"
        elif label in ("extra_key", "keys_before_bytes"):
            call["extra"] = None
            artifacts["event"] = b"tampered"
            code = "TYPE_MISMATCH"
        elif label == "missing_ref":
            del artifacts["event"]
            code = "INPUT_INVALID"
        elif label in ("bytes_tamper", "artifact_before_snapshot"):
            artifacts["event"] += b" "
            artifacts["snapshot"] = b"{}"
            code = "BUNDLE_HASH_MISMATCH"
        elif label == "size_tamper":
            call["event_body"]["size_bytes"] += 1
            code = "BUNDLE_HASH_MISMATCH"
        elif label in ("snapshot_tamper", "snapshot_before_pin"):
            artifacts["snapshot"] += b" "
            call["snapshot"] = artifact_ref("snapshot", artifacts["snapshot"])
            call["fixture_pin"]["case_id"] = "SYN-wrong-control"
            code = "SNAPSHOT_HASH_MISMATCH"
        elif label in (
            "request_float_rewrite",
            "request_cross_id",
            "request_hold_rewrite",
            "context_fabricated",
            "inner_generation_pin",
        ):
            req = parse_json(artifacts["request"])
            if label == "request_float_rewrite":
                artifacts["request"] = artifacts["request"].replace(b"0.750", b"0.75")
                code = "NUMERIC_REWRITE"
            else:
                if label == "request_cross_id":
                    req["request_id"] = EVENT_ID
                    code = "CROSS_REQUEST_REF"
                elif label == "request_hold_rewrite":
                    req["hold"] = {"flag": True, "reasons": ["blur"]}
                    code = "HOLD_RELEASE"
                elif label == "context_fabricated":
                    req["context"]["substrate"] = {"value": "SYN-steel", "origin": "unknown"}
                    code = "INPUT_INVALID"
                else:
                    req["generation_config_sha256"] = sha(b"SYN-wrong-generation-control")
                    code = "BUNDLE_HASH_MISMATCH"
                artifacts["request"] = canonical_bytes(req)
            call["request"] = artifact_ref("request", artifacts["request"])
        elif label == "pin_mismatch":
            call["fixture_pin"]["case_id"] = "SYN-wrong-control"
            code = "BUNDLE_HASH_MISMATCH"
        elif label == "negative_xy":
            artifacts["event"] = synthetic_event(x="-0.25")
            artifacts["snapshot"] = hand_snapshot(x="-0.25")
            req = parse_json(artifacts["request"])
            req.update(
                observations=parse_json(artifacts["snapshot"])["observations"],
                event_snapshot_sha256=sha(artifacts["snapshot"]),
            )
            artifacts["request"] = canonical_bytes(req)
            for k, a in (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request")):
                call[k] = artifact_ref(a, artifacts[a])
            code = "INPUT_INVALID"
        call_raw = canonical_bytes(call)
        if label == "duplicate_call":
            call_raw = call_raw[:-1] + b',"schema_version":"duplicate"}'
            code, stage = "DUPLICATE_JSON_KEY", "parse"
        cid = "ADM_" + label
        payload = {
            "trusted_pins": trust,
            "class_map": [{"class_index": 0, "category_id": 302}],
            "used_request_ids": used,
            "artifact_files": {k: put(f"{cid}/{k}.json", v) for k, v in artifacts.items()},
            "scope": "unit_control_not_D_bundle_validation",
        }
        add(
            cid,
            "admission",
            {
                "call": put(f"{cid}/call.json", call_raw),
                "unit_controls": put(f"{cid}/controls.json", encoded(payload)),
            },
            {
                "valid": code is None,
                "primary_code": code,
                "stage": (stage or "admission") if code else None,
            },
            snapshot=artifacts.get("snapshot") if code is None else None,
            mutation=None if label == "valid" else "ADM_valid",
        )

    parser_cases = [
        ("numbers", b'{"b":0.750,"a":-0}', b'{"a":-0,"b":0.750}'),
        ("unicode", '{"b":"한글/\\n","a":true}'.encode(), '{"a":true,"b":"한글/\\n"}'.encode()),
        ("null", b"null", b"null"),
        ("duplicate", b'{"a":1,"a":1}', None),
        ("nested_before_outer", b'{"a":0,"a":1,"n":{"b":0,"b":1}}', None),
        ("outer_after_nested", b'{"a":0,"n":{"b":0},"a":1}', None),
        ("nonfinite_before_close", b'{"a":0,"a":1,"n":NaN}', None),
        ("syntax_before_close", b'{"a":0,"a":1,}', None),
        ("closed_duplicate_before_tail", b'{"a":0,"a":1} trailing', None),
        ("closed_duplicate_before_nan", b'[{"a":0,"a":1},NaN]', None),
        ("utf8_before_duplicate", b'{"a":0,"a":1,"b":"\xff"}', None),
        ("nan", b"NaN", None),
        ("infinity", b"Infinity", None),
        ("minus_infinity", b"-Infinity", None),
        ("trailing", b"{} {}", None),
        ("fence", b"```json\n{}\n```", None),
        ("bom", b"\xef\xbb\xbf{}", None),
        ("large_integer_before_duplicate", b'{"n":9007199254740992,"a":0,"a":1}', None),
    ]
    for label, raw, canonical in parser_cases:
        result, _ = observe(lambda raw=raw: core_parse(raw))
        detail = None
        try:
            core_parse(raw)
        except StrictFailure as exc:
            if exc.code == "DUPLICATE_JSON_KEY":
                detail = exc.reason
        cid = "JSON_" + label
        inputs = {"raw": put(f"{cid}/input.bin", raw)}
        if canonical is not None:
            inputs["canonical_expected"] = put(f"{cid}/canonical.json", canonical)
        add(
            cid,
            "json_parse",
            inputs,
            result,
            oracle="L_b23d8dc_parse",
            canonical=canonical,
            manual=canonical is not None,
            detail=detail,
        )
    for i, (value, result) in enumerate(zip(values, d_results, strict=True)):
        cid = f"INT_{i}"
        raw = encoded({"n": value})
        expected = {k: result[k] for k in ("valid", "primary_code", "stage")}
        canonical = result["canonical"].encode() if result["canonical"] is not None else None
        add(
            cid,
            "integer_boundary",
            {"raw": put(f"{cid}/input.json", raw)},
            expected,
            manual=False,
            oracle="D_adea206_canonical",
            canonical=canonical,
        )
    sources = [
        "llm/statement_validation.py",
        "llm/knowledge_adapter.py",
        "llm/s1_phone_contract.py",
        "llm/s1_phone_goldens.py",
    ] + [str(p.relative_to(ROOT)) for p in sorted((ROOT / "llm/contracts/s1").glob("*.json"))]
    manifest = {
        "schema_version": "nova508.llm.s1-goldens.v0.1",
        "dataset_version": DATASET,
        "synthetic": True,
        "deployment": "test_resources_only_not_app_assets",
        "oracles": {
            "L_commit": L_COMMIT,
            "D_commit": D_COMMIT,
            "source_files": {**{p: sha((ROOT / p).read_bytes()) for p in sources}, **d_hashes},
        },
        "profiles": ["e01_phone_demo", "parser_boundary"],
        "files": {
            p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())
        },
        "cases": cases,
    }
    validate_schema(manifest, "golden_manifest", stage="manifest")
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (destination / "manifest.json").write_bytes(encoded(manifest))
    return manifest


def run_case(case, root):
    """Actual L observation; expected fields are never read to choose an output."""
    root = Path(root)
    inputs = case["inputs"]
    read = lambda key: (root / inputs[key]).read_bytes()
    layer = case["layer"]
    if layer == "snapshot":
        result, raw = observe(
            lambda: derive_snapshot(read("event"), class_map={0: 302}, class_map_version=MAP_NAME)
        )
        result["snapshot_sha256"] = sha(raw) if raw is not None else None
    elif layer == "admission":
        control = json.loads(read("unit_controls"))
        artifacts = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, out = observe(
            lambda: admit(
                read("call"),
                artifacts=artifacts,
                trusted_pins=control["trusted_pins"],
                class_map={r["class_index"]: r["category_id"] for r in control["class_map"]},
                used_request_ids=frozenset(control["used_request_ids"]),
            )
        )
        result["snapshot_sha256"] = out["snapshot_sha256"] if out else None
    elif layer == "json_parse":
        result, value = observe(lambda: parse_json(read("raw")))
        result["canonical_sha256"] = sha(canonical_bytes(value)) if result["valid"] else None
        result["error_detail"] = None
        try:
            parse_json(read("raw"))
        except StrictFailure as exc:
            if exc.code == "DUPLICATE_JSON_KEY":
                result["error_detail"] = exc.reason
    elif layer == "integer_boundary":
        value = parse_json(read("raw"))
        result, _ = observe(lambda: integer(value["n"], stage="canonical"))
        if not result["valid"]:
            # Compare L's exact bound with the D canonical layer, not L's code namespace.
            result.update(primary_code="K_SCHEMA", stage="knowledge")
        result["canonical_sha256"] = sha(canonical_bytes(value)) if result["valid"] else None
    else:
        raise ValueError("phase 2 layer is not implemented")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d-snapshot", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_phase1(args.output, d_snapshot=args.d_snapshot)
    print(
        json.dumps(
            {
                "dataset_version": DATASET,
                "cases": len(manifest["cases"]),
                "manifest_sha256": sha((args.output / "manifest.json").read_bytes()),
            }
        )
    )


if __name__ == "__main__":
    main()

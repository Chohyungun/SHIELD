"""Offline producer of package s1-phone-phase1-v0.2 (new directory only, never overwrites).

Expectations come from llm.s1_phone_expect_v02 (stdlib-only literals) or from oracle calls of
the adopted core b23d8dc (parse) and 지식 모듈 adea206 (canonical integers). Contract implementations
(v0.1 and v0.2) are used here only to build input bytes and, in run_case, to observe.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
from pathlib import Path

from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_expect_v02 as expect
from llm.knowledge_adapter import StrictFailure, sha
from llm.s1_phone_goldens import D_COMMIT, L_COMMIT, _d_integer_oracle
from llm.statement_validation import parse as core_parse

ROOT = Path(__file__).resolve().parents[1]
DATASET = "s1-phone-phase1-v0.2"
DEFAULT_OUTPUT = ROOT / "tests/llm/fixtures/s1_phone_p1_v02"
SOURCES = (
    "llm/statement_validation.py",
    "llm/knowledge_adapter.py",
    "llm/s1_phone_contract.py",
    "llm/s1_phone_contract_v02.py",
    "llm/s1_phone_expect_v02.py",
    "llm/s1_phone_goldens_v02.py",
    "llm/contracts/s1_v02/phone_call.v0.2.schema.json",
    "llm/contracts/s1_v02/analysis_local_record.v0.2.schema.json",
    "llm/contracts/s1_v02/golden_manifest.v0.2.schema.json",
    "llm/contracts/s1_v02/unicode14_nd.json",
    "llm/contracts/s1_v02/python311_isspace.json",
)
READER = {
    "profile": v02.READER_PROFILE,
    "max_depth": v02.MAX_DEPTH,
    "max_number_token_chars": v02.MAX_NUMBER_TOKEN,
    "max_exponent_digits": v02.MAX_EXPONENT_DIGITS,
    "violation": "INVALID_JSON/parse",
    "order": "utf8_decode>limits>position_ordered_parse",
}
RESULT = ["valid", "primary_code", "stage"]
LAYERS = {
    "snapshot": {
        "execute": "event 를 읽기 v1 로 읽고 v0.1 투영(l-snapshot-token-preserving-v0.1)을 한다. "
        "class_map = controls.class_map 의 {class_index: category_id}, class_map_version = "
        "controls.class_map_version. 읽기 실패 stage parse, 그 밖 snapshot",
        "inputs_required": ["event", "controls"],
        "inputs_optional": ["snapshot_expected"],
        "expected_fields": [*RESULT, "snapshot_sha256"],
        "compare": "네 필드 동등. 수용이면 결과 바이트가 snapshot_expected 바이트와 같다",
    },
    "admission": {
        "execute": "admit v0.2(15단계, 첫 실패만). controls: artifact_files(artifact_id → 파일), "
        "trusted_pins, class_map, used_request_ids. 읽기 실패 stage parse, 그 밖 admission",
        "inputs_required": ["call", "controls"],
        "inputs_optional": [],
        "expected_fields": [*RESULT, "snapshot_sha256", "event_body_bytes_sha256", "request_sha256"],
        "compare": "여섯 필드 동등. 수용일 때만 세 sha 가 있다",
    },
    "json_parse": {
        "execute": "raw 를 읽기 v1 로 읽고 수용이면 정규 직렬화한다. 첫 실패가 결과(stage parse 또는 canonical)",
        "inputs_required": ["raw"],
        "inputs_optional": ["canonical_expected"],
        "expected_fields": [*RESULT, "error_detail", "canonical_sha256"],
        "compare": "error_detail 은 DUPLICATE_JSON_KEY 일 때 해독된 키 문자열, 그 밖 null. "
        "canonical_sha256 은 수용일 때만",
    },
    "integer_boundary": {
        "execute": 'raw = {"n": 정수}. l_namespace: 읽기 v1 → n 에 L 정수 규칙(±(2^53−1), stage '
        "canonical) → 정규 직렬화. d_namespace: 지식 모듈 adea206 canonical({\"n\": n}) 의 결과. 소비자는 "
        "자기 namespace 만 대조한다. namespace 사이 변환 규칙은 없다",
        "inputs_required": ["raw"],
        "inputs_optional": [],
        "expected_fields": ["l_namespace", "d_namespace"],
        "compare": "각 namespace 블록 {valid, primary_code, stage, canonical_sha256} 동등",
    },
    "blocked_record": {
        "execute": "call 이 있으면 admission 층과 같이 admit v0.2 를 돌린다. 봉투 신원 단계(4 "
        "request_id UUID, 5 부모 UUID · 부모 = 자기, 6 재사용) 거부면 레코드를 만들지 않는다. 그 밖 "
        "거부는 G5 규칙으로 blocked 레코드를 만든다: 신원 · created_at · platform · validator 는 "
        "c_state, pin 다섯은 controls.trusted_pins, event_body 는 stored_event(artifact_id event), "
        "call · request · snapshot Ref 는 admission 에 건넨 바이트(artifact_id call · request · "
        "snapshot, 없으면 null + not_provided), 실행 Ref 여섯은 null + not_run_admission_rejected, "
        "admission_error = {stage: admit 의 stage, code, reason}. call 이 없으면 stored_event 의 "
        "snapshot 파생 실패(읽기 실패 parse, 그 밖 admission)로 세 Ref 를 null + not_built 로 둔다. "
        "만든 레코드를 local_record 검사 v0.2 로 검사한다(artifact: event, call, request, snapshot)",
        "inputs_required": ["controls", "c_state", "stored_event"],
        "inputs_optional": ["call", "record_expected"],
        "expected_fields": ["created", *RESULT[1:], "projection_sha256", "record_check"],
        "compare": "created, primary_code, stage 동등. projection = 레코드에서 admission_error.reason "
        "키를 지운 객체의 정규 바이트, 그 sha256 동등(reason 은 대조하지 않는다). record_check = 만든 "
        "레코드의 검사 결과 {valid, primary_code, stage}. created = false 면 둘 다 null",
    },
    "local_record": {
        "execute": "레코드 검사 v0.2: 봉인 불변 → 읽기 v1 → schema v0.2 → 정규 바이트 → 부모 · "
        "receipt → platform → 달력 → Ref 무결성 → 사건 신원 → blocked 또는 ATTEMPT 분기. "
        "artifacts = controls.artifact_files, sealed = 이전 봉인 바이트(있을 때)",
        "inputs_required": ["record", "controls"],
        "inputs_optional": ["sealed"],
        "expected_fields": RESULT,
        "compare": "세 필드 동등",
    },
}
PROFILES = {
    "e01_phone_demo": {
        "purpose": "E01 폰 경로의 바이트 계약. pin 은 단위 대조값(SYN-unit-equality-only)이며 D "
        "묶음 · 정책 · 지지표 배포 pin 이 아니다",
        "class_map_pin": {"name": expect.MAP_NAME, "file_sha256": expect.MAP_SHA},
    },
    "parser_boundary": {"purpose": "JSON 읽기 · 정규 직렬화 · 정수 경계", "class_map_pin": None},
}


def observe(action):
    try:
        value = action()
        return {"valid": True, "primary_code": None, "stage": None}, value
    except StrictFailure as exc:
        return {"valid": False, "primary_code": exc.code, "stage": exc.stage}, None


def class_map_of(rows):
    return {row["class_index"]: row["category_id"] for row in rows}


def request_doc(snap: bytes, pins, *, request_id=expect.REQUEST_ID, question=expect.QUESTION):
    s = v01.parse_json(snap)
    return {
        "schema_version": "nova508.phone_analysis.proposal.v1",
        "request_id": request_id,
        "event_id": s["event_id"],
        "task": "report",
        "question": question,
        "event_snapshot_sha256": sha(snap),
        "observations": s["observations"],
        "hold": s["hold"],
        "context": {k: {"value": None, "origin": "unknown"} for k in expect.CONTEXT_KEYS},
        "evidence_policy": "synthetic_fixture",
        "bundle_ref": {
            "manifest_sha256": pins["bundle_pin"]["manifest_sha256"],
            "approval_policy_ref": pins["bundle_pin"]["approval_policy_ref"],
            "synthetic": True,
        },
        "generation_config_sha256": pins["generation_pin"]["policy_sha256"],
    }


def envelope(artifacts, pins, version=v02.CALL_VERSION):
    return {
        "schema_version": version,
        "snapshot_profile": v02.SNAPSHOT_PROFILE,
        "request_id": expect.REQUEST_ID,
        "parent_request_id": None,
        **{
            k: v01.artifact_ref(a, artifacts[a])
            for k, a in (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request"))
        },
        **copy.deepcopy(pins),
    }


def _other(value: str) -> str:
    if re.fullmatch("[0-9a-f]{64}", value):
        return ("1" if value[0] == "0" else "0") + value[1:]
    return value + "-other"


def admission_inputs(cid):
    """(call_raw, artifacts, trusted_pins, used_request_ids) for one admission case."""
    pins = expect.unit_pins()
    trust = copy.deepcopy(pins)
    snap = expect.BASE_SNAPSHOT
    req = request_doc(snap, pins)
    art = {"event": expect.STORED_EVENT, "snapshot": snap, "request": v01.canonical_bytes(req)}
    call, used, raw = envelope(art, pins), [], None
    label = cid.split("_", 1)[1]

    def set_request(doc):
        art["request"] = v01.canonical_bytes(doc)
        call["request"] = v01.artifact_ref("request", art["request"])

    def set_ref(name, key):
        call[key] = v01.artifact_ref(name, art[name])

    if label in ("parent_self", "order_parent_self_vs_reuse"):
        call["parent_request_id"] = expect.REQUEST_ID
    if label in ("reuse", "order_parent_self_vs_reuse"):
        used = [expect.REQUEST_ID]
    if label in ("version", "order_keys_vs_version"):
        call["schema_version"] = "unsupported"
    if label in ("extra_key", "keys_before_bytes", "order_keys_vs_version"):
        call["extra"] = None
    if label == "keys_before_bytes":
        art["event"] = b"tampered"
    if label == "missing_ref":
        del art["event"]
    if label in (
        "bytes_tamper",
        "artifact_before_snapshot",
        "order_event_tamper_vs_request_missing",
        "order_schema_vs_artifact",
        "order_call_canonical_vs_artifact",
    ):
        art["event"] += b" "
    if label == "artifact_before_snapshot":
        art["snapshot"] = b"{}"
    if label == "size_tamper":
        call["event_body"]["size_bytes"] += 1
    if label in ("snapshot_tamper", "snapshot_before_pin"):
        art["snapshot"] += b" "
        set_ref("snapshot", "snapshot")
    if label in ("snapshot_before_pin", "pin_mismatch"):
        call["fixture_pin"]["case_id"] = "SYN-wrong-control"
    if label == "request_float_rewrite":
        art["request"] = art["request"].replace(b"0.750", b"0.75")
        set_ref("request", "request")
    if label == "request_cross_id":
        set_request(dict(req, request_id=expect.EVENT_ID))
    if label == "request_hold_rewrite":
        set_request(dict(req, hold={"flag": True, "reasons": ["blur"]}))
    if label == "context_fabricated":
        context = dict(req["context"], substrate={"value": "SYN-steel", "origin": "unknown"})
        set_request(dict(req, context=context))
    if label == "inner_generation_pin":
        set_request(dict(req, generation_config_sha256=sha(b"SYN-wrong-generation-control")))
    if label == "negative_xy":
        art["event"], art["snapshot"] = expect.NEGATIVE_XY_EVENT, expect.v01_snapshot(x="-0.25")
        req = request_doc(art["snapshot"], pins)
        art["request"] = v01.canonical_bytes(req)
        for key, name in (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request")):
            set_ref(name, key)
    if label in ("snapshot_iso_value", "snapshot_iso_event_id"):
        art["snapshot"] = (
            expect.v01_snapshot(score="0.751")
            if label == "snapshot_iso_value"
            else expect.snapshot([expect.v01_det()], event_id=expect.OTHER_UUID)
        )
        set_ref("snapshot", "snapshot")
        set_request(request_doc(art["snapshot"], pins))
    if label.startswith("trusted_"):
        pin, field = next(
            (p, f) for p, f in expect.TRUSTED_FIELDS if label == f"trusted_{p}_{f}"
        )
        trust[pin][field] = _other(trust[pin][field])
    if label == "event_same_length":
        art["event"] = art["event"].replace(b"SYN-frame", b"SYN-frbme")
    if label == "request_same_length":
        art["request"] = art["request"].replace(b'"task":"report"', b'"task":"reporu"')
    if label == "order_event_tamper_vs_request_missing":
        del art["request"]
    if label == "order_event_missing_vs_request_tamper":
        del art["event"]
        art["request"] += b" "
    if label == "order_schema_vs_artifact":
        call["event_body"]["size_bytes"] = -1
    if label == "schema_purpose":
        call["bundle_pin"]["purpose"] = trust["bundle_pin"]["purpose"] = "other"
    if label == "schema_artifact_id":
        call["event_body"]["artifact_id"] = "../event"
        art["../event"] = art.pop("event")
    if label == "parent_upper_uuid":
        call["parent_request_id"] = expect.UPPER_PARENT
    if label == "request_id_upper":
        call["request_id"] = expect.UPPER_REQUEST
    if label == "request_noncanonical":
        art["request"] = b" " + art["request"]
        set_ref("request", "request")
    if label == "request_key_order":
        doc = v01.parse_json(art["request"])
        pairs = [v01.canonical_bytes({k: doc[k]})[1:-1] for k in sorted(doc, reverse=True)]
        art["request"] = b"{" + b",".join(pairs) + b"}"
        set_ref("request", "request")
    if label == "request_lone_surrogate":
        marked = v01.canonical_bytes(dict(req, question="[합성] SURROGATE-MARK"))
        art["request"] = marked.replace(b"SURROGATE-MARK", b"\\ud800")
        set_ref("request", "request")
    if label.startswith("context_u"):
        char = expect.CONTEXT_CHARS[label.split("_")[1]][0]
        context = dict(req["context"], substrate={"value": char, "origin": "human"})
        set_request(dict(req, context=context))
    if label == "limit_event_token":
        art["event"] = expect.LIMIT_EVENT
        set_ref("event", "event_body")
    if label == "envelope_v01":
        call["schema_version"] = v01.CALL_VERSION
    if label == "stored_form_no_delivery":
        art["event"] = expect.STORED_FORM_EVENT
        set_ref("event", "event_body")
    raw = v01.canonical_bytes(call)
    if label == "duplicate_call":
        raw = raw[:-1] + b',"schema_version":"duplicate"}'
    if label in ("call_noncanonical", "order_call_canonical_vs_artifact"):
        raw = b" " + raw
    if label == "limit_call_depth":
        raw = raw[:-1] + b',"zz":' + b"[" * 64 + b"]" * 64 + b"}"
    return raw, art, trust, used


def _pin_core_sources():
    for name in ("llm/statement_validation.py", "llm/knowledge_adapter.py"):
        pinned = subprocess.run(
            ["git", "show", f"{L_COMMIT}:{name}"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        if (ROOT / name).read_bytes() != pinned:
            raise ValueError("accepted L source changed: " + name)


def build_phase1_v02(destination: Path, *, d_snapshot: Path):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    _pin_core_sources()
    d_results, d_hashes = _d_integer_oracle(d_snapshot, expect.INTEGER_VALUES)
    validator_sha = sha((ROOT / "llm/statement_validation.py").read_bytes())
    blobs, cases = {}, []

    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("fixture path collision: " + path)
        blobs[path] = raw
        return path

    def artifact_files(art):
        return {k: put(f"artifacts/{sha(v)}.bin", v) for k, v in sorted(art.items())}

    def add(cid, layer, profile, inputs, expected, source, parent=None):
        cases.append(
            {
                "case_id": cid,
                "layer": layer,
                "profile": profile,
                "inputs": inputs,
                "guards": {},
                "mutation_of": parent,
                "expected_source": source,
                "expected": expected,
            }
        )

    for c in expect.snapshot_cases():
        cid, result = c["case_id"], c["result"]
        inputs = {
            "event": put(f"{cid}/event.json", c["event"]),
            "controls": put(f"{cid}/controls.json", expect.dumps(c["controls"])),
        }
        if c["snapshot"] is not None:
            inputs["snapshot_expected"] = put(f"{cid}/snapshot.json", c["snapshot"])
        expected = {
            "valid": result is None,
            "primary_code": result[0] if result else None,
            "stage": result[1] if result else None,
            "snapshot_sha256": sha(c["snapshot"]) if c["snapshot"] is not None else None,
        }
        add(cid, "snapshot", "e01_phone_demo", inputs, expected, c["source"], c["mutation_of"])

    admission = {}
    for cid, manual in expect.admission_expectations().items():
        raw, art, trust, used = admission_inputs(cid)
        admission[cid] = (raw, art, trust, used)
        control = {
            "artifact_files": artifact_files(art),
            "trusted_pins": trust,
            "class_map": expect.UNIT_MAP,
            "used_request_ids": used,
        }
        inputs = {
            "call": put(f"{cid}/call.json", raw),
            "controls": put(f"{cid}/controls.json", expect.dumps(control)),
        }
        expected = {
            **manual,
            "event_body_bytes_sha256": sha(art["event"]) if manual["valid"] else None,
            "request_sha256": sha(art["request"]) if manual["valid"] else None,
        }
        source = ("carried_v0.1+" if cid.startswith("ADM_") else "") + "manual_literal"
        add(cid, "admission", "e01_phone_demo", inputs, expected, source, None if cid == "ADM_valid" else "ADM_valid")

    manual_json = expect.json_expectations()
    for cid, raw, canonical in expect.JSON_CARRIED + expect.JSON_STRINGS + expect.JSON_LIMITS:
        inputs = {"raw": put(f"{cid}/input.bin", raw)}
        if isinstance(canonical, bytes):
            inputs["canonical_expected"] = put(f"{cid}/canonical.json", canonical)
        if cid.startswith("J2_") and any(cid == x[0] for x in expect.JSON_LIMITS):
            expected, source = manual_json[cid], "manual_literal"
        else:
            parsed, _ = observe(lambda raw=raw: core_parse(raw))
            detail = None
            try:
                core_parse(raw)
            except StrictFailure as exc:
                detail = exc.reason if exc.code == "DUPLICATE_JSON_KEY" else None
            expected = {**parsed, "error_detail": detail, "canonical_sha256": None}
            expected.update(manual_json.get(cid, {}))
            source = ("carried_v0.1+" if cid.startswith("JSON_") else "") + "L_b23d8dc_parse"
            if cid in manual_json:
                source += "+manual_literal"
        add(cid, "json_parse", "parser_boundary", inputs, expected, source)

    for i, (value, d) in enumerate(zip(expect.INTEGER_VALUES, d_results, strict=True)):
        cid = f"INT_{i}"
        d_block = {k: d[k] for k in RESULT}
        d_block["canonical_sha256"] = sha(d["canonical"].encode()) if d["canonical"] else None
        add(
            cid,
            "integer_boundary",
            "parser_boundary",
            {"raw": put(f"{cid}/input.json", expect.integer_raw(value))},
            {"l_namespace": expect.integer_l_namespace(value), "d_namespace": d_block},
            "carried_v0.1+D_adea206_canonical+manual_literal",
        )

    state = expect.c_state(validator_sha)
    for adm in expect.BLOCKED_FROM_ADMISSION + expect.NOT_CREATED:
        cid = "R_blocked_" + adm
        raw, art, trust, used = admission[adm]
        stored = expect.STORED_FOR.get(adm, expect.STORED_EVENT)
        result = expect.ADMISSION[adm]
        control = {
            "artifact_files": artifact_files(art),
            "trusted_pins": trust,
            "class_map": expect.UNIT_MAP,
            "used_request_ids": used,
        }
        inputs = {
            "call": put(f"{cid}/call.json", raw),
            "controls": put(f"{cid}/controls.json", expect.dumps(control)),
            "c_state": put(f"{cid}/c_state.json", expect.dumps(state)),
            "stored_event": put(f"{cid}/stored_event.json", stored),
        }
        record = None
        if adm in expect.BLOCKED_FROM_ADMISSION:
            presented = {"call": raw, **{k: art[k] for k in ("request", "snapshot") if k in art}}
            record = expect.blocked_record(
                result=result, state=state, stored=stored, pins=trust, presented=presented
            )
            inputs["record_expected"] = put(f"{cid}/record.json", expect.dumps(record))
        expected = {
            "created": record is not None,
            "primary_code": result[0],
            "stage": result[1],
            **{
                k: v
                for k, v in expect.blocked_expectation(cid, record).items()
                if k != "created"
            },
        }
        add(cid, "blocked_record", "e01_phone_demo", inputs, expected, "manual_literal", None)
    for cid, (stored, result) in expect.PRE_ENVELOPE.items():
        trust = expect.unit_pins()
        control = {"artifact_files": {}, "trusted_pins": trust, "class_map": expect.UNIT_MAP}
        record = expect.blocked_record(
            result=result, state=state, stored=stored, pins=trust, presented={}, not_built=True
        )
        inputs = {
            "controls": put(f"{cid}/controls.json", expect.dumps(control)),
            "c_state": put(f"{cid}/c_state.json", expect.dumps(state)),
            "stored_event": put(f"{cid}/stored_event.json", stored),
            "record_expected": put(f"{cid}/record.json", expect.dumps(record)),
        }
        expected = {
            "created": True,
            "primary_code": result[0],
            "stage": result[1],
            **{
                k: v
                for k, v in expect.blocked_expectation(cid, record).items()
                if k != "created"
            },
        }
        add(cid, "blocked_record", "e01_phone_demo", inputs, expected, "manual_literal", None)

    raw, art, trust, _ = admission["ADM_pin_mismatch"]
    presented = {"call": raw, "request": art["request"], "snapshot": art["snapshot"]}
    base = expect.blocked_record(
        result=expect.ADMISSION["ADM_pin_mismatch"],
        state=state,
        stored=expect.STORED_EVENT,
        pins=trust,
        presented=presented,
    )
    for c in expect.local_record_cases(base, {"event": expect.STORED_EVENT, **presented}):
        cid, result = c["case_id"], c["result"]
        inputs = {
            "record": put(f"{cid}/record.json", c["record"]),
            "controls": put(
                f"{cid}/controls.json",
                expect.dumps({"artifact_files": artifact_files(c["artifacts"])}),
            ),
        }
        if c["sealed"] is not None:
            inputs["sealed"] = put(f"{cid}/sealed.json", c["sealed"])
        expected = {
            "valid": result is None,
            "primary_code": result[0] if result else None,
            "stage": result[1] if result else None,
        }
        add(cid, "local_record", "e01_phone_demo", inputs, expected, "manual_literal", "R_ok_base" if cid != "R_ok_base" else None)

    manifest = {
        "schema_version": v02.MANIFEST_VERSION,
        "dataset_version": DATASET,
        "synthetic": True,
        "deployment": "test_resources_only_not_app_assets",
        "reader": READER,
        "oracles": {
            "L_commit": L_COMMIT,
            "D_commit": D_COMMIT,
            "source_files": {**{p: sha((ROOT / p).read_bytes()) for p in SOURCES}, **d_hashes},
        },
        "profiles": PROFILES,
        "layers": LAYERS,
        "files": {p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())},
        "cases": cases,
    }
    manifest_raw = expect.dumps(manifest)
    v02.validate_manifest(manifest_raw, files=blobs)
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (destination / "manifest.json").write_bytes(manifest_raw)
    return manifest


def _artifacts(root, control):
    return {k: (root / p).read_bytes() for k, p in control.get("artifact_files", {}).items()}


def run_case(case, root):
    """Observation with the v0.2 implementation; expected values are never read here."""
    root = Path(root)
    inputs = case["inputs"]
    read = lambda key: (root / inputs[key]).read_bytes()
    layer = case["layer"]
    if layer == "snapshot":
        control = json.loads(read("controls"))
        result, raw = observe(
            lambda: v02.derive_snapshot(
                read("event"),
                class_map=class_map_of(control["class_map"]),
                class_map_version=control["class_map_version"],
            )
        )
        result["snapshot_sha256"] = sha(raw) if raw is not None else None
        return result
    if layer == "admission":
        control = json.loads(read("controls"))
        result, out = observe(
            lambda: v02.admit(
                read("call"),
                artifacts=_artifacts(root, control),
                trusted_pins=control["trusted_pins"],
                class_map=class_map_of(control["class_map"]),
                used_request_ids=frozenset(control["used_request_ids"]),
            )
        )
        for key in ("snapshot_sha256", "event_body_bytes_sha256", "request_sha256"):
            result[key] = out[key] if out else None
        return result
    if layer == "json_parse":
        detail = []

        def run():
            try:
                value = v02.read_json(read("raw"))
            except StrictFailure as exc:
                if exc.code == "DUPLICATE_JSON_KEY":
                    detail.append(exc.reason)
                raise
            return v02.canonical_bytes(value)

        result, raw = observe(run)
        result["error_detail"] = detail[0] if detail else None
        result["canonical_sha256"] = sha(raw) if raw is not None else None
        return result
    if layer == "integer_boundary":

        def run():
            value = v02.read_json(read("raw"))
            v01.integer(value["n"], stage="canonical")
            return v02.canonical_bytes(value)

        block, raw = observe(run)
        block["canonical_sha256"] = sha(raw) if raw is not None else None
        return {"l_namespace": block}
    if layer == "blocked_record":
        control = json.loads(read("controls"))
        state = json.loads(read("c_state"))
        record, out = v02.build_blocked_record(
            c_state=state,
            stored_event=read("stored_event"),
            trusted_pins=control["trusted_pins"],
            class_map=class_map_of(control["class_map"]),
            call_raw=read("call") if "call" in inputs else None,
            artifacts=_artifacts(root, control),
            used_request_ids=frozenset(control.get("used_request_ids", ())),
        )
        if record is None:
            return {
                "created": False,
                "primary_code": out["code"],
                "stage": out["stage"],
                "projection_sha256": None,
                "record_check": None,
            }
        doc = v01._plain(v02.read_json(record))
        error = doc["admission_error"]
        del doc["admission_error"]["reason"]
        check, _ = observe(lambda: v02.validate_local_record(record, artifacts=out))
        return {
            "created": True,
            "primary_code": error["code"],
            "stage": error["stage"],
            "projection_sha256": sha(v02.canonical_bytes(doc)),
            "record_check": check,
        }
    if layer == "local_record":
        control = json.loads(read("controls"))
        result, _ = observe(
            lambda: v02.validate_local_record(
                read("record"),
                artifacts=_artifacts(root, control),
                sealed_raw=read("sealed") if "sealed" in inputs else None,
            )
        )
        return result
    raise ValueError("layer not in package s1-phone-phase1-v0.2: " + layer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d-snapshot", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_phase1_v02(args.output, d_snapshot=args.d_snapshot)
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

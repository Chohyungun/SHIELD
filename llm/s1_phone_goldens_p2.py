"""Offline producer of package s1-phone-phase2-v0.1 (new directory only, never overwrites).

Hand expectations come from llm.s1_phone_expect_p2 (literals). Canonical expectations come only
from calls of the adopted core b23d8dc (request, validate, analyze, KnowledgeAdapter) on ports
loaded by the 지식 모듈 adea206 loader. The D loader must be importable (PYTHONPATH = D snapshot first);
the producer checks the snapshot pin before use. Synthetic data only: no model, no network.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_expect_p2 as hand
from llm import s1_phone_stub as stub
from llm.knowledge_adapter import KnowledgeAdapter, StrictFailure, encoded, sha
from llm.statement_adapter import AttemptJournal, analyze, load_policy
from llm.statement_validation import VALIDATION_VERSION, request, validate

ROOT = Path(__file__).resolve().parents[1]
DATASET = "s1-phone-phase2-v0.1"
L_COMMIT = "b23d8dc"
D_COMMIT = "adea206aef9808386cfee07f853d50ceb816d057"
D_BUNDLE_COMMIT = "e473163"
D_BUNDLE_ROOT = "server/knowledge_v1_s1/20261116"
C_COMMIT = "c9ae35f"
C_EVENTS_ROOT = "mobile/contracts/event_goldens_v02"
D_FILES = (
    "approvals.json",
    "evidence.json",
    "knowledge.json",
    "manifest.json",
    "rights.json",
    "sources.json",
)
BUNDLES = {
    "e01": ("app/e01", hand.E01_MANIFEST, hand.E01_MAP_PIN),
    "logic_jvm": ("jvm/logic-jvm", hand.JVM_MANIFEST, hand.JVM_MAP_PIN),
}
POLICY_PATH = "configs/llm/s1_phone_policy_v01.json"
LEDGER_PATHS = {
    "e01": "configs/llm/s1_phone_support_e01_v01.json",
    "logic_jvm": "configs/llm/s1_phone_support_logic_jvm_v01.json",
}
SOURCES = (
    "llm/s1_phone_stub.py",
    "llm/s1_phone_expect_p2.py",
    "llm/s1_phone_expect_v02.py",
    "llm/s1_phone_goldens_p2.py",
    "llm/s1_phone_contract_v02.py",
    "llm/contracts/s1_v02/stub_set.v0.1.schema.json",
    "llm/contracts/s1_v02/analysis_local_record.v0.2.schema.json",
    "llm/contracts/s1_v02/phone_call.v0.2.schema.json",
    "llm/contracts/s1_v02/golden_manifest.v0.2.schema.json",
    "llm/statement_validation.py",
    "llm/statement_adapter.py",
    "llm/knowledge_adapter.py",
    POLICY_PATH,
    *LEDGER_PATHS.values(),
)
GROUNDED_KEYS = {
    "definition": "definition",
    "observation": "literature_observation",
    "check": "grounded_check",
    "action": "grounded_action",
    "cause": "grounded_cause",
}
FULL = {
    "coating_product": "SYN-coat",
    "exposure": "SYN-dry",
    "inspection_area": "SYN-area-A",
    "process_stage": "SYN-check",
    "substrate": "SYN-steel",
}
# D e01-phone query contexts (D manifest E01-full/partial/missing/mismatch) plus the 6-key variant.
PRESETS = {
    "full": FULL,
    "partial": {"substrate": "SYN-steel"},
    "missing": {},
    "mismatch": dict(FULL, substrate="SYN-wood"),
    "full_depth": dict(FULL, depth_observation="SYN-depth"),
}
REQ_PREFIX = "55555555-5555-4555-8555-"
READER = {
    "profile": v02.READER_PROFILE,
    "max_depth": v02.MAX_DEPTH,
    "max_number_token_chars": v02.MAX_NUMBER_TOKEN,
    "max_exponent_digits": v02.MAX_EXPONENT_DIGITS,
    "violation": "INVALID_JSON/parse",
    "order": "utf8_decode>limits>position_ordered_parse",
}
PIPE_FIELDS = [
    "valid",
    "primary_code",
    "stage",
    "generation_state",
    "fallback_signal",
    "raw_validity",
    "finish_reason_present",
    "finish_reason",
    "tokens",
    "journal_files",
    "prompt_sha256",
    "raw_output_sha256",
    "retrieval_result_sha256",
    "draft_sha256",
    "attempt_projection_sha256",
    "validation_projection_sha256",
]
LAYERS = {
    "stub_set": {
        "execute": "앱 상수(controls.app)와 artifact_files 의 raw 로 언어모델 앱 stub 목록 세션 시작 검사(첫 실패만, stage stub_set)",
        "inputs_required": ["stub_set", "controls"],
        "inputs_optional": [],
        "expected_fields": ["valid", "primary_code", "stage"],
        "compare": "valid · primary_code · stage 동등. reason 은 대조하지 않는다",
    },
    "stub_selector": {
        "execute": "stub 목록(검사 없이 읽기)과 request 사실(검출 수 · hold · context 누락 · context sha)로 사례 선택",
        "inputs_required": ["stub_set", "request"],
        "inputs_optional": [],
        "expected_fields": ["case_id", "diagnostic"],
        "compare": "case_id · diagnostic 동등. 진단(none · ambiguous)은 레코드 없이 C 진단으로 둔다",
    },
    "knowledge_session": {
        "execute": "지식 모듈 adea206 로더로 6파일을 읽고 L KnowledgeAdapter.from_validated(mode · pin) 를 부른다",
        "inputs_required": ["controls"],
        "inputs_optional": [],
        "expected_fields": ["valid", "primary_code", "stage", "manifest_sha256", "knowledge_version", "entry_ids"],
        "compare": "결과 · 코드 · 단계와 수용 시 manifest · 판본 · 항목 ID 목록 동등",
    },
    "knowledge_retrieval": {
        "execute": "같은 포트로 retrieve(query 의 request_id · category_ids · context · question)",
        "inputs_required": ["controls", "query"],
        "inputs_optional": ["retrieval_expected"],
        "expected_fields": ["valid", "primary_code", "stage", "retrieval_sha256", "items", "excluded"],
        "compare": "조회 결과 정규 바이트 sha 와 (handle, entry_id, applicability) · (entry_id, reason) 목록 동등",
    },
    "strict_core": {
        "execute": "코어 request(request, snapshot, class_map, bundle) 뒤 validate(raw, retrieval, catalog, support)",
        "inputs_required": ["request", "snapshot", "retrieval", "raw", "policy", "support", "controls"],
        "inputs_optional": [],
        "expected_fields": ["valid", "primary_code", "stage", "checks", "draft_sha256"],
        "compare": "결과 · 첫 코드 · 단계 · 검사 추적 · draft 정규 바이트 sha 동등. reason 문장은 대조하지 않는다",
    },
    "app_pipeline": {
        "execute": "stub 목록 선택 → stub 생성기(봉인 raw 또는 전제조건 실패) → 코어 analyze(E01 포트, 정책, E01 지지표)",
        "inputs_required": ["stub_set", "request", "snapshot", "policy", "support", "controls"],
        "inputs_optional": ["attempt_expected", "draft_expected"],
        "expected_fields": ["case_id", *PIPE_FIELDS],
        "compare": "ATTEMPT 은 errors[].reason · validation_sha256 을 뺀 정규 바이트 sha, VALIDATION 은 validator_sha256 · errors[].reason 을 뺀 sha. finish_reason 은 키 있음 여부와 값을 따로 대조",
    },
    "full_pipeline": {
        "execute": "주어진 raw 를 내는 생성기로 코어 analyze",
        "inputs_required": ["request", "snapshot", "raw", "policy", "support", "controls"],
        "inputs_optional": ["attempt_expected", "draft_expected"],
        "expected_fields": PIPE_FIELDS,
        "compare": "app_pipeline 과 같다",
    },
    "runtime": {
        "execute": "controls.scenario 의 취소 poll · 생성기 예외 · finish · 합성 카운터를 주입해 코어 analyze",
        "inputs_required": ["request", "snapshot", "raw", "policy", "support", "controls"],
        "inputs_optional": ["attempt_expected"],
        "expected_fields": PIPE_FIELDS,
        "compare": "app_pipeline 과 같다. 키 없음과 null 은 다르다",
    },
    "snapshot_c": {
        "execute": "모바일 생산 전송형 사건(delivery 있음)에서 snapshot 파생(v0.2 reader)",
        "inputs_required": ["event", "controls"],
        "inputs_optional": ["snapshot_expected"],
        "expected_fields": ["valid", "primary_code", "stage", "snapshot_sha256"],
        "compare": "snapshot 바이트 sha 동등. 기대 snapshot 은 손 literal",
    },
    "admission_c": {
        "execute": "모바일 생산 전송형 사건의 봉투 v0.2 admission(신뢰 pin = 앱 상수)",
        "inputs_required": ["call", "controls"],
        "inputs_optional": [],
        "expected_fields": ["valid", "primary_code", "stage", "snapshot_sha256", "case_id"],
        "compare": "admission 결과와 snapshot sha, 봉투 fixture_pin.case_id 가 선택기 결과와 같음",
    },
    "fallback_template": {
        "execute": "서식 4문장(검출 핸들 전부 · 근거 없음 · 등록 한계)을 만들고 실패 시도와 같은 request · 조회 결과로 코어 validate",
        "inputs_required": ["request", "snapshot", "retrieval", "policy", "support", "controls"],
        "inputs_optional": ["template_expected"],
        "expected_fields": ["template_sha256", "valid", "primary_code", "stage", "draft_sha256"],
        "compare": "서식 바이트 sha(손) · strict 결과 · draft sha(정본) 동등",
    },
    "local_record": {
        "execute": "레코드 v0.2 검사(attempt 경로). artifact_files 의 바이트로 Ref 를 푼다",
        "inputs_required": ["record", "controls"],
        "inputs_optional": [],
        "expected_fields": ["valid", "primary_code", "stage"],
        "compare": "결과 · 첫 코드 · 단계 동등",
    },
}
PROFILES = {
    "e01_phone_demo": {
        "purpose": "E01 폰 경로. D e01-phone 묶음 pin · 정책 · E01 지지표 · 언어모델 앱 stub 목록 pin",
        "class_map_pin": hand.E01_MAP_PIN,
    },
    "synthetic_logic_jvm": {
        "purpose": "JVM 판정 전용 9000 대 묶음(앱 assets 제외)",
        "class_map_pin": hand.JVM_MAP_PIN,
    },
}


# ---------------------------------------------------------------- sources


def git_show(commit: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=ROOT, check=True, capture_output=True
    ).stdout


def d_bundle_bytes() -> dict:
    """Bundle bytes from 지식 모듈 e473163, checked against D release_pins (sha and size)."""
    pins = json.loads(git_show(D_BUNDLE_COMMIT, f"{D_BUNDLE_ROOT}/release_pins.json"))
    out = {}
    for name, (folder, manifest, _) in BUNDLES.items():
        key = {"e01": "e01-phone", "logic_jvm": "logic-jvm"}[name]
        if pins[key]["expected_manifest_sha256"] != manifest or pins[key]["bundle_dir"] != folder:
            raise ValueError("D release pin mismatch: " + name)
        out[name] = {}
        for f in D_FILES:
            raw = git_show(D_BUNDLE_COMMIT, f"{D_BUNDLE_ROOT}/{folder}/{f}")
            ref = pins[key]["files"][f]
            if sha(raw) != ref["sha256"] or len(raw) != ref["size_bytes"]:
                raise ValueError(f"D bundle bytes mismatch: {name}/{f}")
            out[name][f] = raw
    return out


def c_event_bytes() -> dict:
    manifest = json.loads(git_show(C_COMMIT, f"{C_EVENTS_ROOT}/producer_manifest.json"))
    text = json.dumps(manifest)
    out = {}
    for name in hand.C_EVENTS:
        raw = git_show(C_COMMIT, f"{C_EVENTS_ROOT}/{name}.json")
        if sha(raw) not in text:
            raise ValueError("C producer manifest does not list " + name)
        out[name] = raw
    return out


def use_d_snapshot(d_snapshot: Path):
    """Put the pinned D snapshot first on sys.path (cwd would otherwise shadow `server`)."""
    snapshot = str(Path(d_snapshot).resolve())
    loaded = sys.modules.get("server")
    if loaded is not None and not str(Path(loaded.__file__).resolve()).startswith(snapshot):
        raise ValueError("another `server` package is already imported")
    if sys.path[:1] != [snapshot]:
        sys.path.insert(0, snapshot)


def check_d_snapshot(d_snapshot: Path):
    use_d_snapshot(d_snapshot)
    snapshot = Path(d_snapshot).resolve()
    pin = json.loads((snapshot.parent / "D_SNAPSHOT.json").read_bytes())
    config = json.loads((ROOT / "configs/llm/statement_s1.json").read_bytes())
    if pin["commit"] != D_COMMIT or sha(encoded(pin["files"])) != config["d_snapshot_sha256"]:
        raise ValueError("D snapshot manifest pin mismatch")
    for item in pin["files"]:
        raw = (snapshot / item["path"]).read_bytes()
        if sha(raw) != item["sha256"] or len(raw) != item["size"]:
            raise ValueError("D snapshot source mismatch: " + item["path"])
    import server.report.knowledge_v1 as loader

    if snapshot not in Path(loader.__file__).resolve().parents:
        raise ValueError("D loader is not imported from the pinned snapshot")
    return {
        "D/" + x["path"]: x["sha256"]
        for x in pin["files"]
        if x["path"].startswith("server/report/knowledge_v1")
    }


def load_ports(folders: dict, mode="synthetic_fixture") -> dict:
    from server.report.knowledge_v1 import load_knowledge_v1

    out = {}
    for name, folder in folders.items():
        _, manifest, _ = BUNDLES[name]
        kb = load_knowledge_v1(str(folder), manifest, hand.APPROVAL, "phone_distribution", True)
        port = KnowledgeAdapter.from_validated(
            kb, expected_manifest_sha256=manifest, policy=hand.APPROVAL, mode=mode
        )
        out[name] = (kb, port)
    return out


def policy_bytes() -> bytes:
    base = json.loads((ROOT / "configs/llm/statement_s1.json").read_bytes())
    return encoded(
        {
            "schema": "nova508.llm.statement-s1.v1",
            "mode": "synthetic_stub",
            "budget": base["budget"],
            "catalog": base["catalog"],
        }
    )


def ledger_rows(kb, catalog) -> list:
    rows = []
    for entry in kb.entries:
        e = entry.payload
        c = next(x for x in catalog if x["key"] == GROUNDED_KEYS[e["kind"]])
        if e["relation"] in c["relations"]:
            rows.append(
                (sha(c["text"].encode()), e["entry_id"], e["entry_sha256"], c["section"], c["assertion"])
            )
    return sorted(rows)


def config_bytes(ports) -> dict:
    policy = policy_bytes()
    catalog = json.loads(policy)["catalog"]
    out = {POLICY_PATH: policy}
    for name, path in LEDGER_PATHS.items():
        out[path] = encoded(ledger_rows(ports[name][0], catalog))
    return out


# ---------------------------------------------------------------- request and statement builders


def request_context(values: dict) -> dict:
    return {k: hand.cell(values.get(k)) for k in hand.CONTEXT_KEYS}


def request_doc(snap: bytes, context: dict, *, request_id: str, bundle: str, policy_sha: str):
    s = v01.parse_json(snap)
    return {
        "schema_version": "nova508.phone_analysis.proposal.v1",
        "request_id": request_id,
        "event_id": s["event_id"],
        "task": "report",
        "question": hand.QUESTION,
        "event_snapshot_sha256": sha(snap),
        "observations": s["observations"],
        "hold": s["hold"],
        "context": context,
        "evidence_policy": "synthetic_fixture",
        "bundle_ref": {
            "manifest_sha256": BUNDLES[bundle][1],
            "approval_policy_ref": hand.APPROVAL,
            "synthetic": True,
        },
        "generation_config_sha256": policy_sha,
    }


def statement(catalog, key, *, d=(), e=(), limits=None, text=None, extra=None):
    c = next(x for x in catalog if x["key"] == key)
    out = {
        "section": c["section"],
        "assertion": c["assertion"],
        "text": c["text"] if text is None else text,
        "detection_handles": list(d),
        "evidence_handles": list(e),
        "limitation_codes": list(c["limitations"] if limits is None else limits),
    }
    return {**out, **(extra or {})}


def base_rows(catalog, n, missing):
    handles = [f"d{i}" for i in range(n)]
    return [
        statement(catalog, "observed", d=handles) if n else statement(catalog, "empty"),
        statement(catalog, "cause_unknown"),
        statement(catalog, "missing_context" if missing else "confirm_context"),
        statement(catalog, "action_hold"),
    ]


def class_map_of(rows):
    return {row["class_index"]: row["category_id"] for row in rows}


def bundle_map(bundle):
    return {"e01": [{"category_id": 302, "class_index": 0}],
            "logic_jvm": [{"category_id": 9000, "class_index": 0}, {"category_id": 9001, "class_index": 1}]}[bundle]


def observe(action):
    try:
        value = action()
        return {"valid": True, "primary_code": None, "stage": None}, value
    except StrictFailure as exc:
        return {"valid": False, "primary_code": exc.code, "stage": exc.stage}, None


def without_reasons(errors):
    return [{k: v for k, v in e.items() if k != "reason"} for e in errors]


def pipeline_result(record: dict, folder: Path) -> dict:
    """Comparison block for one analyze run (minispec 16 §6 fields, L7 key presence)."""
    files = sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    projection = {k: v for k, v in record.items() if k != "validation_sha256"}
    projection["errors"] = without_reasons(record["errors"])
    validation = None
    if (folder / "VALIDATION.json").exists():
        doc = json.loads((folder / "VALIDATION.json").read_bytes())
        doc.pop("validator_sha256")
        doc["errors"] = without_reasons(doc["errors"])
        validation = sha(encoded(doc))
    first = record["errors"][0] if record["errors"] else None
    return {
        "valid": record["first_output_valid"],
        "primary_code": first["code"] if first else None,
        "stage": first["stage"] if first else None,
        "generation_state": record["generation_state"],
        "fallback_signal": record["fallback_signal"],
        "raw_validity": record["raw_validity"],
        "finish_reason_present": "finish_reason" in record,
        "finish_reason": record.get("finish_reason"),
        "tokens": record["tokens"],
        "journal_files": files,
        "prompt_sha256": record["prompt_sha256"],
        "raw_output_sha256": record["raw_output_sha256"],
        "retrieval_result_sha256": record["retrieval_result_sha256"],
        "draft_sha256": sha(encoded(record["draft"])) if record["draft"] is not None else None,
        "attempt_projection_sha256": sha(encoded(projection)),
        "validation_projection_sha256": validation,
    }


def run_analyze(*, request_raw, snapshot_raw, port, policy, support_rows, generator, counter,
                cancelled=lambda: False, journal_root: Path):
    req = json.loads(request_raw)
    record = analyze(
        request_id=req["request_id"],
        request_raw=request_raw,
        snapshot_raw=snapshot_raw,
        kb=port,
        policy=policy,
        policy_sha256=sha(policy),
        journal=AttemptJournal(journal_root),
        generator=generator,
        token_counter=counter,
        support=frozenset(tuple(r) for r in support_rows),
        cancelled=cancelled,
    )
    return record, journal_root / req["request_id"]


def scenario_hooks(scenario: dict, raw: bytes):
    """Harness for runtime cases: injected cancel polls, generator behaviour and counter values."""
    polls = iter(scenario.get("cancel", []))
    counts = iter(scenario.get("counts", [10, 10]))
    errors = {"TimeoutError": TimeoutError, "MemoryError": MemoryError,
              "InterruptedError": InterruptedError, "RuntimeError": RuntimeError}

    def generate(_prompt):
        if scenario.get("raise"):
            raise errors[scenario["raise"]]()
        return raw, scenario.get("finish", "stop")

    def counter(_text):
        value = next(counts)
        return value

    return generate, counter, (lambda: next(polls, False))


# ---------------------------------------------------------------- producer


def build_phase2(destination: Path, *, d_snapshot: Path) -> dict:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    d_hashes = check_d_snapshot(d_snapshot)
    for name in ("llm/statement_validation.py", "llm/knowledge_adapter.py", "llm/statement_adapter.py"):
        if (ROOT / name).read_bytes() != git_show(L_COMMIT, name):
            raise ValueError("accepted L source changed: " + name)
    bundles = d_bundle_bytes()
    c_events = c_event_bytes()
    blobs, cases = {}, []

    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("fixture path collision: " + path)
        blobs[path] = raw
        return path

    def add(cid, layer, profile, inputs, expected, source, parent=None):
        cases.append({"case_id": cid, "layer": layer, "profile": profile, "inputs": inputs,
                      "guards": {}, "mutation_of": parent, "expected_source": source,
                      "expected": expected})

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        folders = {}
        for name, files in bundles.items():
            folders[name] = tmp / "bundles" / name
            folders[name].mkdir(parents=True)
            for f, raw in files.items():
                (folders[name] / f).write_bytes(raw)
                put(f"bundles/{name}/{f}", raw)
        ports = load_ports(folders)
        configs = config_bytes(ports)
        for path, raw in configs.items():
            if (ROOT / path).read_bytes() != raw:
                raise ValueError("config bytes differ from the recomputed value: " + path)
        policy = configs[POLICY_PATH]
        load_policy(ROOT / POLICY_PATH)
        catalog = json.loads(policy)["catalog"]
        ledgers = {n: configs[p] for n, p in LEDGER_PATHS.items()}
        rows = {n: [tuple(r) for r in json.loads(raw)] for n, raw in ledgers.items()}
        policy_file = put("app_e01/policy.json", policy)
        support_files = {
            "e01": put("app_e01/support_e01.json", ledgers["e01"]),
            "logic_jvm": put("jvm/support_logic_jvm.json", ledgers["logic_jvm"]),
        }
        e01_port = ports["e01"][1]
        config_probe = e01_port.retrieve(request_id=REQ_PREFIX + "000000000000",
                                         category_ids={302}, context={}, query=hand.QUESTION)
        policy_sha = sha(policy)

        # ------------------------------------------------ L app stub list (B2a: base grid only)
        raws = {}
        stub_cases = []
        for cid, low, high, hold, missing, behavior in hand.stub_grid():
            raw_ref = None
            if behavior == "sealed_raw":
                raw = hand.template(low, missing)
                raws[cid] = raw
                path = f"raw/{sha(raw)}.bin"
                put("app_e01/" + path, raw)
                raw_ref = {"path": path, "sha256": sha(raw), "size_bytes": len(raw)}
            stub_cases.append({
                "case_id": cid,
                "guards": {"profile": hand.PROFILE, "class_map_pin": hand.E01_MAP_PIN,
                           "detection_count_min": low, "detection_count_max": high,
                           "hold_flag": hold, "context_missing": missing, "context_sha256": None},
                "behavior": behavior,
                "raw_output": raw_ref,
                "finish_reason": "stop",
                "synthetic_counts": {"input": 10, "output": 10},
                "retrieval_expectation": None,
            })
        stub_doc = {
            "schema_version": stub.STUB_SET_VERSION,
            "synthetic": True,
            "profile": hand.PROFILE,
            "class_map_pin": hand.E01_MAP_PIN,
            "question": hand.QUESTION,
            "context_presets": [],
            "cases": stub_cases,
        }
        stub_raw = v01.canonical_bytes(stub_doc)
        stub_file = put("app_e01/stub_set.json", stub_raw)
        raw_files = {f"raw/{sha(r)}.bin": f"app_e01/raw/{sha(r)}.bin" for r in raws.values()}
        app = {"stub_set_sha256": sha(stub_raw), "profile": hand.PROFILE,
               "class_map_pin": hand.E01_MAP_PIN}
        pins = {
            "bundle_pin": {"manifest_sha256": hand.E01_MANIFEST, "approval_policy_ref": hand.APPROVAL,
                           "purpose": "phone_distribution", "allow_synthetic": True},
            "class_map_pin": hand.E01_MAP_PIN,
            "generation_pin": {"schema": "nova508.llm.statement-s1.v1", "policy_sha256": policy_sha,
                               "support_ledger_sha256": sha(ledgers["e01"])},
            "retrieval_pin": {"schema": "nova508.llm.synthetic-retrieval.v2",
                              "config_sha256": config_probe["retrieval_config_sha256"],
                              "common_concepts": ["GEN"]},
            "fixture_pin": {"manifest_sha256": sha(stub_raw), "case_id": None},
        }
        put("app_e01/app_constants.json", hand.dumps({**app, "pins": pins, "question": hand.QUESTION}))

        # ------------------------------------------------ stub_set
        def stub_variant(label):
            doc = copy.deepcopy(stub_doc)
            files = dict(raw_files)
            tail = b""
            first = doc["cases"][0]
            by_id = {c["case_id"]: c for c in doc["cases"]}
            if label == "version":
                doc["schema_version"] = "nova508.llm.s1-stub-set.v0.0"
            if label == "schema_extra_key":
                doc["extra"] = None
            if label == "profile":
                doc["profile"] = "other_profile"
            if label == "map_pin":
                doc["class_map_pin"] = dict(hand.E01_MAP_PIN, file_sha256="0" * 64)
            if label == "case_guard_profile":
                first["guards"]["profile"] = "other_profile"
            if label == "duplicate_case_id":
                doc["cases"][1]["case_id"] = first["case_id"]
            if label == "raw_sha":
                ref = by_id["E01_STUB_n1_h0_cm"]["raw_output"]
                ref["sha256"] = ("1" if ref["sha256"][0] == "0" else "0") + ref["sha256"][1:]
            if label == "raw_missing":
                files.pop(by_id["E01_STUB_n1_h0_cm"]["raw_output"]["path"])
            if label == "gap":
                doc["cases"] = [c for c in doc["cases"] if c["case_id"] != "E01_STUB_n2_h0_cm"]
            if label == "overlap":
                by_id["E01_STUB_n1_h0_cm"]["guards"]["detection_count_max"] = 2
            if label == "closed_upper":
                by_id["E01_STUB_n4plus_h0_cm"]["guards"]["detection_count_max"] = 9
            if label == "precondition_with_raw":
                by_id["E01_STUB_n4plus_h0_cm"]["raw_output"] = by_id["E01_STUB_n1_h0_cm"]["raw_output"]
            if label == "base_with_retrieval":
                first["retrieval_expectation"] = []
            raw = v01.canonical_bytes(doc)
            if label == "not_canonical":
                tail = b" "
            if label == "duplicate_json_key":
                raw = raw[:-1] + b',"synthetic":true}'
            raw += tail
            sha_const = app["stub_set_sha256"] if label in ("ok", "list_sha_mismatch") else sha(raw)
            if label == "list_sha_mismatch":
                raw = raw + b""
                sha_const = "0" * 64
            return raw, files, dict(app, stub_set_sha256=sha_const)

        for cid, result in hand.STUB_SET.items():
            raw, files, app_c = stub_variant(cid.split("_", 1)[1])
            inputs = {"stub_set": put(f"stub_set/{cid}.json", raw),
                      "controls": put(f"stub_set/{cid}.controls.json",
                                      hand.dumps({"app": app_c, "artifact_files": files}))}
            add(cid, "stub_set", "e01_phone_demo", inputs,
                {"valid": result is None, "primary_code": result[0] if result else None,
                 "stage": result[1] if result else None}, "manual_literal",
                None if cid == "SS_ok" else "SS_ok")

        # ------------------------------------------------ E01 requests
        def e01_request(n, hold, missing, rid, context=None):
            snap = hand.grid_snapshot(n, hold)
            ctx = context if context is not None else (hand.BASE_MISSING if missing else hand.BASE_FULL)
            doc = request_doc(snap, ctx, request_id=rid, bundle="e01", policy_sha=policy_sha)
            return v01.canonical_bytes(doc), snap

        # ------------------------------------------------ stub_selector
        for (n, hold, missing), expected_id in hand.selector_expectations().items():
            cid = f"SEL_n{n}_h{int(hold)}_c{'m' if missing else 'f'}"
            req, _ = e01_request(n, hold, missing, hand.p1.REQUEST_ID)
            add(cid, "stub_selector", "e01_phone_demo",
                {"stub_set": stub_file, "request": put(f"stub_selector/{cid}.request.json", req)},
                {"case_id": expected_id, "diagnostic": None}, "manual_literal")
        for cid, spec in hand.SELECTOR_DEFECTS.items():
            doc = copy.deepcopy(stub_doc)
            if "drop" in spec:
                doc["cases"] = [c for c in doc["cases"] if c["case_id"] != spec["drop"]]
            if "widen" in spec:
                next(c for c in doc["cases"] if c["case_id"] == spec["widen"])["guards"][
                    "detection_count_max"] = 2
            req, _ = e01_request(spec["n"], spec["hold"], spec["missing"], hand.p1.OTHER_UUID)
            add(cid, "stub_selector", "e01_phone_demo",
                {"stub_set": put(f"stub_selector/{cid}.stub_set.json", v01.canonical_bytes(doc)),
                 "request": put(f"stub_selector/{cid}.request.json", req)},
                spec["expected"], "manual_literal")

        # ------------------------------------------------ knowledge
        def bundle_controls(name, **extra):
            return {"bundle": name, "artifact_files": {f: f"bundles/{name}/{f}" for f in D_FILES},
                    "expected_manifest_sha256": BUNDLES[name][1], "approval_policy_ref": hand.APPROVAL,
                    "purpose": "phone_distribution", "allow_synthetic": True,
                    "mode": "synthetic_fixture", "port_manifest_sha256": BUNDLES[name][1], **extra}

        session = {
            "K_session_e01": bundle_controls("e01"),
            "K_session_logic_jvm": bundle_controls("logic_jvm"),
            "K_session_mode_production": bundle_controls("e01", mode="production"),
            "K_session_port_pin_mismatch": bundle_controls("e01", port_manifest_sha256="0" * 64),
        }
        for cid, control in session.items():
            obs = run_knowledge_session(control, folders)
            add(cid, "knowledge_session", "e01_phone_demo" if control["bundle"] == "e01" else "synthetic_logic_jvm",
                {"controls": put(f"knowledge/{cid}.controls.json", hand.dumps(control))}, obs,
                "D_adea206_loader+L_b23d8dc_from_validated")

        def knowledge_query(cid, bundle, cats, preset):
            query = {"request_id": REQ_PREFIX + "000000000001", "category_ids": sorted(cats),
                     "context": PRESETS[preset], "question": hand.QUESTION}
            control = bundle_controls(bundle)
            result, retrieval = observe(lambda: ports[bundle][1].retrieve(
                request_id=query["request_id"], category_ids=set(cats), context=query["context"],
                query=query["question"]))
            inputs = {"controls": put(f"knowledge/{bundle}.controls.json", hand.dumps(control)),
                      "query": put(f"knowledge/{cid}.query.json", hand.dumps(query))}
            if retrieval is not None:
                inputs["retrieval_expected"] = put(f"knowledge/{cid}.retrieval.json", encoded(retrieval))
            add(cid, "knowledge_retrieval", "e01_phone_demo" if bundle == "e01" else "synthetic_logic_jvm",
                inputs, {**result, **retrieval_summary(retrieval)},
                "D_adea206_loader+L_b23d8dc_retrieve")

        for preset in PRESETS:
            knowledge_query(f"K_e01_302_{preset}", "e01", {302}, preset)
            knowledge_query(f"K_e01_none_{preset}", "e01", set(), preset)
        for preset in ("full", "partial", "missing", "mismatch"):
            for cats in ({9000}, {9001}, {9000, 9001}):
                knowledge_query(f"K_jvm_{'_'.join(map(str, sorted(cats)))}_{preset}", "logic_jvm", cats, preset)

        # ------------------------------------------------ strict_core
        for spec in strict_specs(catalog):
            bundle = spec["bundle"]
            dets = spec["dets"]
            snap = hand.snapshot(dets, event_id=hand.EVENT_ID, hold=spec["hold"])
            rid = spec.get("rid", hand.p1.REQUEST_ID)
            context = request_context(PRESETS[spec["preset"]])
            req_doc = request_doc(snap, context, request_id=rid, bundle=bundle, policy_sha=policy_sha)
            req = v01.canonical_bytes(req_doc)
            ctx_values = {k: v["value"] for k, v in context.items() if v["value"] is not None}
            cats = {int(d["cat"]) for d in dets}
            retrieval = ports[bundle][1].retrieve(request_id=rid, category_ids=cats, context=ctx_values,
                                                  query=hand.QUESTION)
            raw = spec["raw"] if type(spec["raw"]) is bytes else encoded({"statements": spec["raw"]})
            support = ledgers[bundle]
            if "support_drop" in spec:
                support = encoded([r for r in rows[bundle] if r[1] != spec["support_drop"]])
            control = {"bundle": bundle, "class_map": bundle_map(bundle),
                       "manifest_sha256": BUNDLES[bundle][1], "approval_policy_ref": hand.APPROVAL}
            inputs = {
                "request": put(f"strict/{spec['id']}.request.json", req),
                "snapshot": put(f"strict/{spec['id']}.snapshot.json", snap),
                "retrieval": put(f"strict/{spec['id']}.retrieval.json", encoded(retrieval)),
                "raw": put(f"strict/{spec['id']}.raw.bin", raw),
                "policy": policy_file,
                "support": support_files[bundle] if support is ledgers[bundle]
                else put(f"strict/{spec['id']}.support.json", support),
                "controls": put(f"strict/{bundle}.controls.json", hand.dumps(control)),
            }
            add(spec["id"], "strict_core", "e01_phone_demo" if bundle == "e01" else "synthetic_logic_jvm",
                inputs, run_strict(req, snap, retrieval, raw, policy, support, control),
                "L_b23d8dc_validate+D_adea206_loader", spec.get("parent"))

        # ------------------------------------------------ app_pipeline (E01 grid via stub list)
        index = 0
        app_runs = {}
        for _cid, low, high, hold, missing, behavior in hand.stub_grid():
            n = low
            index += 1
            rid = REQ_PREFIX + f"{index:012d}"
            req, snap = e01_request(n, hold, missing, rid)
            expected_case = hand.selector_expectations()[(n, hold, missing)]
            case = next(c for c in stub_cases if c["case_id"] == expected_case)
            raw = raws.get(expected_case)

            def closure(_prompt, case=case, raw=raw):
                if case["behavior"] != "sealed_raw":
                    raise StrictFailure("INPUT_INVALID", stub.PRECONDITION, stage="generation")
                return raw, "stop"

            journal = tmp / "journal" / f"app{index}"
            counts = iter([10, 10])
            record, folder = run_analyze(request_raw=req, snapshot_raw=snap, port=e01_port, policy=policy,
                                         support_rows=rows["e01"], generator=closure,
                                         counter=lambda _t, counts=counts: next(counts),
                                         journal_root=journal)
            cid = f"APP_n{n if n < 4 else '4plus'}_h{int(hold)}_c{'m' if missing else 'f'}"
            app_runs[cid] = (record, folder, req, snap, expected_case)
            control = {"bundle": "e01", "artifact_files": raw_files, "app": app}
            inputs = {
                "stub_set": stub_file,
                "request": put(f"app/{cid}.request.json", req),
                "snapshot": put(f"app/{cid}.snapshot.json", snap),
                "policy": policy_file,
                "support": support_files["e01"],
                "controls": put("app/e01.controls.json", hand.dumps(control)),
                "attempt_expected": put(f"app/{cid}.ATTEMPT.json", (folder / "ATTEMPT.json").read_bytes()),
            }
            if record["draft"] is not None:
                inputs["draft_expected"] = put(f"app/{cid}.draft.json", encoded(record["draft"]))
            add(cid, "app_pipeline", "e01_phone_demo", inputs,
                {"case_id": expected_case, **pipeline_result(record, folder)},
                "manual_literal+L_b23d8dc_analyze+D_adea206_loader")

        # ------------------------------------------------ full_pipeline (logic-jvm grounded + bad raw)
        full_runs = {}
        for spec in full_specs(catalog):
            index += 1
            rid = REQ_PREFIX + f"{index:012d}"
            bundle = spec["bundle"]
            snap = hand.snapshot(spec["dets"], event_id=hand.EVENT_ID, hold=spec["hold"])
            req = v01.canonical_bytes(request_doc(snap, request_context(PRESETS[spec["preset"]]),
                                                  request_id=rid, bundle=bundle, policy_sha=policy_sha))
            raw = spec["raw"] if type(spec["raw"]) is bytes else encoded({"statements": spec["raw"]})
            generate, counter, cancel = scenario_hooks({}, raw)
            record, folder = run_analyze(request_raw=req, snapshot_raw=snap, port=ports[bundle][1],
                                         policy=policy, support_rows=rows[bundle], generator=generate,
                                         counter=counter, cancelled=cancel,
                                         journal_root=tmp / "journal" / spec["id"])
            full_runs[spec["id"]] = (record, folder, req, snap)
            control = {"bundle": bundle, "scenario": {}}
            inputs = {
                "request": put(f"full/{spec['id']}.request.json", req),
                "snapshot": put(f"full/{spec['id']}.snapshot.json", snap),
                "raw": put(f"full/{spec['id']}.raw.bin", raw),
                "policy": policy_file,
                "support": support_files[bundle],
                "controls": put(f"full/{bundle}.controls.json", hand.dumps(control)),
                "attempt_expected": put(f"full/{spec['id']}.ATTEMPT.json", (folder / "ATTEMPT.json").read_bytes()),
            }
            if record["draft"] is not None:
                inputs["draft_expected"] = put(f"full/{spec['id']}.draft.json", encoded(record["draft"]))
            add(spec["id"], "full_pipeline", "synthetic_logic_jvm" if bundle == "logic_jvm" else "e01_phone_demo",
                inputs, pipeline_result(record, folder), "L_b23d8dc_analyze+D_adea206_loader")

        # ------------------------------------------------ runtime
        runtime_runs = {}
        rt_base = hand.template(1, True)
        for cid, scenario in RUNTIME.items():
            index += 1
            rid = REQ_PREFIX + f"{index:012d}"
            req, snap = e01_request(1, False, True, rid)
            generate, counter, cancel = scenario_hooks(scenario, rt_base)
            record, folder = run_analyze(request_raw=req, snapshot_raw=snap, port=e01_port, policy=policy,
                                         support_rows=rows["e01"], generator=generate, counter=counter,
                                         cancelled=cancel, journal_root=tmp / "journal" / cid)
            runtime_runs[cid] = (record, folder, req, snap)
            control = {"bundle": "e01", "scenario": scenario}
            inputs = {
                "request": put(f"runtime/{cid}.request.json", req),
                "snapshot": put(f"runtime/{cid}.snapshot.json", snap),
                "raw": put("runtime/base_raw.bin", rt_base),
                "policy": policy_file,
                "support": support_files["e01"],
                "controls": put(f"runtime/{cid}.controls.json", hand.dumps(control)),
                "attempt_expected": put(f"runtime/{cid}.ATTEMPT.json", (folder / "ATTEMPT.json").read_bytes()),
            }
            add(cid, "runtime", "e01_phone_demo", inputs, pipeline_result(record, folder),
                "L_b23d8dc_analyze+D_adea206_loader")

        # ------------------------------------------------ snapshot_c / admission_c (모바일 생산 전송형)
        for name, raw in c_events.items():
            cid = "C_SNAP_" + name.replace("-", "_")
            expected_snap = hand.C_EVENTS[name].encode()
            control = {"class_map": bundle_map("e01"), "class_map_version": hand.E01_MAP_PIN["name"],
                       "label": "모바일 생산 전송형(delivery 있음), " + C_COMMIT}
            add(cid, "snapshot_c", "e01_phone_demo",
                {"event": put(f"c_events/{name}.json", raw),
                 "controls": put(f"c_events/{cid}.controls.json", hand.dumps(control)),
                 "snapshot_expected": put(f"c_events/{name}.snapshot.json", expected_snap)},
                {"valid": True, "primary_code": None, "stage": None, "snapshot_sha256": sha(expected_snap)},
                "manual_literal")
        for i, (name, raw) in enumerate(c_events.items()):
            cid = "C_ADM_" + name.replace("-", "_")
            snap = hand.C_EVENTS[name].encode()
            rid = REQ_PREFIX + f"{900 + i:012d}"
            req = v01.canonical_bytes(request_doc(snap, hand.BASE_MISSING, request_id=rid, bundle="e01",
                                                  policy_sha=policy_sha))
            call_pins = copy.deepcopy(pins)
            call_pins["fixture_pin"]["case_id"] = hand.C_SELECTED[name]
            art = {"event": raw, "snapshot": snap, "request": req}
            call = {"schema_version": v02.CALL_VERSION, "snapshot_profile": v02.SNAPSHOT_PROFILE,
                    "request_id": rid, "parent_request_id": None,
                    **{k: v01.artifact_ref(a, art[a]) for k, a in
                       (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request"))},
                    **call_pins}
            files = {k: put(f"artifacts/{sha(v)}.bin", v) for k, v in sorted(art.items())}
            control = {"artifact_files": files, "trusted_pins": call_pins, "class_map": bundle_map("e01"),
                       "used_request_ids": [], "stub_set": stub_file,
                       "label": "모바일 생산 전송형(delivery 있음), " + C_COMMIT}
            add(cid, "admission_c", "e01_phone_demo",
                {"call": put(f"c_events/{cid}.call.json", v01.canonical_bytes(call)),
                 "controls": put(f"c_events/{cid}.controls.json", hand.dumps(control))},
                {"valid": True, "primary_code": None, "stage": None, "snapshot_sha256": sha(snap),
                 "case_id": hand.C_SELECTED[name]}, "manual_literal")

        # ------------------------------------------------ fallback_template
        for n in range(5):
            for missing in (True, False):
                cid = f"TPL_n{n}_c{'m' if missing else 'f'}"
                req, snap = e01_request(n, False, missing, hand.p1.REQUEST_ID)
                doc = json.loads(req)
                ctx = {k: v["value"] for k, v in doc["context"].items() if v["value"] is not None}
                retrieval = e01_port.retrieve(request_id=doc["request_id"],
                                              category_ids={302} if n else set(), context=ctx,
                                              query=hand.QUESTION)
                tpl = hand.template(n, missing)
                control = {"bundle": "e01", "class_map": bundle_map("e01"), "n": n, "missing": missing,
                           "manifest_sha256": hand.E01_MANIFEST, "approval_policy_ref": hand.APPROVAL}
                strict = run_strict(req, snap, retrieval, tpl, policy, ledgers["e01"], control)
                add(cid, "fallback_template", "e01_phone_demo",
                    {"request": put(f"template/{cid}.request.json", req),
                     "snapshot": put(f"template/{cid}.snapshot.json", snap),
                     "retrieval": put(f"template/{cid}.retrieval.json", encoded(retrieval)),
                     "policy": policy_file, "support": support_files["e01"],
                     "controls": put(f"template/{cid}.controls.json", hand.dumps(control)),
                     "template_expected": put(f"template/{cid}.template.json", tpl)},
                    {"template_sha256": sha(tpl), "valid": strict["valid"],
                     "primary_code": strict["primary_code"], "stage": strict["stage"],
                     "draft_sha256": strict["draft_sha256"]},
                    "manual_literal+L_b23d8dc_validate")

        # ------------------------------------------------ local_record (attempt path, v0.2)
        validator_sha = sha((ROOT / "llm/statement_validation.py").read_bytes())
        sources = {
            "R2_completed_n1": app_runs["APP_n1_h0_cm"],
            "R2_completed_n0_full": app_runs["APP_n0_h0_cf"],
            "R2_failed_precondition_n4": app_runs["APP_n4plus_h0_cm"],
            "R2_failed_strict_json": full_runs["FP_bad_json_raw"],
            "R2_cancelled_before": runtime_runs["RT_cancel_before_generation"],
            "R2_cancelled_after_output": runtime_runs["RT_cancel_after_output"],
            "R2_failed_timeout": runtime_runs["RT_timeout"],
        }
        built = {}
        for cid, run in sources.items():
            record, folder, req, snap = run[:4]
            case_id = run[4] if len(run) > 4 else hand.selector_expectations()[(1, False, True)]
            event = hand.grid_event(len(json.loads(snap)["observations"]), json.loads(snap)["hold"]["flag"])
            built[cid] = attempt_record(record=record, folder=folder, req=req, snap=snap, event=event,
                                        pins=pins, case_id=case_id, validator_sha=validator_sha)
        for cid, result in hand.LOCAL_RECORD.items():
            if cid in built:
                rec, art = built[cid]
                parent = None
            else:
                rec, art, parent = record_mutation(cid, built)
            files = {k: put(f"artifacts/{sha(v)}.bin", v) for k, v in sorted(art.items())}
            add(cid, "local_record", "e01_phone_demo",
                {"record": put(f"local_record/{cid}.json", rec),
                 "controls": put(f"local_record/{cid}.controls.json", hand.dumps({"artifact_files": files}))},
                {"valid": result is None, "primary_code": result[0] if result else None,
                 "stage": result[1] if result else None}, "manual_literal", parent)

    manifest = {
        "schema_version": v02.MANIFEST_VERSION,
        "dataset_version": DATASET,
        "synthetic": True,
        "deployment": "test_resources_with_app_asset_subset",
        "reader": READER,
        "oracles": {
            "L_commit": L_COMMIT,
            "D_commit": D_COMMIT,
            "source_files": {
                **{p: sha((ROOT / p).read_bytes()) for p in SOURCES},
                **d_hashes,
                **{f"D_{D_BUNDLE_COMMIT}/{D_BUNDLE_ROOT}/{BUNDLES[n][0]}/{f}": sha(raw)
                   for n, files in bundles.items() for f, raw in files.items()},
                **{f"C_{C_COMMIT}/{C_EVENTS_ROOT}/{n}.json": sha(raw) for n, raw in c_events.items()},
            },
        },
        "profiles": PROFILES,
        "layers": LAYERS,
        "files": {p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())},
        "cases": cases,
    }
    manifest_raw = hand.dumps(manifest)
    v02.validate_manifest(manifest_raw, files=blobs)
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (destination / "manifest.json").write_bytes(manifest_raw)
    return manifest


# ---------------------------------------------------------------- canonical helpers


def retrieval_summary(retrieval):
    if retrieval is None:
        return {"retrieval_sha256": None, "items": None, "excluded": None}
    return {
        "retrieval_sha256": sha(encoded(retrieval)),
        "items": [[e["handle"], e["entry_id"], e["applicability"]] for e in retrieval["items"]],
        "excluded": [[e["entry_id"], e["reason"]] for e in retrieval["excluded"]],
    }


def run_knowledge_session(control, folders):
    from server.report.knowledge_v1 import load_knowledge_v1

    def action():
        kb = load_knowledge_v1(str(folders[control["bundle"]]), control["expected_manifest_sha256"],
                               control["approval_policy_ref"], control["purpose"],
                               control["allow_synthetic"])
        return KnowledgeAdapter.from_validated(kb, expected_manifest_sha256=control["port_manifest_sha256"],
                                               policy=control["approval_policy_ref"], mode=control["mode"])

    result, port = observe(action)
    return {
        **result,
        "manifest_sha256": port.manifest_sha256 if port else None,
        "knowledge_version": port.knowledge_version if port else None,
        "entry_ids": sorted(r["payload"]["entry_id"] for r in json.loads(port.entries_json)) if port else None,
    }


def run_strict(req_raw, snap_raw, retrieval, raw, policy, support, control):
    trace = {}
    catalog = json.loads(policy)["catalog"]

    def action():
        req = request(req_raw, snap_raw, request_id=json.loads(req_raw)["request_id"],
                      class_map=class_map_of(control["class_map"]),
                      kb=SimpleNamespace(manifest_sha256=control["manifest_sha256"],
                                         policy=control["approval_policy_ref"]))
        return validate(raw, req=req, retrieval=retrieval, catalog=catalog,
                        support=frozenset(tuple(r) for r in json.loads(support)), trace=trace)

    result, draft = observe(action)
    return {**result, "checks": trace or None, "draft_sha256": sha(encoded(draft)) if draft else None}


def attempt_record(*, record, folder, req, snap, event, pins, case_id, validator_sha):
    """v0.2 local record on the attempt path, assembled from one analyze journal."""
    names = {"retrieval": "RETRIEVAL.json", "prompt": "PROMPT.bin", "raw_output": "RAW_OUTPUT.bin",
             "attempt": "ATTEMPT.json", "validation": "VALIDATION.json"}
    art = {"event": event, "request": req, "snapshot": snap}
    for name, file in names.items():
        if (folder / file).exists():
            art[name] = (folder / file).read_bytes()
    if record["draft"] is not None:
        art["draft"] = encoded(record["draft"])
    call_pins = copy.deepcopy(pins)
    call_pins["fixture_pin"]["case_id"] = case_id
    call = {"schema_version": v02.CALL_VERSION, "snapshot_profile": v02.SNAPSHOT_PROFILE,
            "request_id": record["request_id"], "parent_request_id": None,
            **{k: v01.artifact_ref(a, art[a]) for k, a in
               (("event_body", "event"), ("snapshot", "snapshot"), ("request", "request"))},
            **call_pins}
    art["call"] = v01.canonical_bytes(call)
    state = "blocked" if record["fallback_signal"] == "blocked" else record["generation_state"]
    r = {
        "schema_version": v02.RECORD_VERSION,
        "request_id": record["request_id"],
        "parent_request_id": None,
        "parent_reason": "initial_attempt",
        "event_id": json.loads(snap)["event_id"],
        "event_schema_version": "nova508.inspection_event.v0.2",
        "event_body": v01.artifact_ref("event", event),
        "server_body_sha256": None,
        "server_body_reason": "not_computed_offline",
        "snapshot_profile": v02.SNAPSHOT_PROFILE,
        "created_at": hand.p1.CREATED_AT,
        "platform": "jvm_test",
        "execution_location": "test_process",
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "model_sha256": None,
        "model_reason": "not_applicable_synthetic_stub",
        "validator_contract_ref": "L:b23d8dc",
        "validator_artifact_sha256": validator_sha,
        **call_pins,
        "attempt_version": record["schema"],
        "validation_version": VALIDATION_VERSION if "validation" in art else None,
        "terminal_state": state,
        "admission_error": None,
        "fallback_signal": record["fallback_signal"],
        "storage_receipt_key": record["request_id"],
    }
    for name in v02.REF_NAMES:
        if name in art:
            r[name], r[name + "_reason"] = v01.artifact_ref(name, art[name]), None
        else:
            r[name], r[name + "_reason"] = None, v02.NOT_PRODUCED
    return v01.canonical_bytes(r), art


def record_mutation(cid, built):
    """Hand mutations of produced records (minispec 18 §5.5 local_record)."""

    def load(base):
        rec, art = built[base]
        return json.loads(rec), dict(art)

    def finish(r, art):
        return v01.canonical_bytes(r), art

    def swap_attempt(r, art, change):
        a = json.loads(art["attempt"])
        change(a)
        art["attempt"] = encoded(a)
        r["attempt"] = v01.artifact_ref("attempt", art["attempt"])

    if cid == "R2_neg_failed_with_draft":
        r, art = load("R2_failed_strict_json")
        _, good = load("R2_completed_n1")
        art["draft"] = good["draft"]
        r["draft"], r["draft_reason"] = v01.artifact_ref("draft", art["draft"]), None
        return (*finish(r, art), "R2_failed_strict_json")
    if cid == "R2_neg_cancel_with_validation":
        r, art = load("R2_cancelled_after_output")
        _, good = load("R2_completed_n1")
        # Single defect: the cancelled ATTEMPT and record consistently claim a VALIDATION artifact.
        art["validation"] = good["validation"]
        swap_attempt(r, art, lambda a: a.update(validation_sha256=sha(art["validation"]),
                                                validation_reason=None,
                                                validation_version=VALIDATION_VERSION))
        r["validation"], r["validation_reason"] = v01.artifact_ref("validation", art["validation"]), None
        r["validation_version"] = VALIDATION_VERSION
        return (*finish(r, art), "R2_cancelled_after_output")
    if cid == "R2_neg_validator_mismatch":
        r, art = load("R2_completed_n1")
        r["validator_artifact_sha256"] = sha(b"SYN-other-validator")
        return (*finish(r, art), "R2_completed_n1")
    if cid == "R2_neg_finish_without_raw":
        r, art = load("R2_failed_timeout")
        swap_attempt(r, art, lambda a: a.update(finish_reason="stop"))
        return (*finish(r, art), "R2_failed_timeout")
    if cid == "R2_neg_raw_without_finish":
        r, art = load("R2_completed_n1")
        swap_attempt(r, art, lambda a: a.pop("finish_reason"))
        return (*finish(r, art), "R2_completed_n1")
    if cid == "R2_neg_output_only_tokens":
        r, art = load("R2_failed_timeout")
        swap_attempt(r, art, lambda a: a.update(tokens={"output": 10}))
        return (*finish(r, art), "R2_failed_timeout")
    if cid == "R2_neg_attempt_null_reason":
        r, art = load("R2_failed_timeout")
        r["draft_reason"] = "stage_not_run"
        return (*finish(r, art), "R2_failed_timeout")
    if cid == "R2_neg_draft_tamper":
        r, art = load("R2_completed_n1")
        d = json.loads(art["draft"])
        d["statements"] = list(reversed(d["statements"]))
        art["draft"] = encoded(d)
        r["draft"] = v01.artifact_ref("draft", art["draft"])
        return (*finish(r, art), "R2_completed_n1")
    if cid == "R2_neg_terminal_state":
        r, art = load("R2_failed_timeout")
        r["terminal_state"] = "completed"
        return (*finish(r, art), "R2_failed_timeout")
    raise KeyError(cid)


RUNTIME = {
    "RT_cancel_before_generation": {"cancel": [True]},
    "RT_cancel_after_output": {"cancel": [False, True]},
    "RT_timeout": {"raise": "TimeoutError"},
    "RT_oom": {"raise": "MemoryError"},
    "RT_interrupted": {"raise": "InterruptedError"},
    "RT_adapter_failure": {"raise": "RuntimeError"},
    "RT_finish_length": {"finish": "length"},
    "RT_finish_other": {"finish": "error"},
    "RT_input_1536": {"counts": [1536, 10]},
    "RT_input_1537": {"counts": [1537, 10]},
    "RT_output_512": {"counts": [10, 512]},
    "RT_output_513": {"counts": [10, 513]},
    "RT_total_2048": {"counts": [1536, 512]},
    "RT_counter_invalid_input": {"counts": [-1, 10]},
    "RT_counter_invalid_output": {"counts": [10, "10"]},
}


def jvm_det(cat, i=0):
    return hand.det(score="0.7" + str(i), box=(str(i), "1.0", "2.0", "3.0"),
                    ci="0" if cat == 9000 else "1", cat=str(cat))


def strict_specs(catalog):
    """Strict-core cases (minispec 18 §5.5). Raw statements are inputs; results are canonical."""
    st = lambda key, **kw: statement(catalog, key, **kw)
    base1 = base_rows(catalog, 1, True)
    j1, j2 = [jvm_det(9000)], [jvm_det(9000), jvm_det(9001, 1)]
    j9000x2 = [jvm_det(9000), jvm_det(9000, 1)]
    out = []

    def add(cid, rows, *, bundle="logic_jvm", dets=j1, preset="full", hold=(False, ()), **kw):
        out.append({"id": cid, "raw": rows, "bundle": bundle, "dets": dets, "preset": preset,
                    "hold": hold, **kw})

    def with_rows(base, *extra):
        return base[:3] + list(extra) + base[3:]

    b2 = base_rows(catalog, 2, True)
    # full preset, {9000}: e0 C-action e1 C-check e2 C-def e3 C-obs e4 D9000-cause e5 D9000-check
    # full preset, {9000,9001}: ... e4 D9000-cause e5 D9000-check e6 D9001-cause e7 D9001-check
    add("SC_m1_9000_positive", with_rows(base1, st("grounded_cause", d=["d0"], e=["e4"]),
                                         st("grounded_check", d=["d0"], e=["e5"])))
    add("SC_m1_9001_det_with_9000_cause", with_rows(b2, st("grounded_cause", d=["d1"], e=["e4"])), dets=j2)
    add("SC_m1_empty_common_check", with_rows(base_rows(catalog, 0, True), st("grounded_check", e=["e1"])),
        dets=[])
    add("SC_m1_extra_category_detection", with_rows(b2, st("grounded_cause", d=["d0", "d1"], e=["e4"])), dets=j2)
    add("SC_m1_cited_category_missing", with_rows(b2, st("grounded_check", d=["d0"], e=["e5", "e7"])), dets=j2)
    add("SC_m1_cross_wiring", with_rows(b2, st("grounded_cause", d=["d1"], e=["e4"]),
                                        st("grounded_cause", d=["d0"], e=["e6"])), dets=j2)
    add("SC_m1_same_category_twice", with_rows(base_rows(catalog, 2, True),
                                               st("grounded_cause", d=["d0", "d1"], e=["e4"])), dets=j9000x2)
    add("SC_m1_domain_common_mixed", with_rows(base1, st("grounded_check", d=["d0"], e=["e1", "e5"])))
    add("SC_m1_common_with_detection", with_rows(base1, st("grounded_check", d=["d0"], e=["e1"])))
    check = st("grounded_check", d=["d0"], e=["e1", "e5"])
    add("SC_dup_permuted_handles", with_rows(base1, check, dict(check, evidence_handles=["e5", "e1"])))
    add("SC_dup_handle_in_list", with_rows(base1, st("grounded_check", d=["d0"], e=["e5", "e5"])))
    good = encoded({"statements": base1})
    add("SC_json_root_duplicate_key", good[:-1] + b',"statements":[]}')
    nested = json.dumps({"statements": base1}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    add("SC_json_nested_duplicate_key",
        nested.replace('"text":"미상"', '"text":"미상","text":"보류"', 1).encode())
    add("SC_json_same_value_duplicate", nested.replace('"text":"미상"', '"text":"미상","text":"미상"', 1).encode())
    add("SC_json_nonfinite", good[:-1] + b',"score":NaN}')
    add("SC_json_fence", b"```json\n" + good + b"\n```")
    add("SC_json_trailing_text", good + " [합성] 끝".encode())
    add("SC_json_unregistered_field", with_rows(base1, st("grounded_check", d=["d0"], e=["e5"],
                                                          extra={"confidence": "high"})))
    add("SC_multi_schema_before_reference", with_rows(base1, dict(st("grounded_check", d=["d0"], e=["e99"]),
                                                                  section="summary")))
    # partial preset, {9000}: e0..e2 unknown commons, e3 C-obs matched, e4 cause unknown, e5 check matched,
    # e6 check-extension unknown
    add("SC_scope_unknown_as_grounded", with_rows(base1, st("grounded_check", e=["e1"])), preset="partial")
    add("SC_scope_question_unknown", with_rows(base1, st("scope_question", e=["e1"])), preset="partial")
    add("SC_scope_question_on_matched", with_rows(base1, st("scope_question", d=["d0"], e=["e5"])),
        preset="partial")
    add("SC_scope_question_without_evidence", with_rows(base1, st("scope_question")), preset="partial")
    add("SC_outside_handle_absent", with_rows(base1, st("grounded_check", d=["d0"], e=["e5"])), preset="mismatch")
    add("SC_wrong_kind", with_rows(base1, st("definition", e=["e1"])))
    add("SC_support_row_missing", with_rows(base1, st("grounded_check", d=["d0"], e=["e5"])),
        support_drop="SYN-JVM-D9000-check")
    add("SC_literature_as_case_observation", [st("observed", d=["d0"], e=["e3"]), *base1[1:]])
    # E01 ({302}, base contexts) and empty detections
    e1 = [hand.DETS[0]]
    add("SC_e01_n0_base", base_rows(catalog, 0, True), bundle="e01", dets=[], preset="missing")
    add("SC_e01_n1_base", base1, bundle="e01", dets=e1, preset="missing")
    add("SC_e01_hold_base", base1, bundle="e01", dets=e1, preset="missing", hold=(True, ("overexposed",)))
    add("SC_e01_302_cause_candidate", with_rows(base1, st("grounded_cause", d=["d0"])), bundle="e01", dets=e1,
        preset="missing")
    add("SC_e01_n0_observed", [st("observed"), *base1[1:]], bundle="e01", dets=[], preset="missing")
    add("SC_e01_n1_empty", [st("empty"), *base1[1:]], bundle="e01", dets=e1, preset="missing")
    for label, digit in (("ascii", "7"), ("fullwidth", "０"), ("arabic_indic", "٠"),
                         ("adlam", "\U0001e950"), ("tangsa", "\U00016ac0"), ("superscript", "²")):
        add(f"SC_nd_{label}", [base1[0], st("cause_unknown", text="[합성] 결함 " + digit + "개"), *base1[2:]])
    add("SC_order_sections_permuted", list(reversed(base1)))
    add("SC_order_detection_refs_kept", [st("observed", d=["d1", "d0"]), *b2[1:]], dets=j9000x2)
    action = st("grounded_action", e=["e0"])
    add("SC_identity_limits_permuted", with_rows(base1, action, dict(action, limitation_codes=list(
        reversed(action["limitation_codes"])))))
    add("SC_hold_candidate", with_rows(base1, st("grounded_action", e=["e0"])), hold=(True, ("blur",)))
    add("SC_hold_grounded_check", with_rows(base1, st("grounded_check", d=["d0"], e=["e5"])),
        hold=(True, ("blur",)))
    add("SC_missing_section", base1[:3])
    add("SC_coverage_partial", [st("observed", d=["d0"]), *b2[1:]], dets=j9000x2)
    return out


def full_specs(catalog):
    st = lambda key, **kw: statement(catalog, key, **kw)
    base1 = base_rows(catalog, 1, True)
    j1 = [jvm_det(9000)]
    j2 = [jvm_det(9000), jvm_det(9001, 1)]
    b2 = base_rows(catalog, 2, True)
    return [
        {"id": "FP_jvm_cause_check_9000", "bundle": "logic_jvm", "dets": j1, "preset": "full",
         "hold": (False, ()), "raw": base1[:3] + [st("grounded_cause", d=["d0"], e=["e4"]),
                                                   st("grounded_check", d=["d0"], e=["e5"])] + base1[3:]},
        {"id": "FP_jvm_two_categories", "bundle": "logic_jvm", "dets": j2, "preset": "full",
         "hold": (False, ()), "raw": b2[:3] + [st("grounded_cause", d=["d0"], e=["e4"]),
                                               st("grounded_cause", d=["d1"], e=["e6"]),
                                               st("grounded_check", d=["d1"], e=["e7"])] + b2[3:]},
        {"id": "FP_jvm_scope_question", "bundle": "logic_jvm", "dets": j1, "preset": "partial",
         "hold": (False, ()), "raw": base1[:3] + [st("scope_question", e=["e0", "e1", "e2"]),
                                                   st("literature_observation", e=["e3"])] + base1[3:]},
        {"id": "FP_bad_json_raw", "bundle": "e01", "dets": [hand.DETS[0]], "preset": "missing",
         "hold": (False, ()), "raw": b'{"statements":[' + "[합성]".encode()},
    ]


# ---------------------------------------------------------------- observation (never reads expected)

_PORTS: dict = {}


def _ports(root: Path):
    key = str(root)
    if key not in _PORTS:
        _PORTS[key] = load_ports({n: root / "bundles" / n for n in BUNDLES})
    return _PORTS[key]


def run_case(case, root):
    root = Path(root)
    inputs = case["inputs"]
    read = lambda key: (root / inputs[key]).read_bytes()
    layer = case["layer"]
    if layer == "stub_set":
        control = json.loads(read("controls"))
        files = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, _ = observe(lambda: stub.check_stub_set(read("stub_set"), files=files, app=control["app"]))
        return result
    if layer == "stub_selector":
        listing = v01._plain(v02.read_json(read("stub_set")))
        return {"diagnostic": None, **stub.select_case(listing, v01._plain(v02.read_json(read("request"))))}
    if layer == "knowledge_session":
        control = json.loads(read("controls"))
        return run_knowledge_session(control, {control["bundle"]: root / "bundles" / control["bundle"]})
    if layer == "knowledge_retrieval":
        control, query = json.loads(read("controls")), json.loads(read("query"))
        port = _ports(root)[control["bundle"]][1]
        result, retrieval = observe(lambda: port.retrieve(
            request_id=query["request_id"], category_ids=set(query["category_ids"]),
            context=query["context"], query=query["question"]))
        return {**result, **retrieval_summary(retrieval)}
    if layer == "strict_core":
        return run_strict(read("request"), read("snapshot"), json.loads(read("retrieval")), read("raw"),
                          read("policy"), read("support"), json.loads(read("controls")))
    if layer in ("app_pipeline", "full_pipeline", "runtime"):
        control = json.loads(read("controls"))
        port = _ports(root)[control["bundle"]][1]
        rows = [tuple(r) for r in json.loads(read("support"))]
        with tempfile.TemporaryDirectory() as tmp:
            if layer == "app_pipeline":
                listing = stub.check_stub_set(
                    read("stub_set"),
                    files={k: (root / p).read_bytes() for k, p in control["artifact_files"].items()},
                    app=control["app"])
                chosen = stub.select_case(listing, v01._plain(v02.read_json(read("request"))))
                case_doc = next(c for c in listing["cases"] if c["case_id"] == chosen["case_id"])
                ref = case_doc["raw_output"]
                raw = (root / control["artifact_files"][ref["path"]]).read_bytes() if ref else None
                capture = stub.RetrievalCapture(port)
                record, folder = run_analyze(
                    request_raw=read("request"), snapshot_raw=read("snapshot"), port=capture,
                    policy=read("policy"), support_rows=rows,
                    generator=stub.generator(case_doc, raw, capture), counter=stub.counter(case_doc),
                    journal_root=Path(tmp))
                return {"case_id": chosen["case_id"], **pipeline_result(record, folder)}
            generate, counter, cancel = scenario_hooks(control.get("scenario", {}), read("raw"))
            record, folder = run_analyze(
                request_raw=read("request"), snapshot_raw=read("snapshot"), port=port,
                policy=read("policy"), support_rows=rows, generator=generate, counter=counter,
                cancelled=cancel, journal_root=Path(tmp))
            return pipeline_result(record, folder)
    if layer == "snapshot_c":
        control = json.loads(read("controls"))
        result, raw = observe(lambda: v02.derive_snapshot(
            read("event"), class_map=class_map_of(control["class_map"]),
            class_map_version=control["class_map_version"]))
        return {**result, "snapshot_sha256": sha(raw) if raw is not None else None}
    if layer == "admission_c":
        control = json.loads(read("controls"))
        artifacts = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, out = observe(lambda: v02.admit(
            read("call"), artifacts=artifacts, trusted_pins=control["trusted_pins"],
            class_map=class_map_of(control["class_map"]),
            used_request_ids=frozenset(control["used_request_ids"])))
        listing = v01._plain(v02.read_json((root / control["stub_set"]).read_bytes()))
        chosen = stub.select_case(listing, v01._plain(v02.read_json(artifacts["request"])))
        call = v01._plain(v02.read_json(read("call")))
        return {**result, "snapshot_sha256": out["snapshot_sha256"] if out else None,
                "case_id": chosen["case_id"] if chosen["case_id"] == call["fixture_pin"]["case_id"] else None}
    if layer == "fallback_template":
        control = json.loads(read("controls"))
        tpl = stub.template_bytes(json.loads(read("policy"))["catalog"], control["n"], control["missing"])
        strict = run_strict(read("request"), read("snapshot"), json.loads(read("retrieval")), tpl,
                            read("policy"), read("support"), control)
        return {"template_sha256": sha(tpl), **{k: strict[k] for k in ("valid", "primary_code", "stage",
                                                                       "draft_sha256")}}
    if layer == "local_record":
        control = json.loads(read("controls"))
        artifacts = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, _ = observe(lambda: v02.validate_local_record(read("record"), artifacts=artifacts))
        return result
    raise ValueError("unknown layer")


def observe_all(root) -> dict:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    return {c["case_id"]: run_case(c, root) for c in manifest["cases"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--d-snapshot", type=Path, required=True)
    parser.add_argument("--observe", type=Path)
    parser.add_argument("--write-configs", action="store_true")
    args = parser.parse_args()
    check_d_snapshot(args.d_snapshot)
    if args.observe:
        print(json.dumps(observe_all(args.observe), ensure_ascii=False, sort_keys=True))
        return
    if args.write_configs:
        bundles = d_bundle_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            folders = {}
            for name, files in bundles.items():
                folders[name] = Path(tmp).resolve() / name
                folders[name].mkdir()
                for f, raw in files.items():
                    (folders[name] / f).write_bytes(raw)
            for path, raw in config_bytes(load_ports(folders)).items():
                with (ROOT / path).open("xb") as stream:
                    stream.write(raw)
        return
    manifest = build_phase2(args.output, d_snapshot=args.d_snapshot)
    print(json.dumps({"dataset_version": DATASET, "cases": len(manifest["cases"]),
                      "manifest_sha256": sha((args.output / "manifest.json").read_bytes())}))


if __name__ == "__main__":
    sys.exit(main())

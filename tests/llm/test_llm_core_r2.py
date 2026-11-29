"""Core revision acceptance tests; explicit baseline mode demonstrates the old defects."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm.knowledge_adapter import StrictFailure, encoded, sha

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "tests/llm/fixtures/s1_phone_p2_v03"
BASELINE = os.environ.get("LLM_CORE_R2_BASELINE") == "1"
SUFFIX = "" if BASELINE else "_r2"


@pytest.fixture(scope="module")
def core():
    return SimpleNamespace(
        validation=importlib.import_module("llm.statement_validation" + SUFFIX),
        adapter=importlib.import_module("llm.statement_adapter" + SUFFIX),
    )


def components():
    if not (PRIOR / "manifest.json").is_file():
        pytest.skip("requires separately supplied phone contract fixtures")
    manifest = json.loads((PRIOR / "manifest.json").read_bytes())
    case = next(c for c in manifest["cases"] if c["case_id"] == "R2_failed_strict_json")
    controls = json.loads((PRIOR / case["inputs"]["controls"]).read_bytes())
    artifacts = {k: (PRIOR / p).read_bytes() for k, p in controls["artifact_files"].items()}
    req = json.loads(artifacts["request"])
    retrieval = json.loads(artifacts["retrieval"])
    port = SimpleNamespace(
        manifest_sha256=req["bundle_ref"]["manifest_sha256"],
        policy=req["bundle_ref"]["approval_policy_ref"],
        class_map_json=encoded({"index_to_category": [{"class_index": 0, "category_id": 302}]}),
        retrieve=lambda **_: retrieval,
    )
    return {
        "request_id": req["request_id"], "request_raw": artifacts["request"],
        "snapshot_raw": artifacts["snapshot"], "kb": port,
        "policy": (PRIOR / "app_e01/policy.json").read_bytes(),
        "support": frozenset(tuple(r) for r in json.loads((PRIOR / "app_e01/support_e01.json").read_bytes())),
    }


def run(core, tmp_path, raw, *, finish="stop", cancel=lambda: False, journal=None):
    args = components()
    result = core.adapter.analyze(
        **args, policy_sha256=sha(args["policy"]),
        journal=journal or core.adapter.AttemptJournal(tmp_path),
        generator=lambda _: (raw, finish), token_counter=lambda _: 10, cancelled=cancel,
    )
    folder = tmp_path / args["request_id"]
    return result, folder


LIMITS = [
    ("depth65", b"[" * 65 + b"0" + b"]" * 65),
    ("depth1100", b"[" * 1100 + b"0" + b"]" * 1100),
    ("integer65", b"9" * 65), ("integer4301", b"9" * 4301),
    ("number65", b"0." + b"1" * 63),
    ("exponent5", b"1e00000"),
    ("limit_before_nan", b"[NaN,1e00000]"),
    ("limit_before_duplicate", b'[{"a":0,"a":1},1e00000]'),
]


@pytest.mark.parametrize("name,raw", LIMITS, ids=[r[0] for r in LIMITS])
def test_reader_limits(core, name, raw):
    with pytest.raises(StrictFailure) as info:
        core.validation.parse(raw)
    assert (info.value.code, info.value.stage) == ("INVALID_JSON", "parse")


@pytest.mark.parametrize("raw", [b"[" * 64 + b"0" + b"]" * 64, b"9" * 64,
                                 b"0." + b"1" * 62, b"1e0000", b'"' + b"[" * 80 + b'"'])
def test_reader_accepts_limit_boundaries(core, raw):
    core.validation.parse(raw)


@pytest.mark.parametrize("raw,code", [(b'{"a":0,"a":1}', "DUPLICATE_JSON_KEY"),
                                      (b"[NaN,0]", "NONFINITE_NUMBER"),
                                      (b'[{"a":0,"a":1},NaN]', "DUPLICATE_JSON_KEY"),
                                      (b'[NaN,{"a":0,"a":1}]', "NONFINITE_NUMBER")])
def test_parser_preserves_first_error(core, raw, code):
    with pytest.raises(StrictFailure) as info:
        core.validation.parse(raw)
    assert (info.value.code, info.value.stage) == (code, "parse")


@pytest.mark.parametrize("name,raw", LIMITS[:4], ids=[r[0] for r in LIMITS[:4]])
def test_raw_limits_complete_audit(core, tmp_path, name, raw):
    result, folder = run(core, tmp_path, raw)
    assert (result["errors"][0]["code"], result["errors"][0]["stage"]) == ("INVALID_JSON", "parse")
    assert result["raw_validity"] == "invalid"
    assert result["draft"] is None and not result["first_output_valid"]
    assert result["validation_checks"] == {"json": "failed", "schema": "not_run", "references": "not_run", "semantic_support": "not_run"}
    assert (folder / "RAW_OUTPUT.bin").read_bytes() == raw
    assert json.loads((folder / "VALIDATION.json").read_bytes())["valid"] is False
    assert sha((folder / "VALIDATION.json").read_bytes()) == result["validation_sha256"]


@pytest.mark.parametrize("phase", ["json", "schema", "references", "semantic_support", "after_checks"])
@pytest.mark.parametrize("kind,code", [(RuntimeError, "ADAPTER_FAILURE"), (TimeoutError, "TIMEOUT"),
                                      (MemoryError, "OOM"), (InterruptedError, "INTERRUPTED")])
def test_validation_exception_is_uncompleted(core, tmp_path, monkeypatch, phase, kind, code):
    def broken(*args, trace, **kwargs):
        names = ["json", "schema", "references", "semantic_support"]
        n = names.index(phase) if phase in names else 4
        trace.update({name: "passed" if i < n else "failed" if i == n else "not_run"
                      for i, name in enumerate(names)})
        raise kind("[합성] 검증 내부 장애")
    monkeypatch.setattr(core.adapter, "validate", broken)
    result, folder = run(core, tmp_path, b"{}")
    error = result["errors"][0]
    assert (error["code"], error["stage"]) == (code, "validation")
    assert result["raw_validity"] == "invalid" and result["draft"] is None
    assert result["generation_state"] == "failed" and result["fallback_signal"] == "template_requested"
    checks = list(result["validation_checks"].values())
    assert checks.count("failed") == 1
    if phase == "after_checks":
        assert error["reason"] == "검사 뒤 구성 실패"
        assert result["validation_checks"]["semantic_support"] == "failed"
    assert json.loads((folder / "VALIDATION.json").read_bytes())["errors"] == result["errors"]


@pytest.mark.parametrize("key", [r"\ud800", r"\udc00", r"\udc00\ud800", r"\ud800\ud800"])
def test_surrogate_duplicate_retains_first_error_and_audit(core, tmp_path, key):
    raw = ('{"' + key + '":0,"' + key + '":1}').encode()
    result, folder = run(core, tmp_path, raw)
    assert (result["errors"][0]["code"], result["errors"][0]["stage"]) == ("DUPLICATE_JSON_KEY", "parse")
    assert result["errors"][0]["reason"] == key
    assert result["raw_validity"] == "invalid"
    assert (folder / "RAW_OUTPUT.bin").read_bytes() == raw
    for name in ("VALIDATION.json", "ATTEMPT.json"):
        document = json.loads((folder / name).read_bytes())
        assert document["errors"] == result["errors"]


def test_single_surrogate_keeps_existing_strict_rule(core, tmp_path):
    assert core.validation.parse(b'"\\ud800"') == "\ud800"
    result, _ = run(core, tmp_path, b'{"\\ud800":0}')
    assert (result["errors"][0]["code"], result["errors"][0]["stage"]) == ("UNKNOWN_FIELD", "validation")


@pytest.mark.parametrize("finish,cancel,code,validity", [
    ("length", [False, False], "OUTPUT_TOKEN_LIMIT", "invalid"),
    ("stop", [False, True], "CANCELLED", "not_assessed"),
])
def test_generation_priority_precedes_raw_parse(core, tmp_path, finish, cancel, code, validity):
    polls = iter(cancel)
    result, folder = run(core, tmp_path, b"9" * 4301, finish=finish, cancel=lambda: next(polls))
    assert result["errors"][0]["code"] == code and result["raw_validity"] == validity
    assert result["validation_sha256"] is None and not (folder / "VALIDATION.json").exists()


@pytest.mark.parametrize("limit", [0, 640, 4300])
def test_integer_setting_independence(limit):
    code = '''
import importlib, json, sys
parse = importlib.import_module(sys.argv[1]).parse
sys.set_int_max_str_digits(int(sys.argv[2]))
out = []
for n in (64,65,640,641,4300,4301):
    try:
        parse(b"9" * n)
        out.append("accepted")
    except Exception as exc:
        out.append(getattr(exc,"code",type(exc).__name__))
print(json.dumps(out))
'''
    proc = subprocess.run([sys.executable, "-B", "-c", code, "llm.statement_validation" + SUFFIX, str(limit)],
                          cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == ["accepted"] + ["INVALID_JSON"] * 5

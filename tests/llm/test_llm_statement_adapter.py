import copy
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from test_llm_statement_strict import ROOT, components

from llm.knowledge_adapter import KnowledgeAdapter, StrictFailure, encoded, sha
from llm.statement_adapter import AttemptJournal, Cancelled, analyze, metrics


def run(tmp_path, c=None, **options):
    c = c or components()
    return analyze(
        request_id=c["req"]["request_id"],
        request_raw=c["request_raw"],
        snapshot_raw=c["snapshot_raw"],
        kb=c["kb"],
        policy=c["policy"],
        policy_sha256=c["pin"],
        journal=AttemptJournal(tmp_path),
        token_counter=options.pop("token_counter", lambda _: 10),
        support=c["support"],
        **options,
    )


def test_component_stub_to_c_boundary_preserves_source_and_adds_no_storage_claim(tmp_path):
    c = components()
    before = c["snapshot_raw"]
    result = run(tmp_path, c)
    assert result["first_output_valid"] and result["generator_mode"] == "synthetic_stub"
    assert result["fallback_signal"] == "none" and c["snapshot_raw"] == before
    folder = tmp_path / c["req"]["request_id"]
    assert sha((folder / "RAW_OUTPUT.bin").read_bytes()) == result["raw_output_sha256"]
    assert json.loads((folder / "ATTEMPT.json").read_text()) == result
    assert set(result["validation_checks"].values()) == {"passed"}
    assert result["timings"] is None and result["memory"] is None
    assert not any(k in result for k in ("stored", "ack", "server_report_id"))
    original = (folder / "ATTEMPT.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(tmp_path, c)
    assert (folder / "ATTEMPT.json").read_bytes() == original


def test_full_context_still_returns_input_confirmation_and_unknown_scratch_cause(tmp_path):
    c = components()
    doc = json.loads(c["request_raw"])
    for key in (
        "coating_product",
        "inspection_area",
        "exposure",
        "depth_observation",
        "process_stage",
    ):
        doc["context"][key] = {"value": "SYN-human-observation", "origin": "human"}
    c["request_raw"] = encoded(doc)
    result = run(tmp_path, c)
    assert result["first_output_valid"]
    assert result["draft"]["statements"][2]["text"] == "입력한 검사 조건이 맞는지 확인해 주세요."
    assert result["draft"]["statements"][1]["text"] == "미상"


@pytest.mark.parametrize(
    "error,code,signal",
    [
        (TimeoutError, "TIMEOUT", "template_requested"),
        (MemoryError, "OOM", "template_requested"),
        (Cancelled, "CANCELLED", "defer"),
        (InterruptedError, "INTERRUPTED", "template_requested"),
    ],
)
def test_runtime_failure_records_no_output_without_retry(tmp_path, error, code, signal):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        raise error()

    result = run(tmp_path, generator=generate)
    assert len(calls) == 1 and result["errors"][0]["code"] == code
    assert result["fallback_signal"] == signal and result["draft"] is None
    assert result["raw_output_sha256"] is None and result["no_output_reason"] == code


def test_token_limits_and_cancel_never_trim_or_accept_partial_json(tmp_path):
    calls = []

    def forbidden(prompt):
        calls.append(prompt)
        raise AssertionError("must not generate")

    result = run(tmp_path / "input", token_counter=lambda _: 1537, generator=forbidden)
    assert result["errors"][0]["code"] == "TOKEN_BUDGET_EXCEEDED" and not calls
    result = run(tmp_path / "cancel", cancelled=lambda: True, generator=forbidden)
    assert result["generation_state"] == "cancelled" and not calls
    raw = encoded({"statements": []})
    result = run(tmp_path / "output", generator=lambda _: (raw, "length"))
    assert result["errors"][0]["code"] == "OUTPUT_TOKEN_LIMIT"
    assert result["raw_output_sha256"] == sha(raw) and result["draft"] is None
    counts = iter([1536, 512])
    c = components()
    result = run(tmp_path / "boundary", c, token_counter=lambda _: next(counts))
    assert result["first_output_valid"] and result["budget_status"] == "proposal_not_resource_gate"


def test_raw_failure_and_c_template_receipt_do_not_replace_first_output(tmp_path):
    raw = b'{"statements":[],"statements":[]}'
    bad = run(tmp_path / "bad", generator=lambda _: (raw, "stop"))
    assert (
        bad["errors"][0]["code"] == "DUPLICATE_JSON_KEY"
        and bad["fallback_signal"] == "template_requested"
    )
    assert bad["validation_checks"]["json"] == "failed"
    before = copy.deepcopy(bad)
    receipt = {
        bad["request_id"]: {
            "request_id": bad["request_id"],
            "mode": "template",
            "valid": True,
            "validation_sha256": "a" * 64,
        }
    }
    values = metrics([bad], receipt)
    assert (
        values["first_output_error_rate"]["value"] == 1 and values["final_valid_rate"]["value"] == 1
    )
    assert bad == before and metrics([bad])["final_valid_rate"]["value"] == 0
    assert metrics([])["first_output_error_rate"]["value"] is None


def test_input_corruption_blocks_fallback_and_retry_gets_new_id(tmp_path):
    c = components()
    c["request_raw"] = c["request_raw"].replace(b"0.75", b"0.99")
    result = run(tmp_path, c)
    assert (
        result["errors"][0]["code"] == "NUMERIC_REWRITE" and result["fallback_signal"] == "blocked"
    )
    c = components()
    parent = c["req"]["request_id"]
    next_id = str(uuid.UUID(int=3))
    doc = json.loads(c["request_raw"])
    doc["request_id"] = next_id
    c["request_raw"] = encoded(doc)
    c["req"]["request_id"] = next_id
    retried = run(tmp_path, c, parent_request_id=parent)
    assert retried["parent_request_id"] == parent and retried["first_output_valid"]
    assert (tmp_path / parent / "ATTEMPT.json").exists() and (
        tmp_path / next_id / "ATTEMPT.json"
    ).exists()


def test_production_bad_pins_and_unapproved_ports_fail_explicitly():
    for change, code in [
        (lambda c: c["port"].manifest.update(synthetic=False), "BUNDLE_HASH_MISMATCH"),
        (lambda c: c["port"].manifest.update(purpose="rag_index"), "BUNDLE_HASH_MISMATCH"),
        (lambda c: c["port"].entries[0].approval.update(actor_type="ai"), "UNAPPROVED_EVIDENCE"),
        (lambda c: c["port"].entries[0].approval.update(unresolved="fix"), "UNAPPROVED_EVIDENCE"),
    ]:
        c = components()
        change(c)
        with pytest.raises(StrictFailure, match=code):
            KnowledgeAdapter.from_validated(
                c["port"], expected_manifest_sha256=c["kb"].manifest_sha256, policy=c["kb"].policy
            )
    c = components()
    with pytest.raises(StrictFailure, match="UNSUPPORTED_VERSION"):
        KnowledgeAdapter.from_validated(
            c["port"],
            expected_manifest_sha256=c["kb"].manifest_sha256,
            policy=c["kb"].policy,
            mode="production",
        )


def test_metrics_match_separate_sql_count_and_reject_wrong_receipts():
    attempts = []
    for i, (raw, valid, signal, state) in enumerate(
        [
            (True, True, "none", "completed"),
            (True, False, "template_requested", "failed"),
            (False, False, "template_requested", "failed"),
            (False, False, "defer", "cancelled"),
        ]
    ):
        attempts.append(
            {
                "request_id": str(uuid.UUID(int=i + 1)),
                "raw_output_sha256": "a" * 64 if raw else None,
                "first_output_valid": valid,
                "raw_validity": "valid" if valid else "invalid" if raw else "not_assessed",
                "fallback_signal": signal,
                "generation_state": state,
            }
        )
    receipts = {
        a["request_id"]: {
            "request_id": a["request_id"],
            "mode": "template",
            "valid": i == 1,
            "validation_sha256": "b" * 64,
        }
        for i, a in enumerate(attempts)
        if a["fallback_signal"] == "template_requested"
    }
    db = sqlite3.connect(":memory:")
    db.execute("create table attempts(raw int, valid int)")
    db.executemany(
        "insert into attempts values(?,?)",
        [(a["raw_output_sha256"] is not None, a["first_output_valid"]) for a in attempts],
    )
    n, raw, bad_raw, valid = db.execute(
        "select count(*),sum(raw),sum(raw and not valid),sum(valid) from attempts"
    ).fetchone()
    result = metrics(attempts, receipts)
    assert result["first_output_error_rate"]["value"] == bad_raw / raw == 0.5
    assert result["first_attempt_failure_rate"]["value"] == (n - valid) / n == 0.75
    assert result["final_valid_rate"]["value"] == (valid + 1) / n == 0.5
    assert result["fallback_valid_rate"]["value"] == 0.5 and result["cancelled"] == 1
    with pytest.raises(StrictFailure, match="UNKNOWN_ID"):
        metrics(attempts + [attempts[0]])
    with pytest.raises(StrictFailure, match="UNKNOWN_ID"):
        metrics(attempts, {"other": {}})
    receipts[attempts[1]["request_id"]]["validation_sha256"] = "x" * 64
    with pytest.raises(StrictFailure, match="TYPE_MISMATCH"):
        metrics(attempts, receipts)


def test_policy_bytes_and_cancel_after_output_preserve_first_raw(tmp_path):
    c = components()
    bad = copy.copy(c)
    bad["policy"] = c["policy"] + b" "
    result = run(tmp_path / "changed-policy", bad)
    assert result["errors"][0]["code"] == "BUNDLE_HASH_MISMATCH"
    assert result["fallback_signal"] == "blocked"
    raw = encoded({"statements": c["rows"]})
    values = iter([False, True])
    result = run(
        tmp_path / "cancel-after-output",
        c,
        generator=lambda _: (raw, "stop"),
        cancelled=lambda: next(values),
    )
    assert result["generation_state"] == "cancelled" and result["raw_output_sha256"] == sha(raw)
    assert result["draft"] is None and result["fallback_signal"] == "defer"
    assert result["raw_validity"] == "not_assessed"
    values = metrics([result])
    assert values["unassessed_raw"] == 1
    assert values["first_output_error_rate"]["value"] is None


def test_d_adea206_real_loader_and_readonly_golden_copy(tmp_path):
    value = os.environ.get("LLM_KV1_REVIEW_SNAPSHOT")
    if not value:
        pytest.skip("adea206 읽기 전용 검토 사본을 명시해야 함")
    snapshot = Path(value).resolve()
    source = snapshot / "tests/server/fixtures/knowledge_v1/golden"
    config = json.loads((ROOT / "configs/llm/statement_s1.json").read_text())
    assert sha((source / "manifest.json").read_bytes()) == config["d_golden_manifest_sha256"]
    golden = tmp_path / "readonly-golden"
    golden.mkdir()
    before = {}
    for p in source.iterdir():
        raw = p.read_bytes()
        before[p.name] = sha(raw)
        q = golden / p.name
        q.write_bytes(raw)
        q.chmod(0o444)
    code = """
import json,sys
from pathlib import Path
from server.report.knowledge_v1 import load_knowledge_v1
from llm.knowledge_adapter import KnowledgeAdapter,sha,encoded
from test_llm_statement_strict import components
from llm.statement_adapter import analyze,AttemptJournal,stub_response,wire_statement
config=json.loads(Path(sys.argv[2]).read_text())
kb=load_knowledge_v1(sys.argv[1],config['d_golden_manifest_sha256'],config['d_golden_approval_policy_ref'],'phone_distribution',True)
port=KnowledgeAdapter.from_validated(kb,expected_manifest_sha256=config['d_golden_manifest_sha256'],policy=config['d_golden_approval_policy_ref'])
c=components();doc=json.loads(c['request_raw']);doc['bundle_ref']={'manifest_sha256':port.manifest_sha256,'approval_policy_ref':port.policy,'synthetic':True}
bindings=[]
for kind,key in [('check','grounded_check'),('action','grounded_action')]:
    row=next(e for e in kb.entries if e.area=='common' and e.payload['kind']==kind)
    catalog=next(x for x in c['catalog'] if x['key']==key)
    bindings.append((sha(catalog['text'].encode()),row.payload['entry_id'],row.payload['entry_sha256'],catalog['section'],catalog['assertion']))
def generate(prompt):
    data=json.loads(prompt);raw,_=stub_response(prompt);body=json.loads(raw)
    for index,kind,key in [(2,'check','grounded_check'),(3,'action','grounded_action')]:
        item=next(e for e in data['evidence_as_data'] if e['area']=='common' and e['kind']==kind)
        body['statements'][index]=wire_statement(data['catalog'],key,evidence=[item['handle']])
    return encoded(body),'stop'
r=analyze(request_id=doc['request_id'],request_raw=encoded(doc),snapshot_raw=c['snapshot_raw'],kb=port,policy=c['policy'],policy_sha256=c['pin'],journal=AttemptJournal(Path(sys.argv[3])),token_counter=lambda _:10,generator=generate,support=frozenset(bindings))
assert r['first_output_valid'] and r['draft']['status']=='draft'
assert r['draft']['statements'][1]['text']=='미상'
assert [s['evidence_refs'][0]['entry_id'] for s in r['draft']['statements'][2:]]==['synthetic:common:check','synthetic:common:action']
result=json.loads((Path(sys.argv[3])/doc['request_id']/'RETRIEVAL.json').read_text())
assert not any(e['kind']=='cause' for e in result['items'])
assert any(e['kind']=='check' and e['relation']=='common_reference' for e in result['items'])
print(json.dumps({'d_entries':len(kb.entries),'valid':r['first_output_valid'],'manifest':port.manifest_sha256}))
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(snapshot), str(ROOT), str(ROOT / "tests/llm"))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(golden),
            str(ROOT / "configs/llm/statement_s1.json"),
            str(tmp_path / "attempts"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["d_entries"] == 15
    assert before == {p.name: sha(p.read_bytes()) for p in golden.iterdir()}

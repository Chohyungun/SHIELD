import csv
import json
import sqlite3
from pathlib import Path

import pytest

from llm_eval import deepseek_reconcile as reconcile

EXCERPT = "Inspect intact coating. Treat damaged areas only. The recorded value is 15 mm."
PROPOSAL = "Inspect intact coating."


def make_case(n=1, q="fix", k="fix", proposal=PROPOSAL, label="303", allowed=True):
    row = {
        "source_id": "G01",
        "pdf_page": "2",
        "source_excerpt": EXCERPT,
        "possible_causes": "",
        "action": PROPOSAL,
        "class_id": label,
        "defect_term": "",
    }
    record = {"verdict": q, "reasons": ["점검"], "fixed_text": proposal}
    old = {"verdict": k, "reason": "검토 의견", "proposed_class_id": label}
    return reconcile.Case(str(n), row, record, old, {"source_excerpt": EXCERPT}, allowed)


def faith(valid=True, excerpt=PROPOSAL):
    return {"faithful": valid, "quotes": [excerpt], "reason": "원문에서 확인"}


def arb(side="q2", conf=0.94, excerpt=PROPOSAL):
    return {"choice": side, "confidence": conf, "quotes": [excerpt], "reason": "원문에서 확인"}


def runner(*responses, deny=()):
    remaining = iter(responses)
    calls = []

    def fake(body):
        calls.append(body)
        result = next(remaining)
        if isinstance(result, Exception):
            raise result
        return result

    return reconcile.Runner(
        sqlite3.connect(":memory:"), fake, deny=deny, wait=lambda _: None
    ), calls


def test_agreements_exclude_or_keep_without_api():
    engine, calls = runner()
    excluded = reconcile.resolve(make_case(q="drop", k="drop"), engine)
    keep = reconcile.resolve(make_case(q="pass", k="pass"), engine)
    blocked = reconcile.resolve(make_case(q="fix", k="pass", allowed=False), engine)
    assert (excluded["status"], keep["status"], blocked["status"]) == (
        "excluded",
        "accepted",
        "human",
    )
    assert calls == []


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (faith(), "accepted"),
        (faith(False), "human"),
        (faith(excerpt="A non-source quote."), "human"),
    ],
)
def test_agreed_fix_requires_independent_check_and_real_quote(reply, status):
    engine, calls = runner(reply)
    row = reconcile.resolve(make_case(), engine)
    assert row["status"] == status and len(calls) == 1
    assert calls[0]["model"] == "deepseek-flash"
    assert "q2" not in json.loads(calls[0]["messages"][1]["content"])


def test_unsupported_number_or_private_text_never_sent():
    engine, calls = runner(deny=("private name",))
    for proposal in (
        "Recorded length is 25 mm.",
        "Recorded length is 15 cm.",
        "Private Name explained.",
    ):
        row = reconcile.resolve(make_case(proposal=proposal), engine)
        assert row["status"] == "human"
    assert calls == []


def test_conflict_selects_proven_q2_fix_without_repeating_check():
    engine, calls = runner(faith(), arb())
    row = reconcile.resolve(make_case(q="fix", k="pass"), engine)
    assert row["status"] == "accepted" and row["selected"] == "q2"
    assert [call["model"] for call in calls] == ["deepseek-flash", reconcile.PRO]
    assert calls[1]["thinking"] == {"type": "enabled"}


def test_k_fix_requires_actual_replacement_and_new_check():
    chosen = arb(side="k") | {"replacement": "Treat damaged areas only."}
    engine, calls = runner(chosen, faith(excerpt="Treat damaged areas only."))
    row = reconcile.resolve(make_case(q="pass", k="fix"), engine)
    assert row["status"] == "accepted" and row["proposal"] == chosen["replacement"]
    assert len(calls) == 2
    engine, calls = runner(arb(side="k"))
    assert reconcile.resolve(make_case(q="pass", k="fix"), engine)["status"] == "human"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "third", [arb(conf=0.89), arb(side="uncertain"), arb(excerpt="A hallucinated quotation.")]
)
def test_ambiguous_or_unproven_arbitration_remains_human(third):
    engine, _ = runner(faith(), third)
    assert reconcile.resolve(make_case(q="fix", k="pass"), engine)["status"] == "human"


def test_agreed_exclusion_not_sampled_and_overflow_is_retained():
    cases = [
        make_case(n, label="302" if n <= 8 else "303" if n <= 20 else "GEN") for n in range(1, 64)
    ]
    results = [
        {
            "row_id": c.row_id,
            "status": "excluded"
            if c.row_id == "1"
            else "accepted"
            if int(c.row_id) >= 48
            else "human",
            "proposal": PROPOSAL,
            "reason": "원문",
            "document_id": "G01",
            "page": "2",
        }
        for c in cases
    ]
    source = {"G01": "/private/my source.pdf"}
    primary, rest = reconcile.team_queue(cases, results, source)
    assert len(primary) == 30 and rest
    assert primary == reconcile.team_queue(cases, results, source)[0]
    rows = primary + rest
    assert len({r["row_id"] for r in rows}) == len(rows)
    assert not any(r["row_id"] == "1" for r in rows)
    assert sum("302 표본" in r["queue_reason"] for r in rows) == 5
    assert sum("자동 채택 표본" in r["queue_reason"] for r in rows) == 1
    assert all(r["human_O_X"] == "" and r["source_link"].endswith("#page=2") for r in rows)
    assert [r["priority"] for r in rows] == sorted(
        (r["priority"] for r in rows), key=("302", "303", "일반").index
    )


def test_cache_and_cost_record_successful_tokens():
    engine, calls = runner(faith())
    case = make_case()
    assert reconcile.resolve(case, engine)["status"] == "accepted"
    assert reconcile.resolve(case, engine)["status"] == "accepted"
    assert len(calls) == 1
    engine.track(
        "deepseek-flash",
        {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 250, "completion_tokens": 150},
    )
    engine.track(reconcile.PRO, None)
    cost = engine.cost()
    assert cost["models"]["deepseek-flash"]["usd_peak_for_reported_usage"] == 0.000407
    assert cost["models"][reconcile.PRO]["no_usage"] == 1


def write_csv(path: Path, row):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_cli_emits_all_required_outputs_using_fake_api(tmp_path, monkeypatch):
    original, k, prior = [tmp_path / name for name in ("source.csv", "k.csv", "q2.jsonl")]
    case = make_case()
    row = {"chunk_id": "1", **case.row}
    write_csv(original, row)
    write_csv(
        k, row | {"review_decision": "fix", "review_reason": "확인", "proposed_class_id": "303"}
    )
    first = {
        "row_id": "1",
        "review_origin": "api",
        **case.previous,
        "category_check": "ok",
        "scope_check": "ok",
        "confidence": 0.91,
    }
    prior.write_text(json.dumps(first) + "\n")
    out = tmp_path / "out"
    args = [
        "--input",
        str(original),
        "--k-review",
        str(k),
        "--reviews",
        str(prior),
        "--out",
        str(out),
    ]
    assert reconcile.main(args) == 0 and not out.exists()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-secret")

    def client(key, *, on_usage):
        def fake(body):
            on_usage(body["model"], {"prompt_tokens": 700, "completion_tokens": 80})
            return faith()

        return fake

    monkeypatch.setattr(reconcile.q2, "client", client)
    monkeypatch.setattr(reconcile.Runner, "__init__", disable_wait(reconcile.Runner.__init__))
    assert reconcile.main([*args, "--send"]) == 0
    assert json.loads((out / "automatic_decisions.jsonl").read_text())["status"] == "accepted"
    assert len(list(csv.DictReader((out / "team_review_v1.csv").open()))) == 1
    assert (out / "team_review_overflow_v1.csv").exists()
    assert json.loads((out / "cost.json").read_text())["models"]["deepseek-flash"]["responses"] == 1


def disable_wait(initializer):
    def with_no_wait(self, db, call, deny):
        initializer(self, db, call, deny, wait=lambda _: None)

    return with_no_wait


def test_conflicting_drop_requires_arbiter_and_faithful_exclusion_reason():
    picked = arb(side="k") | {"reason": PROPOSAL}
    engine, calls = runner(faith(), picked, faith())
    row = reconcile.resolve(make_case(q="fix", k="drop"), engine)
    assert row["status"] == "excluded" and row["selected"] == "k"
    assert [c["model"] for c in calls] == ["deepseek-flash", reconcile.PRO, "deepseek-flash"]

import csv
import hashlib
import io
import json
import sqlite3
from collections import Counter

import pytest

from llm_eval import deepseek_judge as j
from llm_eval import deepseek_reconcile as transport
from llm_eval import judge_report as r
from llm_eval import score

ENTRY = "a" * 64
REPORT = "한 화면 최대 2개. 표면을 확인합니다."
CONTEXT = {
    "bundle": "관찰은 스크래치입니다.",
    "context": "선박 강재",
    "required": ["유보할 원인을 설명합니다."],
    "excerpts": [{"doc_id": "G01", "page": "3", "text": "표면을 확인합니다.", "entry_id": ENTRY}],
}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def inputs(tmp_path, n=2, *, missing=False, blocked=False):
    contexts, outputs = (tmp_path / name for name in ("contexts.jsonl", "outputs.jsonl"))
    write_rows(contexts, [{"case_id": str(i), **CONTEXT} for i in range(n)])
    rows = []
    for i in range(n):
        for arm in score.ARMS:
            if missing and arm == "base_no_rag" and i == 0:
                continue
            text = f"군: {arm}\n모델명: Qwen3.5-2B\n{REPORT} [{ENTRY}]"
            if blocked and arm == "sft_rag" and i == 0:
                text += " person@example.invalid"
            rows.append(
                {
                    "case_id": str(i),
                    "arm": arm,
                    "sft_run_id": "private-internal-run",
                    "report": text,
                    "metadata": {"photo_path": "/Users/private"},
                }
            )
    write_rows(outputs, rows)
    return contexts, outputs


def response(value=2, quoted="한 화면 최대 2개.", edits=None):
    return {
        "scores": {
            k: {"value": value, "source": "report", "quote": quoted, "reason": "수치 대조"}
            for k in j.SCORES
        },
        "edits": [] if edits is None else edits,
    }


def test_blinding_order_and_unavailable_slots(tmp_path):
    inputs_paths = inputs(tmp_path, missing=True, blocked=True)
    items = j.load_items(*inputs_paths, j.SEED)
    plan = j.estimate(items, j.rubric())
    assert plan["expected_slots"] == 8 and plan["first_and_second_calls"] == 12
    assert Counter(item.unavailable for item in items) == {
        "missing_first_output": 1,
        "outbound_text_blocked": 1,
        None: 6,
    }
    first, second = j.schedules(items, j.SEED)
    assert {i.blind_id for i in first} == {i.blind_id for i in second} and first != second
    assert "같은 결함의 반복과 한 프레임 최대를 구분" in j.rubric()
    assert len({i.blind_id for i in items}) == 8
    body = j.request(first[0], j.rubric())
    user = body["messages"][1]["content"]
    assert "[G01 p.3]" in user and ENTRY not in user
    for marker in (*score.ARMS, "private-internal-run", "/Users", "Qwen3.5", first[0].blind_id):
        assert marker not in user


def test_required_evidence_and_count_rules(tmp_path):
    item = j.load_items(*inputs(tmp_path, 1), j.SEED)[0]
    valid = response(
        edits=[
            {
                "category": "required_content",
                "source": "required",
                "quote": CONTEXT["required"][0],
                "reason": "빠진 절",
            }
        ]
    )
    assert j.vector(j.validate_grade(valid, item.package))["edit_count"] == 1
    with pytest.raises(ValueError, match="Quotation is absent"):
        j.validate_grade(response(quoted="가짜 발췌"), item.package)
    with pytest.raises(ValueError, match="0, 1 or 2"):
        j.validate_grade(response(3), item.package)
    valid["edits"].append(valid["edits"][0])
    with pytest.raises(ValueError, match="duplicate"):
        j.validate_grade(valid, item.package)


def test_two_passes_call_separately_then_adjudicate_and_resume(tmp_path):
    items = j.load_items(*inputs(tmp_path, 1), j.SEED)
    calls = []

    def fake(body):
        calls.append(body)
        if body["model"] == j.PRO:
            return response(1)
        return response(2 if len(calls) <= 4 else 0)

    db = sqlite3.connect(":memory:")
    runner = transport.Runner(db, fake, wait=lambda _: None)
    ledger, order = j.grade_all(items, runner, j.SEED, j.rubric())
    assert [row["status"] for row in ledger] == ["adjudicated"] * 4
    assert all(
        j.vector(row["first"])["observation"] == 2
        and j.vector(row["second"])["observation"] == 0
        and row["final"]["observation"] == 1
        for row in ledger
    )
    assert [body["model"] for body in calls] == [j.FLASH] * 8 + [j.PRO] * 4
    assert order["first"] != order["second"]
    assert j.grade_all(items, runner, j.SEED, j.rubric()) == (ledger, order)
    assert len(calls) == 12


def test_missing_pair_is_not_replaced_with_a_synthetic_grade(tmp_path):
    items = j.load_items(*inputs(tmp_path, 1, missing=True), j.SEED)
    runner = transport.Runner(
        sqlite3.connect(":memory:"), lambda _: response(quoted="invalid"), wait=lambda _: None
    )
    ledger, _ = j.grade_all(items, runner, j.SEED, j.rubric())
    assert all(row["final"] is None for row in ledger)
    assert ledger[0]["status"] == "missing_first_output"
    assert all(row["status"] == "missing_repeated_grade" for row in ledger[1:])


def test_blind_human_sample_balanced_defaults_to_twelve(tmp_path):
    items = j.load_items(*inputs(tmp_path, 5), j.SEED)
    assert j.sample(items, 0, j.SEED) == []
    picked = j.sample(items, 12, j.SEED)
    assert picked == j.sample(items)
    assert Counter(item.arm for item in picked) == dict.fromkeys(score.ARMS, 3)
    out = io.StringIO()
    j.write_sample(out, picked)
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert len(rows) == 12 and all("arm" not in row and row["observation"] == "" for row in rows)
    assert "Qwen" not in out.getvalue()


def test_report_keeps_pairwise_missing_denominators_and_signed_effects():
    rows, q1 = [], []
    for case in ("x", "y", "z"):
        for arm in score.ARMS:
            before = int(arm.startswith("sft_")) + int(
                arm.endswith("_rag") and not arm.endswith("_no_rag")
            )
            grade = response(before)
            row = {
                "case_id": case,
                "arm": arm,
                "first": grade,
                "second": grade,
                "final": j.vector(grade),
                "status": "agreed",
            }
            if case == "y" and arm == "sft_rag":
                row.update(second=None, final=None, status="missing_repeated_grade")
            if case != "y" or arm != "sft_rag":
                q1.append({"case_id": case, "arm": arm, "passed": bool(before)})
            rows.append(row)
    got = r.report(rows, {"rows": q1}, 20)
    assert got["arms"]["sft_rag"]["planned"] == 3
    assert got["arms"]["sft_rag"]["q1_missing"] == 1
    assert got["paired_differences"]["sft_with_rag"]["observation"] == {
        "n": 2,
        "mean": 1,
        "ci95": [1, 1],
    }
    assert got["paired_differences"]["rag_base"]["q1_pass"]["mean"] == 1
    assert got["repeat_agreement_before_adjudication"]["observation"]["n"] == 11
    assert (
        got["repeat_agreement_before_adjudication"]["observation"]["quadratic_weighted_kappa"] == 1
    )
    assert (
        got["repeat_agreement_before_adjudication"]["edit_count"]["quadratic_weighted_kappa"]
        is None
    )


def test_quadratic_agreement_reports_original_disagreement():
    assert r.reliability([(0, 2), (2, 0)])["quadratic_weighted_kappa"] == -1
    assert r.reliability([(0, 0), (1, 2), (2, 2)])["exact_agreement"] == pytest.approx(2 / 3)


def test_report_cli_rejects_different_frozen_inputs(tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    q1 = tmp_path / "q1.json"
    manifest.write_text('{"outputs":"known"}')
    q1.write_text('{"input_sha256":"different","rows":[]}')
    args = ["--grades", str(tmp_path / "grades.jsonl"), "--q1", str(q1)]
    with pytest.raises(SystemExit) as raised:
        r.main(args)
    assert raised.value.code == 2 and "same frozen JSONL" in capsys.readouterr().err


def test_judge_cli_with_fake_api_and_sample_path(tmp_path, monkeypatch):
    contexts, outputs = inputs(tmp_path, 1)
    base = ["--contexts", str(contexts), "--outputs", str(outputs)]
    assert j.main([*base, "plan"]) == 0
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    original = transport.Runner.__init__

    def no_wait(self, db, call, deny):
        original(self, db, call, deny, wait=lambda _: None)

    def client(key, *, on_usage):
        def fake(body):
            assert key not in body["messages"][1]["content"]
            on_usage(body["model"], {"prompt_tokens": 200, "completion_tokens": 20})
            return response()

        return fake

    monkeypatch.setattr(transport.Runner, "__init__", no_wait)
    monkeypatch.setattr(j.q2, "client", client)
    location = tmp_path / "judged"
    assert j.main([*base, "judge", "--out", str(location)]) == 0
    assert len(j.q2.records(location / "grades.jsonl")) == 4
    assert json.loads((location / "cost.json").read_text())["models"][j.FLASH]["responses"] == 8
    q1 = tmp_path / "automatic.json"
    q1.write_text(
        json.dumps(
            {
                "input_sha256": hashlib.sha256(outputs.read_bytes()).hexdigest(),
                "rows": [
                    {"case_id": "0", "arm": arm, "passed": i < 2}
                    for i, arm in enumerate(score.ARMS)
                ],
            }
        )
    )
    table = tmp_path / "report.md"
    assert (
        r.main(
            [
                "--grades",
                str(location / "grades.jsonl"),
                "--q1",
                str(q1),
                "--table",
                str(table),
                "--replicates",
                "8",
            ]
        )
        == 0
    )
    assert j.LABEL in table.read_text() and "q1_pass" in table.read_text()
    sample_path = tmp_path / "humans.csv"
    assert j.main([*base, "sample", "--out", str(sample_path), "--n", "0"]) == 0
    assert len(sample_path.read_text().splitlines()) == 1


@pytest.fixture
def human_case(tmp_path):
    context, outputs = inputs(tmp_path, 5, missing=True)
    seed = 12345
    items = j.load_items(context, outputs, seed)
    picked = j.sample(items, seed=seed)
    sample_path = tmp_path / "human_12.csv"
    assert (
        j.main(
            [
                "--contexts",
                str(context),
                "--outputs",
                str(outputs),
                "--seed",
                str(seed),
                "sample",
                "--out",
                str(sample_path),
            ]
        )
        == 0
    )
    with sample_path.open(newline="") as file:
        blanks = list(csv.DictReader(file))
    assert [row["blind_id"] for row in blanks] == [i.blind_id for i in picked]
    assert all(all(row[key] == "" for key in j.METRICS) for row in blanks)
    rows = []
    for index, item in enumerate(items):
        original = response(1)
        final = j.vector(response(index % 3))
        status = item.unavailable or "adjudicated"
        if item.unavailable or item == picked[0]:
            final = None
            status = item.unavailable or "missing_repeated_grade"
        rows.append(
            {
                "case_id": item.case_id,
                "arm": item.arm,
                "blind_id": item.blind_id,
                "first": original,
                "second": original,
                "final": final,
                "status": status,
            }
        )
    by_blind = {row["blind_id"]: row for row in rows}
    for blank in blanks:
        final = by_blind[blank["blind_id"]]["final"]
        blank.update(final or dict.fromkeys(j.METRICS, 0))
    differing = blanks[1]
    differing["observation"] = (differing["observation"] + 1) % 3
    return rows, blanks, seed, outputs


def human_csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=j.SAMPLE_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


def test_human_cli_matches_final_grade_preserves_missing_and_reports_small_sample(
    human_case, tmp_path, capsys
):
    rows, human, seed, outputs = human_case
    grades = tmp_path / "grades.jsonl"
    with grades.open("w") as file:
        j.write_ledger(file, rows)
    digest = hashlib.sha256(outputs.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"outputs": digest, "seed": seed}))
    q1 = tmp_path / "q1.json"
    q1.write_text(json.dumps({"input_sha256": digest, "rows": []}))
    marked = tmp_path / "marked.csv"
    marked.write_text(human_csv(reversed(human)).getvalue(), encoding="utf-8-sig")
    summary = tmp_path / "summary.md"
    assert (
        r.main(
            [
                "--grades",
                str(grades),
                "--q1",
                str(q1),
                "--human-csv",
                str(marked),
                "--table",
                str(summary),
                "--replicates",
                "8",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)["human_deepseek_agreement"]
    assert payload["planned"] == 12 and payload["per_arm"] == dict.fromkeys(score.ARMS, 3)
    assert payload["missing_deepseek"] == 1 and payload["sample_seed"] == seed
    assert payload["metrics"]["grounding"]["exact_agreement"] == 1.0
    assert payload["metrics"]["observation"]["n"] == 11
    assert payload["metrics"]["observation"]["exact_agreement"] == pytest.approx(10 / 11)
    assert payload["metrics"]["observation"]["quadratic_weighted_kappa"] < 1
    assert payload["metrics"]["edit_count"]["quadratic_weighted_kappa"] is None
    rendered = summary.read_text()
    assert "조정 전 DeepSeek 반복 일치도" in rendered
    assert "사람과 DeepSeek 최종 판정의 일치도" in rendered
    assert "한 사람이 채점한 군 균형 표본 12건" in rendered


@pytest.mark.parametrize("fault", ["repeated", "substituted", "score", "incomplete"])
def test_human_sheet_cannot_swap_reports_or_drop_scores(human_case, fault):
    rows, human, seed, _ = human_case
    if fault == "repeated":
        human[1]["blind_id"] = human[0]["blind_id"]
    elif fault == "substituted":
        selected = {row["blind_id"] for row in human}
        human[0]["blind_id"] = next(
            row["blind_id"] for row in rows if row["blind_id"] not in selected
        )
    elif fault == "score":
        human[0]["grounding"] = "01"
    else:
        human.pop()
    with pytest.raises(ValueError, match="sample|invalid"):
        r.human_agreement(r.grade_index(rows), human_csv(human), seed)

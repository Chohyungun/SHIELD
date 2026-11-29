"""최종 평가 실행 준비(검증 규칙 · 게이트 검증 규칙): reopen 1회 · 원장 해시 사슬 · open 표지 ·
preflight(test 전 동결) · test 동결 대조 · holdout 이어 하기 · 지표 출력 0. 합성 실행만(실데이터 열람 0)."""

import dataclasses
import json
import re
from pathlib import Path

import pytest
import test_train_final_eval as _tfe

from training import final_eval as fe
from training import size_bins as sb
from training.evaluate import (
    DuplicateFinalEval,
    InterruptedFinalEval,
    LedgerTampered,
    line_sha256,
)

base, env = _tfe.base, _tfe.env  # 모듈 고정 학습 실행 · 시험별 작업 폴더 복사 재사용
METRIC_WORDS = ("map50", "recall", "precision", "fp_per_normal", '"tp"', "scores")


def _log_lines(work):
    return fe.access_log_path(work).read_text(encoding="utf-8").splitlines()


def _rows(work):
    return [json.loads(x) for x in _log_lines(work)]


def _boom(monkeypatch):
    """open 줄 · 표지를 쓴 뒤, 결과 파일을 하나도 게시하기 전에 끊긴다."""

    def boom(*a, **k):
        raise RuntimeError("세션 끊김(주입)")

    monkeypatch.setattr(fe, "evaluate_items", boom)


def _fz(work):
    """검증 규칙: 작업 폴더의 유일한 동결(합성 격자 2 실행). preflight 와 같은 경로."""
    p = work / "frozen.json"
    if not p.exists():
        fe.freeze_runs(work, ["loc-s1", "pooled"], p, expect_n=2)
    return p


def _test(work, data, rid="pooled", **kw):
    kw.setdefault("frozen", _fz(work))
    return fe.final_test(work, rid, data=data, approval=None, device="cpu", **kw)


def _interrupt(work, data, monkeypatch, rid="pooled", **kw):
    with monkeypatch.context() as m:
        _boom(m)
        with pytest.raises(RuntimeError, match="주입"):
            _test(work, data, rid, **kw)


# ---- 정상 1회 · 중단 뒤 reopen 1회 · 두 번째 거부 · 게시 뒤 거부 ---------------------------------------


def test_normal_once_then_everything_refused(env):
    work, data = env
    _test(work, data)
    st = fe.run_state(work, "pooled", "test")
    assert st["state"] == "done" and st["counts"] == {"open": 1, "reopen": 0, "done": 1}
    assert (fe.final_dir(work) / "pooled" / "ledger_test_open_1.json").is_file()
    with pytest.raises(DuplicateFinalEval):
        _test(work, data)
    with pytest.raises(DuplicateFinalEval, match="게시"):
        fe.reopen(work, "pooled", "test", "재시도", _fz(work))
    rows = _rows(work)
    assert rows[0]["prev_sha256"] is None
    assert all(
        rows[i]["prev_sha256"] == line_sha256(_log_lines(work)[i - 1]) for i in range(1, len(rows))
    )
    assert "elapsed_s" in rows[-1] and rows[-1]["event"] == "done"


def test_interrupt_reopen_once_then_done(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch)
    assert fe.run_state(work, "pooled", "test")["state"] == "interrupted"
    assert fe.run_state(work, "pooled", "test")["files"] == []
    with pytest.raises(InterruptedFinalEval, match="reopen 필요"):
        _test(work, data)
    with pytest.raises(ValueError, match="사유"):
        fe.reopen(work, "pooled", "test", "  ", _fz(work))
    out = fe.reopen(work, "pooled", "test", "Colab 런타임 끊김", _fz(work))
    row = _rows(work)[-1]
    assert row["event"] == "reopen" and row["reason"] == "Colab 런타임 끊김"
    assert row["prev_open_sha256"] == line_sha256(_log_lines(work)[1])  # 0 행 = freeze
    assert out["reopen_line_sha256"] == line_sha256(_log_lines(work)[-1])
    assert (fe.final_dir(work) / "pooled" / "ledger_test_reopen_1.json").is_file()
    with pytest.raises(InterruptedFinalEval, match="2회"):
        fe.reopen(work, "pooled", "test", "또", _fz(work))  # reopen 은 1회
    _test(work, data)
    st = fe.status(work, "test", ["pooled"])[0]
    assert st["state"] == "done" and st["counts"] == {"open": 2, "reopen": 1, "done": 1}
    assert [r["reason"] for r in st["reopens"]] == ["Colab 런타임 끊김"]


def test_second_interruption_is_not_resumed(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch)
    fe.reopen(work, "pooled", "test", "첫 중단", _fz(work))
    _interrupt(work, data, monkeypatch)
    assert fe.run_state(work, "pooled", "test")["state"] == "interrupted_twice"
    with pytest.raises(InterruptedFinalEval, match="중단 2회"):
        fe.reopen(work, "pooled", "test", "두 번째", _fz(work))
    with pytest.raises(InterruptedFinalEval, match="2회"):
        _test(work, data)


def test_partial_publish_refuses_reopen_and_rerun(env, monkeypatch):
    work, data = env
    real = fe.write_result

    def stop_at_main(obj, out_dir, name, **k):
        if name == "final_test.json":
            raise RuntimeError("주 결과 게시 전 끊김(주입)")
        return real(obj, out_dir, name, **k)

    with monkeypatch.context() as m:
        m.setattr(fe, "write_result", stop_at_main)
        with pytest.raises(RuntimeError, match="주입"):
            _test(work, data)
    st = fe.run_state(work, "pooled", "test")
    assert st["state"] == "partial_published" and st["files"]
    with pytest.raises(DuplicateFinalEval, match="게시"):
        fe.reopen(work, "pooled", "test", "예측만 남음", _fz(work))
    with pytest.raises(DuplicateFinalEval, match="게시"):
        _test(work, data)
    assert [r["event"] for r in _rows(work)] == ["freeze", "open"]


# ---- 원장 변조 · 표지 대조 -----------------------------------------------------------------------


def _two_runs_done(work, data):
    _test(work, data, "pooled")
    _test(work, data, "loc-s1")
    return _log_lines(work)


@pytest.mark.parametrize("how", ["delete_middle", "edit", "swap"])
def test_ledger_tampering_is_detected(env, how):
    work, data = env
    lines = _two_runs_done(work, data)
    if how == "delete_middle":
        lines = lines[:1] + lines[2:]
    elif how == "edit":
        r = json.loads(lines[1])
        r["result_sha256"] = "0" * 64
        lines[1] = json.dumps(r, sort_keys=True, ensure_ascii=False)
    else:
        lines[1], lines[2] = lines[2], lines[1]
    fe.access_log_path(work).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerTampered, match="사슬"):
        fe.status(work, "test")
    with pytest.raises(LedgerTampered):
        fe.reopen(work, "pooled", "test", "x", _fz(work))
    pf = fe.preflight(work, ["loc-s1", "pooled"], work / "frozen.json", expect_n=2)
    assert not pf["ok"] and any("사슬" in e for e in pf["errors"])


def test_lost_tail_lines_are_detected(env, monkeypatch):
    """Drive 동기화로 원장 끝 줄이 사라진 경우(게이트 a): open 줄 유실은 표지 수, done 줄 유실은 결과 파일로 잡는다."""
    work, data = env
    _interrupt(work, data, monkeypatch)
    lines = _log_lines(work)
    fe.access_log_path(work).write_text(
        lines[0] + "\n", encoding="utf-8"
    )  # 끝 open 줄 유실(freeze 만 남음)
    with pytest.raises(LedgerTampered, match="표지"):
        _test(work, data)
    with pytest.raises(LedgerTampered, match="표지"):
        fe.reopen(work, "pooled", "test", "x", _fz(work))
    fe.access_log_path(work).write_text("\n".join(lines) + "\n", encoding="utf-8")
    fe.reopen(work, "pooled", "test", "복구 확인", _fz(work))
    _test(work, data)
    lines = _log_lines(work)
    fe.access_log_path(work).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # done 유실
    st = fe.run_state(work, "pooled", "test")
    assert st["state"] == "partial_published"
    with pytest.raises(DuplicateFinalEval):
        _test(work, data)


def test_marker_line_hash_must_match(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch)
    mk = fe.final_dir(work) / "pooled" / "ledger_test_open_1.json"
    doc = json.loads(mk.read_text())
    doc["line_sha256"] = "0" * 64
    mk.write_text(json.dumps(doc))
    with pytest.raises(LedgerTampered, match="표지"):
        fe.reopen(work, "pooled", "test", "x", _fz(work))
    mk.unlink()
    with pytest.raises(LedgerTampered, match="표지"):
        fe.status(work, "test")


def test_markers_do_not_count_as_published(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch)
    names = [p.name for p in (fe.final_dir(work) / "pooled").iterdir()]
    assert names == ["ledger_test_open_1.json"] and not any(n.startswith("final_") for n in names)


# ---- reopen 의 체크포인트 · 동결 대조(게이트 b) ------------------------------------------------------


def test_reopen_requires_frozen_and_checks_identity(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch)
    with pytest.raises(fe.CheckpointMismatch, match="--frozen"):
        fe.reopen(work, "pooled", "test", "x")
    real = fe.verify_run
    for field, msg in (("checkpoint_sha256", "체크포인트 sha256"), ("result_sha256", "result")):
        with monkeypatch.context() as m:
            m.setattr(
                fe,
                "verify_run",
                lambda w, r, f=field, **k: dataclasses.replace(real(w, r, **k), **{f: "e" * 64}),
            )
            with pytest.raises(fe.CheckpointMismatch, match=msg):
                fe.reopen(work, "pooled", "test", "x", _fz(work))
    fe.reopen(work, "pooled", "test", "x", _fz(work))
    ro = _rows(work)[-1]
    assert ro["model_state_sha256"] and ro["result_sha256"] and ro["frozen_manifest_sha256"]


def test_reopen_checks_checkpoint_and_frozen(env, monkeypatch):
    work, data = env
    pf = fe.preflight(work, ["loc-s1", "pooled"], work / "frozen.json", expect_n=2)
    assert pf["ok"], pf["errors"]
    frozen = work / "frozen.json"
    _interrupt(work, data, monkeypatch, frozen=frozen)
    with pytest.raises(fe.CheckpointMismatch, match="--frozen"):
        fe.reopen(work, "pooled", "test", "x")
    real = fe.verify_run
    with monkeypatch.context() as m:
        m.setattr(
            fe,
            "verify_run",
            lambda w, r, **k: dataclasses.replace(real(w, r, **k), checkpoint_sha256="e" * 64),
        )
        with pytest.raises(fe.CheckpointMismatch, match="open 줄"):
            fe.reopen(work, "pooled", "test", "x", frozen)
    other = work / "other.json"
    other.write_bytes(frozen.read_bytes() + b"\n")
    with pytest.raises(fe.EvalAssetDenied):
        fe.reopen(work, "pooled", "test", "x", other)  # 원장에 기록되지 않은 동결 파일
    real_load = fe.load_frozen
    with monkeypatch.context() as m:  # 원장에 기록된 다른 동결 목록(sha 다름)
        m.setattr(fe, "load_frozen", lambda w, f: (real_load(w, f)[0], "d" * 64))
        with pytest.raises(fe.CheckpointMismatch, match="동결 sha256"):
            fe.reopen(work, "pooled", "test", "x", frozen)
    fe.reopen(work, "pooled", "test", "x", frozen)
    assert [r["event"] for r in _rows(work)][-1] == "reopen"


# ---- preflight · test 동결 ---------------------------------------------------------------------


def test_preflight_refuses_incomplete_without_writing(env, capsys):
    work, _ = env
    out = fe.preflight(work, ["loc-s1", "pooled", "half"], work / "frozen.json", expect_n=3)
    assert not out["ok"] and any("half" in e for e in out["errors"])
    assert not fe.access_log_path(work).exists() and not (work / "frozen.json").exists()
    with pytest.raises(SystemExit) as ex:
        fe.main(
            [
                "preflight",
                "--work",
                str(work),
                "--run-id",
                "loc-s1",
                "--run-id",
                "half",
                "--freeze-out",
                str(work / "frozen.json"),
                "--expect-n",
                "2",
            ]
        )
    assert ex.value.code == 1 and not (work / "frozen.json").exists()


def test_preflight_freezes_once_and_estimates(env):
    work, _ = env
    fz = work / "frozen.json"
    a = fe.preflight(work, ["pooled", "loc-s1"], fz, expect_n=2)
    assert a["ok"] and a["frozen"]["created"]
    assert all(r["test"] == "fresh" for r in a["runs"])
    assert all(isinstance(r["val_eval_seconds_per_round"], float) for r in a["runs"])
    assert a["estimate"]["n_to_open"] == 2 and a["estimate"]["test_inference_seconds_total"] > 0
    b = fe.preflight(work, ["loc-s1", "pooled"], fz, expect_n=2)
    assert b["ok"] and not b["frozen"]["created"] and b["frozen"]["sha256"] == a["frozen"]["sha256"]
    assert [r["event"] for r in _rows(work)] == ["freeze"]
    doc = json.loads(fz.read_text())
    doc["runs"][0]["result_sha256"] = "0" * 64
    bad = work / "frozen2.json"
    bad.write_text(json.dumps(doc))
    c = fe.preflight(work, ["loc-s1", "pooled"], bad, expect_n=2)
    assert not c["ok"]  # 원장 기록이 없는 동결 파일


def test_test_after_freeze_records_frozen_sha(env, monkeypatch):
    work, data = env
    fz = work / "frozen.json"
    sha = fe.preflight(work, ["pooled", "loc-s1"], fz, expect_n=2)["frozen"]["sha256"]
    out = _test(work, data, frozen=fz)
    res = json.loads(Path(out["file"]).read_text())
    assert res["frozen"] == {"file": "frozen.json", "sha256": sha}
    assert next(r for r in _rows(work) if r["event"] == "open")["frozen_manifest_sha256"] == sha
    a = sb.run_analysis(work, "pooled", "test")
    assert json.loads(a.path.read_bytes())["provenance_mismatch"] == []
    # 동결 뒤 실행 기록이 바뀌면 열지 않는다(동결 행 대조)
    real_load = fe.load_frozen

    def drifted(w, f):
        doc, sha = real_load(w, f)
        doc = json.loads(json.dumps(doc))
        for r in doc["runs"]:
            r["model_state_sha256"] = "0" * 64
        return doc, sha

    with monkeypatch.context() as m:
        m.setattr(fe, "load_frozen", drifted)
        with pytest.raises(fe.CheckpointMismatch, match="동결 목록 뒤"):
            _test(work, data, "loc-s1", frozen=fz)
    real = fe.verify_run
    monkeypatch.setattr(
        fe,
        "verify_run",
        lambda w, r, **k: real(w, r, **{**k, "expected_checkpoint_sha256": "e" * 64}),
    )
    with pytest.raises(fe.CheckpointMismatch):
        _test(work, data, "loc-s1", frozen=fz)


# ---- holdout 이어 하기 ---------------------------------------------------------------------------


def test_holdout_resume_rules(env, monkeypatch):
    work, data = env
    fz = work / "frozen.json"
    fe.preflight(work, ["pooled", "loc-s1"], fz, expect_n=2)
    with monkeypatch.context() as m:
        _boom(m)
        with pytest.raises(RuntimeError):
            fe.final_holdout(work, fz, data=data, approval=None, device="cpu")
    n_open = sum(r["event"] == "open" for r in _rows(work))
    assert n_open == 1  # 첫 실행(loc-s1)만 열리고 끊김
    with pytest.raises(InterruptedFinalEval, match="열지 않는다"):
        fe.final_holdout(work, fz, data=data, approval=None, device="cpu")
    assert sum(r["event"] == "open" for r in _rows(work)) == n_open  # 하나도 새로 열지 않음
    fe.reopen(work, "loc-s1", "holdout", "끊김", fz)
    outs = fe.final_holdout(work, fz, data=data, approval=None, device="cpu")
    assert [o["run_id"] for o in outs] == ["loc-s1", "pooled"] and all("sha256" in o for o in outs)
    again = fe.final_holdout(work, fz, data=data, approval=None, device="cpu")
    assert all(o["skipped"] == "done" for o in again)


# ---- 지표 출력 0(게이트 d) · 요약의 reopen 표기 ---------------------------------------------------------


def test_cli_prints_no_metrics(env, capsys, monkeypatch):
    work, data = env
    fz = work / "frozen.json"
    fe.main(
        [
            "preflight",
            "--work",
            str(work),
            "--run-id",
            "pooled",
            "--run-id",
            "loc-s1",
            "--freeze-out",
            str(fz),
            "--expect-n",
            "2",
        ]
    )
    fe.main(
        [
            "test",
            "--work",
            str(work),
            "--run-id",
            "pooled",
            "--frozen",
            str(fz),
            "--data",
            str(data),
            "--device",
            "cpu",
        ]
    )
    fe.main(["status", "--work", str(work), "--split", "test"])
    sb.main(["run", "--work", str(work), "--split", "test", "--run-id", "pooled"])
    out = capsys.readouterr()
    text = (out.out + out.err).lower()
    assert not any(w in text for w in METRIC_WORDS), text


def test_summary_carries_reopen_count_and_reason(env, monkeypatch):
    work, data = env
    _interrupt(work, data, monkeypatch, rid="pooled")
    fe.reopen(work, "pooled", "test", "런타임 끊김", _fz(work))
    _test(work, data, "pooled")
    sb.run_analysis(work, "pooled", "test")
    pub = sb.run_summary(work, "test", ["pooled"], seeds=(0,))
    s = json.loads(pub.path.read_bytes())
    assert s["n_reopen"] == 1 and s["reopens"]["pooled"][0]["reason"] == "런타임 끊김"
    assert len(s["ledger_lines_sha256"]) == 64


# ---- 노트북 2개 · Colab 진입점(smoke · stage) -----------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
NB = {s: ROOT / f"training/colab/final_{s}.ipynb" for s in ("test", "holdout")}


def _cells(split):
    nb = json.loads(NB[split].read_text(encoding="utf-8"))
    return nb, [c for c in nb["cells"] if c["cell_type"] == "code"]


def _src(c):
    return "".join(c["source"])


def _cli_flags():
    """세 CLI 의 add_argument 가 받는 플래그(colab_entry 는 for name in (...) 꼴 포함)."""
    flags = set()
    for mod in ("final_eval", "size_bins", "colab_entry"):
        text = (ROOT / f"training/{mod}.py").read_text(encoding="utf-8")
        flags |= set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', text))
        for group in re.findall(r"for name in \(([^)]*)\)", text):
            flags |= set(re.findall(r'"(--[a-z0-9-]+)"', group))
    return flags


@pytest.mark.parametrize("split", ["test", "holdout"])
def test_final_notebooks_clean_and_guarded(split):
    import ast

    nb, code = _cells(split)
    assert nb["nbformat"] == 4
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    text = "".join(_src(c) for c in nb["cells"])
    assert "/Users/" not in text and "drive.google.com" not in text
    assert not re.search(r"\b1[A-Za-z0-9_-]{32}\b", text)
    for v in ("CODE_COMMIT", "CODE_SHA256", "SUBSET_ID", "FREEZE_FILE"):
        assert re.search(rf'^{v} = ""', text, re.MULTILINE), v
    assert re.search(r"^RUN_IDS = \[\]", text, re.MULTILINE)
    assert re.search(r"^GO = False", text, re.MULTILINE)
    assert '"T4" in gpu' in text and "if not GO:" in text
    for c in code:  # 셀마다 문법 확인(! 셸 줄 제외)
        ast.parse("\n".join(x for x in _src(c).splitlines() if not x.lstrip().startswith("!")))
    used = set(re.findall(r'"(--[a-z0-9-]+)"', text))
    assert used and used <= _cli_flags(), used - _cli_flags()
    # 게이트 d: 결과 표 셀 앞의 어떤 셀도 지표 이름을 쓰지 않는다
    table = next(i for i, c in enumerate(code) if "결과 표" in _src(c))
    before = "".join(_src(c) for c in code[:table]).lower()
    assert not any(w in before for w in ("map50", "recall", "precision", "scores", 'contract"]'))
    assert "SUMMARY" in _src(code[table]) and "all(STATUS" in _src(code[table])
    # reopen 은 사람이 채울 때만
    ro = next(c for c in code if "REOPEN_RUN_ID" in _src(c))
    assert 'REOPEN_RUN_ID = ""' in _src(ro) and 'REOPEN_REASON = ""' in _src(ro)
    assert "--frozen" in _src(ro)


def test_test_notebook_never_touches_holdout_and_holdout_needs_frozen():
    _, code = _cells("test")
    assert not any("holdout" in _src(c) for c in code)
    assert any('"preflight"' in _src(c) for c in code)
    nb, hcode = _cells("holdout")
    text = "".join(_src(c) for c in hcode)
    assert re.search(r'^FROZEN_SHA256 = ""', text, re.MULTILINE)
    setup = next(c for c in hcode if "drive.mount" in _src(c))
    assert "assert FROZEN_SHA256" in _src(setup) and "fsha == FROZEN_SHA256" in _src(setup)
    intro = "".join(nb["cells"][0]["source"])
    assert "승인 기록" in intro and "사용자 승인 뒤에만" in intro
    for split in ("test", "holdout"):  # 검증 규칙: 단일 작성자 전제 · smoke 범위 표기
        first = "".join(json.loads(NB[split].read_text(encoding="utf-8"))["cells"][0]["source"])
        assert "단일 작성자" in first and "보장하는지는 확인하지 않는다" in first
        assert "작업 폴더당 하나" in first


def test_ledger_smoke_and_cli(tmp_path, capsys):
    from training import colab_entry as ce

    drive = tmp_path / "nova508_work"
    drive.mkdir()
    out = ce.ledger_smoke(drive)
    assert out["ok"] and "_smoke" in out["path"]
    assert not fe.access_log_path(drive).exists()  # 실제 원장은 건드리지 않는다
    ce.main(["smoke", "--drive-work", str(drive)])
    res = json.loads(capsys.readouterr().out)
    assert res["mount"]["ok"] and res["ledger"]["ok"]


# ---- 검증 규칙: 독립 검토 재현(M1 · M2) · 동결 1개 · 프로세스 경합(m1) ------------------------------------------


def test_d_missing_frozen_is_refused(env):
    """독립 검토 재현 1: frozen 생략 → 거부(API · CLI), 원장 open 0."""
    work, data = env
    with pytest.raises(TypeError):
        fe.final_test(work, "pooled", data=data, approval=None, device="cpu")  # 필수 인자
    with pytest.raises(fe.FreezeMismatch):
        fe.final_test(work, "pooled", data=data, approval=None, device="cpu", frozen=None)
    with pytest.raises(SystemExit) as ex:
        fe.main(["test", "--work", str(work), "--run-id", "pooled", "--data", str(data)])
    assert ex.value.code == 2
    with pytest.raises(
        fe.FreezeMismatch, match="등록된 유일한"
    ):  # 동결 파일은 있는데 원장 등록 없음
        p = work / "unregistered.json"
        p.write_text(json.dumps({"schema": fe.FROZEN_SCHEMA, "n_runs": 2, "runs": []}))
        fe.final_test(work, "pooled", data=data, approval=None, device="cpu", frozen=p)
    assert not fe.access_log_path(work).exists()


def test_d_second_freeze_is_refused(env):
    work, _ = env
    a = fe.preflight(work, ["loc-s1", "pooled"], work / "frozen.json", expect_n=2)
    assert a["ok"]
    b = fe.preflight(work, ["loc-s1", "pooled"], work / "frozen2.json", expect_n=2)
    assert not b["ok"] and any("이미 동결" in e for e in b["errors"])
    with pytest.raises(fe.FreezeMismatch, match="이미 동결"):
        fe.freeze_runs(work, ["loc-s1", "pooled"], work / "frozen3.json", expect_n=2)
    assert not (work / "frozen2.json").exists() and not (work / "frozen3.json").exists()
    assert [r["event"] for r in _rows(work)] == ["freeze"]


def test_d_reopened_run_cannot_switch_freeze(env, monkeypatch):
    """독립 검토 재현 2: F1 동결 → 중단 → reopen(F1) → F2 로 test → 거부(자동 교체 0)."""
    import time

    work, data = env
    f1 = _fz(work)
    _interrupt(work, data, monkeypatch)
    fe.reopen(work, "pooled", "test", "끊김", f1)
    time.sleep(1.1)
    assert not fe.preflight(work, ["loc-s1", "pooled"], work / "f2.json", expect_n=2)["ok"]
    f2 = work / "f2_manual.json"  # 내용이 다른 동결 파일(원장 등록 불가)
    doc = json.loads(f1.read_text())
    doc["created_utc"] = "2026-11-11T00:00:00+00:00"
    f2.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    with pytest.raises(fe.FreezeMismatch):
        _test(work, data, frozen=f2)
    assert sum(r["event"] == "open" for r in _rows(work)) == 1


@pytest.mark.parametrize("field", ["checkpoint_sha256", "model_state_sha256", "result_sha256"])
def test_d_reopened_open_must_match_first_open_and_reopen(env, monkeypatch, field):
    """독립 검토 재현 3: reopen 뒤 체크포인트 · 결과 교체 → 잠금 안 판정에서 거부(M2)."""
    from training.evaluate import ReopenMismatch

    work, data = env
    _interrupt(work, data, monkeypatch)
    fe.reopen(work, "pooled", "test", "끊김", _fz(work))
    real = fe._verify_against_frozen
    monkeypatch.setattr(
        fe,
        "_verify_against_frozen",
        lambda w, row: dataclasses.replace(real(w, row), **{field: "e" * 64}),
    )
    with pytest.raises(ReopenMismatch, match=field):
        _test(work, data)
    assert sum(r["event"] == "open" for r in _rows(work)) == 1
    monkeypatch.undo()
    monkeypatch.setattr(fe, "E01_ARMS", (("local", "s1"), ("pooled", None)))
    _test(work, data)  # 같은 식별값이면 연다
    assert fe.run_state(work, "pooled", "test")["state"] == "done"


def _append_many(path, tag, n):
    from training.evaluate import append_access_row

    for i in range(n):
        append_access_row(path, {"event": "probe", "who": tag, "i": i})


def test_d_two_processes_append_with_lock(tmp_path):
    """로컬 파일에서 별도 프로세스 2개가 동시에 append → 사슬 · 줄 수 정상(잠금 상호 배제).
    Drive FUSE 의 잠금 보장은 이 시험으로 주장하지 않는다(최종 평가는 단일 작성자 전제)."""
    import multiprocessing as mp

    from training.evaluate import read_ledger

    path = tmp_path / "ledger.jsonl"
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_append_many, args=(path, t, 150)) for t in ("a", "b")]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
        assert p.exitcode == 0
    rows = read_ledger(path)  # 사슬이 끊기면 LedgerTampered
    assert len(rows) == 300
    for t in ("a", "b"):
        assert [r["i"] for r, _ in rows if r["who"] == t] == list(range(150))


@pytest.mark.resource_heavy
def test_d_full_15_runs_test_then_holdout(tmp_path):
    """정상 15 실행(Local × 3 · Pooled · FedAvg × 시드 3, 축소 합성) → preflight 동결 → test 15 → 요약 →
    holdout 15 → 요약. 실제 E01 격자 그대로(E01_ARMS 축소 없음)."""
    from train_fixtures import DET_AIHUB, make_synthetic_subset

    from fl.simulate import simulate
    from training.config import load_config
    from training.importer import import_subset
    from training.run import run_training

    sub = make_synthetic_subset(tmp_path / "s", dets=(DET_AIHUB.index(302),))
    data = import_subset(sub["root"], tmp_path / "imp").root
    work = tmp_path / "w"
    cfg = {
        a: [str(_tfe.ROOT / f"configs/train/{n}.yaml") for n in ("base", "e01_v1", f"e01_{a}")]
        for a in ("local", "pooled", "fedavg")
    }
    ids = []
    for seed in (0, 1, 2):
        sm = [*_tfe.SMALL, f"seed={seed}"]
        for silo in ("s1", "s2", "s3"):
            rid = f"local-{silo}-{seed}"
            run_training(
                load_config(cfg["local"], [*sm, f"local_silo={silo}"]),
                data_root=data,
                work=work,
                run_id=rid,
            )
            ids.append(rid)
        run_training(
            load_config(cfg["pooled"], sm), data_root=data, work=work, run_id=f"pooled-{seed}"
        )
        simulate(cfg["fedavg"], sm, data_root=data, work=work, run_id=f"fedavg-{seed}")
        ids += [f"pooled-{seed}", f"fedavg-{seed}"]
    fz = work / "final_eval" / "frozen_E01.json"
    pf = fe.preflight(work, ids, fz, expect_n=15)
    assert pf["ok"], pf["errors"]
    for rid in ids:
        fe.final_test(work, rid, data=data, approval=None, device="cpu", frozen=fz)
        sb.run_analysis(work, rid, "test")
    st = fe.status(work, "test", ids)
    assert all(s["state"] == "done" for s in st)
    s_test = json.loads(sb.run_summary(work, "test", ids).path.read_bytes())
    assert s_test["n_reopen"] == 0 and s_test["sample_identity"]["ok"]
    outs = fe.final_holdout(work, fz, data=data, approval=None, device="cpu")
    assert len(outs) == 15 and all("sha256" in o for o in outs)
    for rid in ids:
        sb.run_analysis(work, rid, "holdout")
    s_ho = json.loads(sb.run_summary(work, "holdout", ids).path.read_bytes())
    assert s_ho["sample_identity"]["ok"]
    opens = [r for r in _rows(work) if r["event"] == "open"]
    assert len(opens) == 30 and {r["frozen_manifest_sha256"] for r in opens} == {
        pf["frozen"]["sha256"]
    }

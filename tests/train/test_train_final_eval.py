"""E01 최종 평가 경로(training/final_eval.py, 검증 규칙 · 평가 계약 v1 §4).

학습 중 차단 · 미완료 거부 · 해시 불일치 거부 · 중복 거부 · 정상 1회 · 접근 기록 · 동결 뒤 holdout.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
from train_fixtures import DET_AIHUB, make_synthetic_subset

from training import final_eval as fe
from training.config import load_config
from training.data import SplitAccessError, load_index, select
from training.evaluate import DuplicateFinalEval, EvalAssetDenied, open_eval_set
from training.importer import import_subset
from training.run import run_training

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    a: [str(ROOT / f"configs/train/{n}.yaml") for n in ("base", "e01_v1", f"e01_{a}")]
    for a in ("local", "pooled")
}
SMALL = [
    "model.imgsz=[64,64]",
    "budget.rounds=1",
    "budget.batch_size=4",
    "runtime.device=cpu",
    "runtime.num_workers=0",
    "model.init=random",
    "model.init_file_sha256=null",
]
RUNS = {"loc-s1": ("local", ["local_silo=s1"]), "pooled": ("pooled", [])}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final")
    sub = make_synthetic_subset(tmp / "s", dets=(DET_AIHUB.index(302),))
    imp = import_subset(sub["root"], tmp / "imp")
    for rid, (arm, over) in RUNS.items():
        run_training(
            load_config(CFG[arm], SMALL + over), data_root=imp.root, work=tmp / "w", run_id=rid
        )
    out = run_training(
        load_config(CFG["pooled"], [*SMALL, "budget.rounds=2"]),
        data_root=imp.root,
        work=tmp / "w",
        run_id="half",
        stop_after_round=1,
    )
    assert out.status == "stopped"
    return tmp / "w", imp.root


@pytest.fixture
def env(base, tmp_path, monkeypatch):
    """실행마다 원장이 쌓이므로 작업 폴더를 시험마다 복사. 격자는 2 비교군 × 시드 1 로 줄인다."""
    work = tmp_path / "w"
    shutil.copytree(base[0], work)
    monkeypatch.setattr(fe, "E01_ARMS", (("local", "s1"), ("pooled", None)))
    return work, base[1]


def _fz(work):
    """검증 규칙: test 는 작업 폴더의 유일한 동결 뒤에만 — 합성 격자(2 실행)를 먼저 동결한다."""
    p = work / "frozen.json"
    if not p.exists():
        fe.freeze_runs(work, ["loc-s1", "pooled"], p, expect_n=2)
    return p


def _opens(work):
    return [r for r in _log(work) if r["event"] == "open"]


def _log(work):
    p = fe.access_log_path(work)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ---- 학습 · 튜닝 경로 차단 ---------------------------------------------------------------------


def test_training_paths_cannot_open_eval_assets(env):
    _, data = env
    idx = load_index(data, "noniid", (302,))
    for split in ("test", "holdout"):
        with pytest.raises(SplitAccessError):
            select(idx, split, ("s1",))
        with pytest.raises(SplitAccessError):
            open_eval_set(
                idx,
                split,
                silos=("s1",),
                experiment="E01",
                final=False,
                access_log=env[0] / "l.jsonl",
                run_id="r",
                checkpoint_sha256="c" * 64,
            )
    assert not (env[0] / "l.jsonl").exists()


def test_training_code_does_not_reference_final_eval():
    """학습 · val 선택 코드(run · engine · checkpoint · fl)는 평가 자산 열쇠를 쓰지 않는다."""
    files = [ROOT / "training" / f for f in ("run.py", "engine.py", "checkpoint.py", "handoff.py")]
    files += sorted((ROOT / "fl").glob("*.py"))
    pat = re.compile(r"allow_eval_assets\s*=\s*True|open_eval_set|final_eval|final\s*=\s*True")
    hits = [f.name for f in files if pat.search(f.read_text(encoding="utf-8"))]
    assert hits == []


def test_holdout_needs_frozen_manifest(env):
    work, data = env
    idx = load_index(data, "noniid", (302,))
    with pytest.raises(EvalAssetDenied, match="동결"):
        open_eval_set(
            idx,
            "holdout",
            silos=(),
            experiment="E01",
            final=True,
            access_log=fe.access_log_path(work),
            run_id="pooled",
            checkpoint_sha256="c" * 64,
        )
    assert _log(work) == []


# ---- test: 미완료 · 해시 · 중복 · 정상 1회 · 기록 ----------------------------------------------------


def test_incomplete_run_is_refused(env):
    work, data = env
    fz = _fz(work)
    for rid in ("half", "no-such-run"):
        with pytest.raises(fe.RunNotReady):
            fe.verify_run(work, rid)
        with pytest.raises(fe.CheckpointMismatch, match="동결 목록에 없는"):
            fe.final_test(work, rid, data=data, approval=None, device="cpu", frozen=fz)
    assert _opens(work) == []


def test_checkpoint_hash_mismatch_is_refused(env):
    work, data = env
    fz = _fz(work)
    ck = next((work / "checkpoints" / "pooled").glob("round_0001.pt"))
    b = bytearray(ck.read_bytes())
    b[-1] ^= 1
    ck.write_bytes(bytes(b))
    with pytest.raises(fe.CheckpointMismatch, match="sha256"):
        fe.final_test(work, "pooled", data=data, approval=None, device="cpu", frozen=fz)
    assert _opens(work) == []


def test_final_test_once_then_duplicate_refused(env):
    work, data = env
    out = fe.final_test(work, "loc-s1", data=data, approval=None, device="cpu", frozen=_fz(work))
    res = json.loads(Path(out["file"]).read_text())
    assert res["split"] == "test" and set(res["scores"]) == {"s1", "s2", "s3"}  # 비교군이 같은 test
    assert all(n > 0 for n in res["n_images"].values())
    assert {"map50", "map50_95", "contract"} <= set(res["scores"]["s1"])
    v = fe.verify_run(work, "loc-s1")
    assert res["checkpoint"]["sha256"] == v.checkpoint_sha256
    with pytest.raises(DuplicateFinalEval):
        fe.final_test(work, "loc-s1", data=data, approval=None, device="cpu", frozen=_fz(work))
    fe.final_test(
        work, "pooled", data=data, approval=None, device="cpu", frozen=_fz(work)
    )  # 다른 실행은 따로 1회

    rows = _log(work)
    opens = _opens(work)
    assert [(r["run_id"], r["split"]) for r in opens] == [("loc-s1", "test"), ("pooled", "test")]
    o = opens[0]
    assert (
        o["checkpoint_sha256"] == v.checkpoint_sha256
        and o["model_state_sha256"] == v.model_state_sha256
    )
    assert o["n_images"] == sum(res["n_images"].values()) and o["silos"] == ["s1", "s2", "s3"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", o["time_utc"])
    done = [r for r in rows if r["event"] == "done"]
    assert done[0]["run_id"] == "loc-s1" and done[0]["result_sha256"] == out["sha256"]


def test_access_log_is_append_only(env):
    work, data = env
    fe.final_test(work, "loc-s1", data=data, approval=None, device="cpu", frozen=_fz(work))
    before = fe.access_log_path(work).read_bytes()
    with pytest.raises(DuplicateFinalEval):
        fe.final_test(work, "loc-s1", data=data, approval=None, device="cpu", frozen=_fz(work))
    fe.final_test(work, "pooled", data=data, approval=None, device="cpu", frozen=_fz(work))
    assert fe.access_log_path(work).read_bytes().startswith(before)


# ---- freeze · holdout ---------------------------------------------------------------------------


def test_freeze_requires_complete_grid(env, tmp_path):
    work, _ = env
    with pytest.raises(fe.RunNotReady):
        fe.freeze_runs(work, ["loc-s1", "pooled", "half"], tmp_path / "f.json", expect_n=3)
    with pytest.raises(ValueError, match="격자"):
        fe.freeze_runs(work, ["loc-s1"], tmp_path / "f.json", expect_n=1)
    with pytest.raises(ValueError, match="실행 수"):
        fe.freeze_runs(work, ["loc-s1", "pooled"], tmp_path / "f.json", expect_n=15)
    assert not (tmp_path / "f.json").exists()


def test_check_grid_full_e01(monkeypatch):
    """실제 E01 격자(Local × 3 + Pooled + FedAvg) × 시드 3 = 15."""
    monkeypatch.undo()

    class R:
        def __init__(self, arm, silo, seed):
            self.run_id = f"{arm}-{silo}-{seed}"
            self.result = {
                "experiment": "E01",
                "arm": arm,
                "local_silo": silo,
                "seed": seed,
                "inputs": {"init_state_sha256": f"i{seed}"},
            }

    runs = [R(a, s, seed) for seed in (0, 1, 2) for a, s in fe.E01_ARMS]
    fe._check_grid(runs, 15)
    with pytest.raises(ValueError):
        fe._check_grid(runs[:-1], 14)  # 시드 2 FedAvg 빠짐
    runs[0].result["inputs"]["init_state_sha256"] = "other"
    with pytest.raises(ValueError, match="초기"):
        fe._check_grid(runs, 15)


def test_freeze_then_holdout_once(env, tmp_path):
    work, data = env
    frozen = tmp_path / "frozen.json"
    info = fe.freeze_runs(work, ["pooled", "loc-s1"], frozen, expect_n=2)
    doc = json.loads(frozen.read_text())
    assert [r["run_id"] for r in doc["runs"]] == ["loc-s1", "pooled"]
    assert doc["runs"][1]["checkpoint"]["sha256"] == fe.verify_run(work, "pooled").checkpoint_sha256
    with pytest.raises(EvalAssetDenied, match="이미 동결"):  # 작업 폴더당 하나(검증 규칙)
        fe.freeze_runs(work, ["pooled", "loc-s1"], frozen, expect_n=2)

    outs = fe.final_holdout(work, frozen, data=data, approval=None, device="cpu")
    assert [o["run_id"] for o in outs] == ["loc-s1", "pooled"]
    res = json.loads(Path(outs[0]["file"]).read_text())
    assert res["frozen"]["sha256"] == info["sha256"] and set(res["scores"]) == {"holdout"}
    opens = [r for r in _log(work) if r["event"] == "open"]
    assert all(
        r["split"] == "holdout" and r["frozen_manifest_sha256"] == info["sha256"] for r in opens
    )
    # 검증 규칙: 이어 하기 — done 은 다시 열지 않고 건너뛴다(원장 open 줄 증가 0)
    again = fe.final_holdout(work, frozen, data=data, approval=None, device="cpu")
    assert all(o.get("skipped") == "done" for o in again)
    assert len([r for r in _log(work) if r["event"] == "open"]) == len(opens)


def test_holdout_refuses_unlogged_or_changed_manifest(env, tmp_path):
    work, data = env
    frozen = tmp_path / "frozen.json"
    fe.freeze_runs(work, ["pooled", "loc-s1"], frozen, expect_n=2)
    forged = tmp_path / "forged.json"
    doc = json.loads(frozen.read_text())
    doc["created_utc"] = "2000-01-01T00:00:00+00:00"
    forged.write_text(json.dumps(doc))
    with pytest.raises(EvalAssetDenied, match="원장"):
        fe.final_holdout(work, forged, data=data, approval=None, device="cpu")
    ck = work / "checkpoints" / "loc-s1" / "round_0001.pt"
    b = bytearray(ck.read_bytes())
    b[-1] ^= 1
    ck.write_bytes(bytes(b))
    with pytest.raises(fe.CheckpointMismatch):
        fe.final_holdout(work, frozen, data=data, approval=None, device="cpu")
    assert not [r for r in _log(work) if r["event"] == "open"]  # 하나라도 어긋나면 아무것도 안 연다

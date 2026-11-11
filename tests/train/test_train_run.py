import json
import math
from pathlib import Path

import pytest
import torch

from training.checkpoint import COUNTERS_SCHEMA, ResumeRefused, RunAlreadyComplete, validate_result
from training.config import LossCfg, load_config
from training.hashing import sha256_file
from training.model import build_model
from training.run import run_training
from training.store import publish_bytes

ROOT = Path(__file__).resolve().parents[2]
BASE, SMOKE = ROOT / "configs/train/base.yaml", ROOT / "configs/train/smoke_synthetic.yaml"
LOCAL = ("arm=local", "local_silo=s1")


def _cfg(*overrides):
    return load_config([BASE, SMOKE], list(overrides))


def _run(cfg, sub, work, run_id="run-x", **kw):
    return run_training(cfg, data_root=sub.root, work=work, run_id=run_id, **kw)


def _train_rows(sub):
    import csv

    with open(sub.root / "subset_images.csv", newline="") as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["scheme"] == "noniid"
            and r["split"] == "train"
            and not r["quarantine"]
            and r["task_det"] == "1"
        ]


def _scores(table):
    def evaluate_round(model, r):
        return {"score": table[r], "per_silo": {}}

    return evaluate_round


def test_local_run_completes_with_budget_counts(imported_subset, tmp_path, no_network):
    out = _run(_cfg(*LOCAL), imported_subset, tmp_path / "w")
    assert out.status == "complete" and out.rounds_done == 2
    result = json.loads(out.result_path.read_text())
    validate_result(result)
    assert (out.result_path.parent / "result.json.sha256").read_text().split()[0] == sha256_file(
        out.result_path
    )
    n = result["budget"]["n_k"]["s1"]
    assert n == 8 and result["budget"]["samples_processed"] == 2 * n
    assert result["budget"]["samples_updated"] == 2 * n
    assert result["budget"]["counter_schema"] == COUNTERS_SCHEMA
    assert result["budget"]["optimizer_steps"] == 2 * math.ceil(n / 4)
    assert len(result["evaluation"]["val_per_round"]) == 2
    assert result["selection"]["best"]["round"] in (1, 2)
    assert result["selection"]["last"]["round"] == 2
    assert result["data_source"] == "synthetic" and result["status"] == "complete"
    init_files = list((tmp_path / "w/checkpoints/init").glob("*.pt"))
    assert len(init_files) == 1 and result["inputs"]["init_state_sha256"] == sha256_file(
        init_files[0]
    )


def test_pooled_counts_and_shared_init(imported_subset, tmp_path):
    pooled = _run(_cfg(), imported_subset, tmp_path / "w", run_id="pooled")
    local = _run(_cfg(*LOCAL), imported_subset, tmp_path / "w", run_id="local")
    rp, rl = (json.loads(o.result_path.read_text()) for o in (pooled, local))
    assert rp["budget"]["samples_processed"] == 2 * sum(rp["budget"]["n_k"].values())
    assert set(rp["budget"]["n_k"]) == {"s1", "s2", "s3"}
    assert set(rp["evaluation"]["val_per_round"][0]["per_silo"]) == {"s1", "s2", "s3"}
    assert rp["inputs"]["init_state_sha256"] == rl["inputs"]["init_state_sha256"]
    assert len(list((tmp_path / "w/checkpoints/init").glob("*.pt"))) == 1
    assert rl["communication"]["model_bytes"] == 0
    raw = rp["communication"]["raw_image_bytes_reference"]
    assert raw == sum(
        (imported_subset.root / "images").joinpath(p.name).stat().st_size
        for p in (imported_subset.root / "images").iterdir()
        if p.name in {r["image_key"] for r in _train_rows(imported_subset)}
    )


def test_resume_matches_uninterrupted_locally_and_from_mirror(imported_subset, tmp_path):
    cfg = _cfg(*LOCAL)
    full = _run(cfg, imported_subset, tmp_path / "a")

    first = _run(cfg, imported_subset, tmp_path / "b", stop_after_round=1)
    assert first.status == "stopped" and first.rounds_done == 1 and first.result_path is None
    dry = first.last_metrics
    assert dry["peak_memory"]["host_rss_peak_bytes"] > 0 and dry["segment"]["end_utc"]
    second = _run(cfg, imported_subset, tmp_path / "b")
    assert second.status == "complete" and second.resumed_from_round == 1
    assert second.final_model_state_sha256 == full.final_model_state_sha256

    _run(cfg, imported_subset, tmp_path / "vm1", mirror=tmp_path / "drive", stop_after_round=1)
    resumed = _run(cfg, imported_subset, tmp_path / "vm2", mirror=tmp_path / "drive")
    assert resumed.resumed_from_round == 1
    assert resumed.final_model_state_sha256 == full.final_model_state_sha256
    drive_run = tmp_path / "drive/runs/run-x"
    assert (drive_run / "result.json").is_file()
    assert len(list((tmp_path / "drive/checkpoints/run-x").glob("round_*.pt"))) == 2

    rf, rr = (json.loads(o.result_path.read_text()) for o in (full, second))
    assert (
        rf["selection"]["best"]["model_state_sha256"]
        == rr["selection"]["best"]["model_state_sha256"]
    )
    assert rf["budget"]["samples_processed"] == rr["budget"]["samples_processed"]
    assert rf["budget"]["samples_updated"] == rr["budget"]["samples_updated"]
    assert rf["inputs"]["data_files_sha256"] == rr["inputs"]["data_files_sha256"]
    assert len(rr["segments"]) == 2


def test_completed_run_refuses_rerun(imported_subset, tmp_path):
    cfg = _cfg(*LOCAL, "budget.rounds=1")
    _run(cfg, imported_subset, tmp_path / "w")
    with pytest.raises(RunAlreadyComplete):
        _run(cfg, imported_subset, tmp_path / "w")


def test_config_change_refuses_resume(imported_subset, tmp_path):
    _run(_cfg(*LOCAL), imported_subset, tmp_path / "w", stop_after_round=1)
    with pytest.raises(ResumeRefused):
        _run(_cfg(*LOCAL, "optim.lr0=0.02"), imported_subset, tmp_path / "w")


def test_best_with_injected_scores_survives_resume(imported_subset, tmp_path):
    cfg = _cfg(*LOCAL, "budget.rounds=4")
    ev = _scores({1: 0.3, 2: 0.5, 3: 0.5, 4: 0.4})  # 2 · 3 동률 → 이른 라운드 2
    full = _run(cfg, imported_subset, tmp_path / "full", evaluate_round=ev)
    best_full = json.loads(full.result_path.read_text())["selection"]["best"]
    assert best_full["round"] == 2 and best_full["score"] == 0.5
    for stop in (2, 3):
        work = tmp_path / f"stop{stop}"
        _run(cfg, imported_subset, work, evaluate_round=ev, stop_after_round=stop)
        out = _run(cfg, imported_subset, work, evaluate_round=ev)
        best = json.loads(out.result_path.read_text())["selection"]["best"]
        assert {k: best[k] for k in ("round", "score", "model_state_sha256")} == {
            k: best_full[k] for k in ("round", "score", "model_state_sha256")
        }
        assert out.final_model_state_sha256 == full.final_model_state_sha256


def test_best_mismatch_between_metrics_and_checkpoint_refuses_resume(imported_subset, tmp_path):
    cfg = _cfg(*LOCAL, "budget.rounds=4")
    ev = _scores({1: 0.3, 2: 0.5, 3: 0.1, 4: 0.1})
    work = tmp_path / "w"
    _run(cfg, imported_subset, work, evaluate_round=ev, stop_after_round=2)
    runs = work / "runs/run-x"
    forged = json.loads((runs / "metrics_round_0002.json").read_text())
    forged["score"] = 0.99
    publish_bytes(json.dumps(forged).encode(), runs, "metrics_round_0002.json")  # attempt2 로 완료
    with pytest.raises(ResumeRefused, match="best"):
        _run(cfg, imported_subset, work, evaluate_round=ev)


def test_partial_checkpoint_is_preserved_and_round_reruns(imported_subset, tmp_path):
    cfg = _cfg(*LOCAL)
    work = tmp_path / "w"
    _run(cfg, imported_subset, work, stop_after_round=1)
    ckpts = work / "checkpoints/run-x"
    (ckpts / "round_0002.pt").write_bytes(b"partial copy from a crashed session")
    out = _run(cfg, imported_subset, work)
    assert out.status == "complete" and out.resumed_from_round == 1
    assert (ckpts / "round_0002.pt").read_bytes() == b"partial copy from a crashed session"
    last = json.loads(out.result_path.read_text())["selection"]["last"]
    assert last["checkpoint"]["name"] == "round_0002.attempt2.pt"


def test_init_file_transfers_backbone(imported_subset, tmp_path):
    torch.manual_seed(5)
    src = build_model("yolo11n", 80, LossCfg(), total_epochs=1)
    path = tmp_path / "fake_pretrained.pt"
    torch.save(src.state_dict(), path)
    sha = sha256_file(path)
    cfg = _cfg(*LOCAL, "budget.rounds=1", "model.init=file", f"model.init_file_sha256={sha}")
    with pytest.raises(ValueError):
        _run(cfg, imported_subset, tmp_path / "w0")
    out = _run(cfg, imported_subset, tmp_path / "w", init_file=path)
    init = json.loads(out.result_path.read_text())["inputs"]["init"]
    assert init["mode"] == "file" and init["file_sha256"] == sha
    assert init["transferred"] > 0 and init["head_reinitialized"] > 0


def test_fedavg_arm_is_not_run_here(imported_subset, tmp_path):
    with pytest.raises(ValueError):
        _run(_cfg("arm=fedavg"), imported_subset, tmp_path / "w")

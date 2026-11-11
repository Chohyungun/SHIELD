"""실행 계약(실행 조건): RNG 저장 · 복원, last 보고, batch · 갱신 수 · 라운드 벽시계, RSS 증가분."""

import json
from pathlib import Path

import numpy as np
import torch

from training.checkpoint import read_checkpoint
from training.config import load_config
from training.run import run_training
from training.seed import capture_rng, restore_rng, seed_everything

ROOT = Path(__file__).resolve().parents[2]
CFGS = [ROOT / "configs/train/base.yaml", ROOT / "configs/train/smoke_synthetic.yaml"]
LOCAL = ["arm=local", "local_silo=s1"]


def _run(sub, work, over=(), **kw):
    cfg = load_config(CFGS, [*LOCAL, *over])
    return run_training(cfg, data_root=sub.root, work=work, run_id="rc", **kw)


def _rng_equal(a, b):
    return (
        torch.equal(a["torch"], b["torch"])
        and torch.equal(a["numpy"]["keys"], b["numpy"]["keys"])
        and a["numpy"]["pos"] == b["numpy"]["pos"]
        and a["python"] == b["python"]
    )


def test_capture_restore_roundtrip():
    seed_everything(3)
    st = capture_rng()
    x = (torch.rand(3), np.random.rand(3), __import__("random").random())
    restore_rng(st)
    y = (torch.rand(3), np.random.rand(3), __import__("random").random())
    assert torch.equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]


def test_rng_state_saved_each_round_and_restored_on_resume(imported_subset, tmp_path):
    seed_everything(7)
    _run(imported_subset, tmp_path / "full")
    seed_everything(7)
    _run(imported_subset, tmp_path / "part", stop_after_round=1)
    seed_everything(999)  # 끊긴 뒤 다른 세션 — 전역 RNG 가 달라도 재개가 되돌린다
    out = _run(imported_subset, tmp_path / "part")
    assert out.resumed_from_round == 1
    ck = [
        read_checkpoint(w / "checkpoints/rc/round_0002.pt")
        for w in (tmp_path / "full", tmp_path / "part")
    ]
    assert _rng_equal(ck[0]["rng_state"], ck[1]["rng_state"])
    assert ck[0]["model_state_sha256"] == ck[1]["model_state_sha256"]


def test_resume_with_fewer_workers_matches_uninterrupted(imported_subset, tmp_path):
    """--num-workers 는 설정 해시 밖 운영 값 — 재개 때 worker 수를 바꿔도 재개되고 결과가 같다(이전 검토 복구)."""
    over = ["runtime.num_workers=1"]
    full = _run(imported_subset, tmp_path / "full", over)
    _run(imported_subset, tmp_path / "part", over, stop_after_round=1)
    out = _run(imported_subset, tmp_path / "part", over, num_workers=0)
    assert out.resumed_from_round == 1
    assert out.final_model_state_sha256 == full.final_model_state_sha256
    m = json.loads((tmp_path / "part/runs/rc/metrics_round_0002.json").read_text())
    assert m["extra"]["num_workers"] == 0


def test_report_last_and_throughput_records(imported_subset, tmp_path):
    out = _run(imported_subset, tmp_path / "w", ["eval.report_checkpoint=last", "budget.rounds=3"])
    res = json.loads(out.result_path.read_text())
    sel, b = res["selection"], res["budget"]
    assert sel["report"] == "last" and sel["reported"]["round"] == 3
    assert sel["reported"]["model_state_sha256"] == sel["last"]["model_state_sha256"]
    assert b["batch"] == {
        "configured": b["batch_size"],
        "effective": b["batch_size"],
        "grad_accumulation": 1,
        "drop_last": False,
        "note": b["batch"]["note"],
    }
    assert len(b["round_wall_seconds"]) == 3 and all(w > 0 for w in b["round_wall_seconds"])
    assert sum(b["round_optimizer_steps"]) == b["optimizer_steps"]
    for pm in b["peak_memory_by_round"]:
        assert pm["host_rss_start_bytes"] > 0
        assert pm["host_rss_increase_bytes"] == max(
            pm["host_rss_peak_bytes"] - pm["host_rss_start_bytes"], 0
        )
    assert res["eval_contract"]["sha256"].startswith("31f2cadf")
    assert res["scorer"]["contract"]["source_sha256"]


# ---- 실행 조건: 체크포인트 보존 · Colab 가중치 내려받기 ---------------------------------------


def _ckpt_rounds(d):
    return sorted(int(p.name[6:10]) for p in Path(d).glob("round_*.pt"))


def test_checkpoint_retention_every_k_plus_last_and_resume(imported_subset, tmp_path):
    keep = ["budget.rounds=7", "io.checkpoint_keep_every=3", "io.checkpoint_keep_last=2"]
    seed_everything(7)
    full = _run(imported_subset, tmp_path / "full", keep)
    seed_everything(7)
    _run(imported_subset, tmp_path / "vm1", keep, mirror=tmp_path / "drive", stop_after_round=5)
    for d in (tmp_path / "vm1/checkpoints/rc", tmp_path / "drive/checkpoints/rc"):
        assert _ckpt_rounds(d) == [3, 4, 5]
        assert not [p for p in d.iterdir() if p.name.startswith(("round_0001", "round_0002"))]
    assert len(list((tmp_path / "drive/runs/rc").glob("metrics_round_????.json"))) == 5
    seed_everything(999)
    out = _run(imported_subset, tmp_path / "vm2", keep, mirror=tmp_path / "drive")
    assert (
        out.resumed_from_round == 5
        and out.final_model_state_sha256 == full.final_model_state_sha256
    )
    assert _ckpt_rounds(tmp_path / "drive/checkpoints/rc") == [3, 6, 7]
    assert _ckpt_rounds(tmp_path / "full/checkpoints/rc") == [3, 6, 7]
    res = json.loads(out.result_path.read_text())
    assert [m["round"] for m in res["evaluation"]["val_per_round"]] == list(range(1, 8))


def test_default_keeps_all_checkpoints(imported_subset, tmp_path):
    _run(imported_subset, tmp_path / "w", ["budget.rounds=3"])
    assert _ckpt_rounds(tmp_path / "w/checkpoints/rc") == [1, 2, 3]


class _Resp:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        return self.data[:n]


def test_fetch_weights_verifies_and_downloads_once(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from training import colab_entry, pretrained
    from training.colab_entry import CodeIntegrityError, fetch_weights

    good = b"weights" * 10
    spec = {
        "url": "https://example.invalid/w.pt",
        "sha256": hashlib.sha256(good).hexdigest(),
        "bytes": len(good),
    }
    monkeypatch.setitem(pretrained.PRETRAINED, "yolo11n", spec)
    monkeypatch.setattr(colab_entry, "PRETRAINED", pretrained.PRETRAINED)
    calls = []

    def opener(url, timeout):
        calls.append(url)
        return _Resp(good)

    dst = fetch_weights("yolo11n", tmp_path / "vm", opener=opener)
    assert dst.read_bytes() == good and calls == [spec["url"]]
    assert (
        fetch_weights("yolo11n", tmp_path / "vm", opener=opener) == dst and len(calls) == 1
    )  # 1회
    bad_dir = tmp_path / "bad"
    with pytest.raises(CodeIntegrityError):
        fetch_weights("yolo11n", bad_dir, opener=lambda url, timeout: _Resp(good[:-1] + b"X"))
    assert not (bad_dir / "yolo11n.pt").exists() and list(bad_dir.glob("*.part"))
    with pytest.raises(ValueError, match="Drive"):
        fetch_weights("yolo11n", Path("/content/drive/MyDrive/w"), opener=opener)

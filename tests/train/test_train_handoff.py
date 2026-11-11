"""학습 → 변환 인계(training/handoff.py) — 보고 체크포인트 대조 · ultralytics 꼴 · 링크 폴더(test 0)."""

import json
from pathlib import Path

import pytest
import torch
from train_fixtures import DET_AIHUB, make_synthetic_subset

from training.checkpoint import model_state_sha256
from training.config import load_config
from training.handoff import convert_reported, link_image_dirs
from training.importer import import_subset
from training.run import run_training

ROOT = Path(__file__).resolve().parents[2]
CFGS = [str(ROOT / f"configs/train/{n}.yaml") for n in ("base", "e01_v1", "e01_pooled")]
SMALL = [
    "model.imgsz=[64,64]",
    "budget.rounds=1",
    "budget.batch_size=4",
    "runtime.device=cpu",
    "runtime.num_workers=0",
    "model.init=random",
    "model.init_file_sha256=null",
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("handoff")
    sub = make_synthetic_subset(tmp / "s", dets=(DET_AIHUB.index(302),))
    imp = import_subset(sub["root"], tmp / "imp")
    out = run_training(load_config(CFGS, SMALL), data_root=imp.root, work=tmp / "w", run_id="h")
    return tmp, imp, Path(out.result_path)


def test_reported_checkpoint_becomes_ultralytics_form(trained):
    tmp, _, result = trained
    info = convert_reported(result, tmp / "w", tmp / "o" / "h_last_ul.pt")
    res = json.loads(result.read_text())
    assert info["model_state_sha256"] == res["selection"]["reported"]["model_state_sha256"]
    ck = torch.load(tmp / "o" / "h_last_ul.pt", weights_only=False)
    assert ck["ema"] is None and ck["model"].model[-1].nc == 1
    assert model_state_sha256(ck["model"].state_dict()) == info["model_state_sha256"]
    assert json.loads((tmp / "o" / "h_last_ul.json").read_text())["sha256"] == info["sha256"]
    with pytest.raises(FileExistsError):  # 새 파일만
        convert_reported(result, tmp / "w", tmp / "o" / "h_last_ul.pt")


def test_tampered_checkpoint_is_refused(trained, tmp_path):
    tmp, _, result = trained
    res = json.loads(result.read_text())
    res["selection"]["reported"]["checkpoint"]["sha256"] = "0" * 64
    bad = tmp_path / "result.json"
    bad.write_text(json.dumps(res))
    with pytest.raises(ValueError, match="sha256"):
        convert_reported(bad, tmp / "w", tmp_path / "x.pt")
    assert not (tmp_path / "x.pt").exists()


def test_image_dirs_link_train_and_val_only(trained, tmp_path):
    _, imp, _ = trained
    counts = link_image_dirs(CFGS, SMALL, imp.root, None, tmp_path / "d")
    assert sorted(p.name for p in (tmp_path / "d").iterdir()) == ["train", "val"]
    assert counts["train"] == len(list((tmp_path / "d/train/images").iterdir())) > 0
    assert all(p.is_symlink() for p in (tmp_path / "d/val/images").iterdir())

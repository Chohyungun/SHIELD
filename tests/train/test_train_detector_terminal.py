import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.e02_augment import local_cache_dir
from training.field_detector import NAMES, resume_epoch, train_data
from training.field_detector_inference import _items


def test_cache_local_filesystem_not_colab_specific(tmp_path):
    local = tmp_path / "terminal-scratch"
    assert local_cache_dir(local, False) is None
    assert local_cache_dir(local, True) == local / "image_cache"
    synced = tmp_path / "Library/CloudStorage/device"
    synced.mkdir(parents=True)
    local.symlink_to(synced, target_is_directory=True)
    with pytest.raises(ValueError, match="local scratch"):
        local_cache_dir(local, True)


def test_field_local_yaml_validates_names_and_excludes_network_and_test(tmp_path):
    for name in ("train-images", "val-images"):
        (tmp_path / name).mkdir()
    path = tmp_path / "dataset.yaml"
    local_yaml = "train: train-images\nval: val-images\nnames: [scratch_302, flaking_303]\n"
    path.write_text(local_yaml)
    assert train_data(path) == {
        "path": str(tmp_path),
        "train": "train-images",
        "val": "val-images",
        "names": NAMES,
    }
    path.write_text(local_yaml + "test: sealed\n")
    with pytest.raises(ValueError, match="no test or download"):
        train_data(path)


def test_field_resume_requires_native_checkpoint_and_optimizer():
    model = SimpleNamespace(
        task="detect",
        names=NAMES,
        ckpt={
            "epoch": 14,
            "version": "8.4.184",
            "optimizer": {"state": {}},
            "ema": True,
            "train_args": {
                "imgsz": 1280,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "epochs": 30,
                "seed": 0,
                "amp": True,
                "cos_lr": True,
                "close_mosaic": 15,
                "deterministic": True,
            },
        },
    )
    assert resume_epoch(model) == 15
    model.ckpt["optimizer"] = None
    with pytest.raises(ValueError, match="unstripped"):
        resume_epoch(model)


def test_field_validation_rejects_paths_outside_val_root(tmp_path):
    root = tmp_path / "validation"
    root.mkdir()
    row = {"key": "one", "rel": "../outside.jpg", "width": 96, "height": 64, "boxes": []}
    (root / "validation.json").write_text(json.dumps({"aihub": [row], "field": [row]}))
    with pytest.raises(ValueError, match="inside"):
        _items(Path(root))

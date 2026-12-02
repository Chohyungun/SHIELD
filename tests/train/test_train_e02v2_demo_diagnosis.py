from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import e02v2_demo as demo
from training import e02v2_demo_diagnosis as diagnosis
from training import e02v2_demo_sweep as sweep
from training.data import Item
from training.evaluate import Detections
from training.hashing import pretty_json_bytes, sha256_bytes
from training.model import state_bytes
from training.store import publish_bytes


def _item(key, boxes):
    return Item(key, f"images/{key}.jpg", 640, 640, "s1", "val", key, not boxes, tuple(boxes))


def _det(*rows):
    if not rows:
        return Detections.empty()
    boxes, scores, classes = zip(*rows, strict=True)
    return Detections(np.array(boxes, float), np.array(scores, float), np.array(classes))


SCRATCH = (0, 10.0, 10.0, 100.0, 20.0)
FLAKING = (1, 300.0, 300.0, 80.0, 80.0)
ITEMS = [
    _item("both", [SCRATCH, FLAKING]),
    _item("scratch", [SCRATCH]),
    _item("flaking", [FLAKING]),
    _item("normal", []),
    _item("seam", []),
]
PREDICTIONS = {
    "both": _det(([10, 10, 110, 30], 0.9, 0), ([300, 300, 380, 380], 0.6, 1)),
    "scratch": _det(([10, 10, 110, 30], 0.4, 0), ([400, 400, 450, 450], 0.8, 1)),
    "flaking": _det(([0, 0, 5, 5], 0.3, 1)),
    "normal": _det(),
    "seam": _det(([50, 50, 90, 60], 0.55, 0), ([60, 60, 99, 70], 0.3, 0)),
}


def test_photo_level_compares_detected_and_labelled_category_sets():
    low = diagnosis.photo_level(ITEMS, PREDICTIONS, 0.25, (0, 1))
    assert low["counts"] == {
        "photos": 5,
        "match": 3,
        "defect_photos": 3,
        "defect_match": 2,
        "defect_missed": 0,
        "defect_extra": 1,
        "defect_nothing_detected": 0,
        "normal_photos": 2,
        "normal_alarm": 1,
        "normal_detections": 2,
    }
    assert low["action_match_rate"] == pytest.approx(3 / 5)
    assert low["normal_photo_alarm_rate"] == 0.5 and low["detections_per_normal_photo"] == 1.0
    assert low["per_category"]["scratch"]["photo_recall"] == 1.0
    assert low["per_category"]["scratch"]["photo_precision"] == pytest.approx(2 / 3)
    assert low["per_category"]["flaking"]["photo_precision"] == pytest.approx(2 / 3)

    high = diagnosis.photo_level(ITEMS, PREDICTIONS, 0.7, (0, 1))
    assert high["counts"]["match"] == 2  # only the two normal photos
    assert high["defect_photo_missed_rate"] == 1.0
    assert high["counts"]["defect_nothing_detected"] == 1
    assert high["per_category"]["flaking"]["photo_recall"] == 0.0
    with pytest.raises(ValueError, match="outside the compared categories"):
        diagnosis.photo_level(ITEMS, PREDICTIONS, 0.25, (0,))


def test_one_category_view_gives_box_precision_and_recall():
    items, predictions = diagnosis._one_class(ITEMS, PREDICTIONS, 1)
    assert [len(it.boxes) for it in items] == [1, 0, 1, 0, 0]
    assert all(box[0] == 0 for it in items for box in it.boxes)
    assert set(predictions["scratch"].det_index.tolist()) == {0}
    flaking = diagnosis.box_level(items, predictions, 0.25, 0.5)
    assert (flaking["tp"], flaking["fp"], flaking["fn"]) == (1, 2, 1)
    assert flaking["precision"] == pytest.approx(1 / 3) and flaking["recall"] == 0.5
    scratch = diagnosis.box_level(*diagnosis._one_class(ITEMS, PREDICTIONS, 0), 0.5, 0.5)
    assert (scratch["tp"], scratch["fp"], scratch["fn"]) == (1, 1, 1)
    one = diagnosis.photo_level(diagnosis._one_class(ITEMS, {}, 0)[0], PREDICTIONS, 0.9, (0, 1))
    assert one["counts"]["defect_photos"] == 2


@pytest.mark.parametrize("family", diagnosis.FAMILIES)
def test_run_scores_both_weights_and_the_phone_model_on_val_only(tmp_path, monkeypatch, family):
    work, vm = tmp_path / "work", tmp_path / "vm"
    output = work / "e02v2" / family / "b"
    states = {"raw": {"weight": torch.tensor([1.0])}, "ema": {"weight": torch.tensor([2.0])}}
    files = {
        kind: publish_bytes(state_bytes(state), output, f"demo_last_{kind}.pt", exclusive=True)
        for kind, state in states.items()
    }
    score = {"map50": 0.5, "selected_conf": 0.5}
    report = {
        "code_commit": "c" * 40,
        "pretrained_sha256": "a" * 64,
        "num_workers": 0,
        "val_images": len(ITEMS),
        "selected_checkpoint": "demo_last_raw.pt",
        "checkpoints": {k: {"path": f.path.name, "sha256": f.sha256} for k, f in files.items()},
        "by_checkpoint": {
            k: {"val": score, "scratch": score | {"selected_conf": 0.25}} for k in files
        },
        "scratch_same_val": {"e01_fedavg_seed0": {"selected_conf": 0.7}},
    }
    (output / "val_report.json").write_bytes(pretty_json_bytes(report))
    monkeypatch.setattr(demo, "require_demo_approval", lambda work: work / "approval.json")
    monkeypatch.setattr(diagnosis, "_require_gpu", lambda: (torch.device("cpu"), "synthetic", None))
    staged = []

    def stage(work, vm, subset, approval, complete, splits, *, reuse):
        staged.append((splits, reuse))
        return vm

    monkeypatch.setattr(diagnosis, "stage_splits", stage)
    monkeypatch.setattr(diagnosis, "load_index", lambda *a: SimpleNamespace(items=tuple(ITEMS)))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    monkeypatch.setattr(diagnosis, "build_model", lambda *a, **k: Model())
    seen = []

    def predict(model, items, root, cfg, device):
        assert all(it.split == "val" for it in items)
        seen.append(model.weight.item())
        return PREDICTIONS

    monkeypatch.setattr(demo, "_predictions", predict)
    monkeypatch.setattr(diagnosis, "_baseline_predictions", lambda *a: PREDICTIONS)
    monkeypatch.setattr(
        diagnosis,
        "coco_map",
        lambda items, preds, nc, max_det: {
            "map50": 0.5,
            "map50_95": 0.2,
            "map50_per_class": [0.6, 0.4][:nc],
        },
    )
    code = Path.cwd()
    pub = diagnosis.run(work, vm, code, family, "b")
    out = json.loads(pub.path.read_bytes())
    assert pub.path.name == "diagnosis_val.json" and staged == [(demo.SPLITS, True)]
    assert sorted(seen) == [1.0, 2.0] and out["split"] == "val" and out["val_images"] == 5
    assert set(out["models"]) == {"raw", "ema", "e01_fedavg_seed0"}
    raw = out["models"]["raw"]
    assert raw["photo"]["0.5"]["counts"]["photos"] == 5
    assert set(raw["photo"]) == {"0.25", "0.5", "0.7"}
    assert raw["by_category"]["flaking"]["boxes"]["0.25"]["recall"] == 0.5
    assert raw["scratch_only_labels"]["photo"]["0.25"]["counts"]["defect_photos"] == 2
    assert out["models"]["e01_fedavg_seed0"]["scratch_only_labels"]["selected_conf"] == 0.7
    assert out["val_report_sha256"] == sha256_bytes((output / "val_report.json").read_bytes())
    prior = {path.name: path.read_bytes() for path in output.iterdir()}
    sweep_sha = sweep.run(work, vm, code, family, "b")
    new_file = output / sweep.REPORT
    assert {p.name for p in output.iterdir()} - prior.keys() == {sweep.REPORT}
    assert all((output / name).read_bytes() == content for name, content in prior.items())
    assert sweep_sha == sha256_bytes(new_file.read_bytes())
    swept = json.loads(new_file.read_bytes())
    assert swept["split"] == "val" and swept["val_images"] == len(ITEMS)
    assert swept["val_report_sha256"] == out["val_report_sha256"]
    assert set(swept["weights"]) == {"raw", "ema"}
    assert swept["weights"]["ema"]["checkpoint_sha256"] == files["ema"].sha256
    assert seen == [1.0, 2.0, 1.0, 2.0]
    assert staged == [(demo.SPLITS, True), (("val",), True)]
    with pytest.raises(FileExistsError, match="already has an output"):
        sweep.run(work, vm, code, family, "b")
    assert seen == [1.0, 2.0, 1.0, 2.0]
    tampered = report | {
        "checkpoints": report["checkpoints"]
        | {"raw": {"path": "demo_last_raw.pt", "sha256": "0" * 64}}
    }
    other = work / "e02v2" / family / "c"
    other.mkdir()
    (other / "val_report.json").write_bytes(pretty_json_bytes(tampered))
    (other / "demo_last_raw.pt").write_bytes(b"x")
    with pytest.raises(PermissionError, match="weights differ"):
        diagnosis.run(work, vm, code, family, "c")
    with pytest.raises(PermissionError, match="weights differ"):
        sweep.run(work, vm, code, family, "c")
    assert not (other / sweep.REPORT).exists()


def test_sweep_separates_photo_detection_from_iou_match_and_uses_primary_for_target():
    items = [_item("scratch", [SCRATCH]), _item("flake", [FLAKING]), _item("normal", [])]
    predictions = {
        "scratch": _det(([10, 10, 110, 30], 0.20, 0)),
        # The shifted flaking box has IoU 0.36. It only passes the diagnostic matching.
        "flake": _det(([337, 300, 417, 380], 0.50, 1)),
        "normal": _det(([0, 0, 20, 20], 0.10, 0)),
    }
    result = sweep.sweep(items, predictions, (0, 1), 0.5)
    assert [row["confidence"] for row in result["rows"]] == [
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
    ]
    assert result["highest_confidence_at_target"] is None
    row = result["rows"][1]
    assert row["primary"]["boxes"] == {"tp": 1, "fp": 2, "fn": 1, "precision": 1 / 3, "recall": 0.5}
    assert row["primary"]["by_category"]["flaking"]["recall"] == 0.0
    assert row["primary"]["size_640"]["medium"]["recall"] == 0.5
    assert row["diagnostic_iou_0_30"]["boxes"]["recall"] == 1.0
    assert row["photo"]["normal_photo_alarm_rate"] == 1.0
    assert row["photo"]["action_match_rate"] == 2 / 3
    assert row["photo"]["defect_photo_any_detection_rate"] == 1.0
    assert row["primary"]["defect_photo_any_match_rate"] == 0.5
    assert row["diagnostic_iou_0_30"]["defect_photo_any_match_rate"] == 1.0
    localized = {**predictions, "flake": _det(([300, 300, 380, 380], 0.50, 1))}
    assert sweep.sweep(items, localized, (0, 1), 0.5)["highest_confidence_at_target"] == 0.20


@pytest.mark.parametrize("tag", ["", "../b", "/tmp/b", "B", "b-1"])
def test_diagnosis_rejects_invalid_run_tags(tmp_path, tag):
    with pytest.raises(ValueError, match="lowercase ASCII"):
        diagnosis.run(tmp_path, tmp_path, tmp_path, "demo_interim", tag)


@pytest.mark.parametrize(
    "name", ["../demo_last_raw.pt", "/tmp/demo_last_raw.pt", "demo_last_ema.pt"]
)
def test_diagnosis_rejects_checkpoint_paths_outside_the_expected_names(tmp_path, name):
    output = tmp_path / "e02v2/demo_interim/b"
    output.mkdir(parents=True)
    report = {"checkpoints": {"raw": {"path": name}, "ema": {"path": "demo_last_ema.pt"}}}
    (output / "val_report.json").write_bytes(pretty_json_bytes(report))
    with pytest.raises(PermissionError, match="checkpoint names"):
        diagnosis.run(tmp_path, tmp_path, tmp_path, "demo_interim", "b")


def test_diagnosis_rejects_linked_run_folder_and_report(tmp_path):
    family = tmp_path / "e02v2/demo_interim"
    family.mkdir(parents=True)
    (family / "b").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(PermissionError, match="run directory.*symbolic link"):
        diagnosis.run(tmp_path, tmp_path, tmp_path, "demo_interim", "b")

    output = family / "c"
    output.mkdir()
    report = tmp_path / "external.json"
    report.write_text("{}")
    (output / "val_report.json").symlink_to(report)
    with pytest.raises(PermissionError, match="artifact.*symbolic link"):
        diagnosis.run(tmp_path, tmp_path, tmp_path, "demo_interim", "c")


def test_diagnosis_rejects_a_symbolic_checkpoint_link(tmp_path):
    source = tmp_path / "elsewhere.pt"
    source.write_bytes(b"synthetic")
    checkpoint = tmp_path / "demo_last_raw.pt"
    checkpoint.symlink_to(source)
    with pytest.raises(PermissionError, match="symbolic link"):
        diagnosis._read_local_artifact(checkpoint)


def test_diagnosis_accepts_regular_files_independent_of_link_count(tmp_path):
    source = tmp_path / "elsewhere.pt"
    source.write_bytes(b"synthetic")
    checkpoint = tmp_path / "demo_last_raw.pt"
    checkpoint.hardlink_to(source)
    assert diagnosis._read_local_artifact(checkpoint) == b"synthetic"
    with pytest.raises(PermissionError, match="regular file"):
        diagnosis._read_local_artifact(tmp_path)

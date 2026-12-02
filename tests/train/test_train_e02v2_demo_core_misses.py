from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from training import e02v2_demo_core_misses as core
from training import evaluate
from training.config import load_config
from training.data import Item
from training.e02v2_demo_misses import decompose
from training.evaluate import Detections
from training.hashing import sha256_bytes
from training.preprocess import letterbox_params


def _item(key, *boxes, width=640):
    return Item(key, "unused.jpg", width, 640, "s1", "val", key, not boxes, boxes)


def _detections(*rows):
    if not rows:
        return Detections.empty()
    box, score, kind = zip(*rows, strict=True)
    return Detections(np.asarray(box, dtype=float), np.asarray(score), np.asarray(kind))


def _config():
    return load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])


def test_relations_keep_n11_cause_and_separate_coverage_from_iou():
    contained = _item(
        "contained", (0, 0, 0, 100, 100), (0, 10, 10, 20, 20), (1, 10, 10, 20, 20), width=1280
    )
    isolated = _item("isolated", (0, 120, 50, 70, 12))
    items = [contained, isolated]
    preds = {
        "contained": _detections(
            ([0, 0, 100, 100], 0.95, 0),
            ([10, 10, 30, 30], 0.12, 0),
            ([10, 10, 30, 30], 0.001, 1),
        ),
        "isolated": _detections(([120, 50, 190, 62], 0.0009, 0)),
    }
    result = core.miss_relations(items, preds)
    for cut, block in result.items():
        case = decompose(items, preds, float(cut))
        assert {k: block[k] for k in ("tp", "fn", "fp", "causes")} == {
            k: case[k] for k in ("tp", "fn", "fp", "causes")
        }
        assert [
            {k: row[k] for k in expected}
            for row, expected in zip(block["missed_gt"], case["missed_gt"], strict=True)
        ] == case["missed_gt"]

    scratch, flake, no_candidate = result["0.25"]["missed_gt"]
    assert (scratch["gt_index"], scratch["cause"]) == (1, "low_score")
    assert scratch["max_other_same_class_gt_iou"] == pytest.approx(0.04)
    assert scratch["max_other_gt_iou"] == 1.0
    assert scratch["max_other_gt_coverage"] == scratch["max_assigned_detection_coverage"] == 1.0
    assert scratch["short_side_640_px"] == 10.0
    assert scratch["nearest_detection"] == {"iou": 1.0, "score": 0.12, "category": "scratch"}
    assert flake["nearest_detection"]["category"] == "scratch"
    assert no_candidate["nearest_detection"] is None and no_candidate["max_other_gt_iou"] == 0
    totals = result["0.25"]["coverage_ge_0_80_by_cause"]
    assert totals["low_score"] == {"fn": 2, "other_gt": 2, "assigned_detection": 2, "either": 2}
    assert totals["no_detection"] == {"fn": 1, "other_gt": 0, "assigned_detection": 0, "either": 0}


def test_grid_uses_single_raw_forward_and_recovers_a_suppressed_ground_truth(monkeypatch):
    overlap = _item("overlap", (0, 0, 0, 100, 100), (0, 12, 0, 100, 100))
    normal = _item("normal")
    items = [overlap, normal]
    sample = {
        "img": torch.zeros((2, 3, 640, 640), dtype=torch.uint8),
        "image_keys": [item.image_key for item in items],
        "letterboxes": [letterbox_params(item.width, item.height, 640, 640) for item in items],
    }
    monkeypatch.setattr(evaluate, "DetectionDataset", lambda *a, **kw: None)
    monkeypatch.setattr(evaluate, "make_loader", lambda *a, **kw: [sample])

    class Detector(torch.nn.Module):
        calls = 0

        def forward(self, images):
            self.calls += 1
            return torch.tensor(
                [
                    [
                        [50, 62, 50],
                        [50, 50, 50],
                        [100, 100, 100],
                        [100, 100, 100],
                        [0.9, 0.8, 0],
                        [0, 0, 0.6],
                    ],
                    [
                        [90, 220, 400],
                        [45, 45, 45],
                        [30, 30, 30],
                        [20, 20, 20],
                        [0.7, 0.65, 0.11],
                        [0, 0, 0],
                    ],
                ],
                dtype=torch.float32,
            )

    model = Detector()
    predictions = core.nms_predictions(model, items, Path.cwd(), _config(), torch.device("cpu"))
    assert model.calls == 1 and model.training
    result = core.nms_grid(items, predictions)
    assert result["same_class_overlapping_gt_count"] == 2
    assert len(result["rows"]) == 30
    grid = {(row["nms_iou"], row["confidence"]): row for row in result["rows"]}
    ref, revised = grid[0.70, 0.25], grid[0.80, 0.25]
    assert (ref["tp"], ref["fp"], ref["fn"]) == (1, 3, 1)
    assert (revised["tp"], revised["fp"], revised["fn"]) == (2, 3, 0)
    assert (ref["duplicate_gt_misses"], ref["same_class_overlapping_gt_misses"]) == (1, 1)
    assert revised["recovered_baseline_duplicate_gt"] == 1
    assert revised["new_misses_vs_nms_070"] == 0
    assert ref["assigned_gt_overlap_fp"] == revised["assigned_gt_overlap_fp"] == 1
    assert ref["photo"]["action_match_rate"] == 0.0
    assert revised["photo"]["counts"]["normal_detections"] == 2
    assert revised["photo"]["detections_per_normal_photo"] == 2.0
    assert grid[0.90, 0.05]["photo"]["counts"]["normal_detections"] == 3


def test_low_grid_reduces_duplicates_but_agnostic_nms_can_lose_a_real_class(monkeypatch):
    overlap = _item("overlap", (0, 0, 0, 100, 100), (1, 0, 0, 100, 100))
    normal = _item("normal")
    items = [overlap, normal]
    sample = {
        "img": torch.zeros((2, 3, 640, 640), dtype=torch.uint8),
        "image_keys": [item.image_key for item in items],
        "letterboxes": [letterbox_params(640, 640, 640, 640)] * 2,
    }
    monkeypatch.setattr(evaluate, "DetectionDataset", lambda *a, **kw: None)
    monkeypatch.setattr(evaluate, "make_loader", lambda *a, **kw: [sample])

    class Detector(torch.nn.Module):
        calls = 0

        def forward(self, images):
            self.calls += 1
            return torch.tensor(
                [
                    [
                        [50, 70, 50],
                        [50, 50, 50],
                        [100, 100, 100],
                        [100, 100, 100],
                        [0.95, 0.8, 0.01],
                        [0, 0, 0.75],
                    ],
                    [
                        [50, 100, 150],
                        [50, 50, 50],
                        [25, 25, 25],
                        [25, 25, 25],
                        [0.4, 0.11, 0],
                        [0, 0, 0],
                    ],
                ],
                dtype=torch.float32,
            )

    model = Detector()
    predictions = core.nms_low_predictions(model, items, Path.cwd(), _config(), torch.device("cpu"))
    assert model.calls == 1 and model.training
    result = core.nms_low_grid(items, predictions)
    assert len(result["rows"]) == 70
    grid = {(row["nms_mode"], row["nms_iou"], row["confidence"]): row for row in result["rows"]}
    baseline = grid["class_aware", 0.70, 0.25]
    lower = grid["class_aware", 0.60, 0.25]
    agnostic = grid["class_agnostic", 0.60, 0.25]
    assert (baseline["tp"], baseline["fp"], baseline["fn"], baseline["assigned_gt_overlap_fp"]) == (
        2,
        2,
        0,
        1,
    )
    assert (lower["tp"], lower["fp"], lower["fn"], lower["assigned_gt_overlap_fp"]) == (2, 1, 0, 0)
    assert lower["f1"] == 0.8 and lower["new_misses_vs_nms_070"] == 0
    assert (agnostic["tp"], agnostic["fp"], agnostic["fn"], agnostic["new_misses_vs_nms_070"]) == (
        1,
        1,
        1,
        1,
    )
    assert agnostic["f1"] == 0.5
    assert baseline["photo"]["defect_photo_match_rate"] == 1.0
    assert agnostic["photo"]["defect_photo_match_rate"] == 0.0
    assert agnostic["photo"]["counts"]["normal_detections"] == 1
    assert result["reference_025"] == {"tp": 2, "fp": 2, "fn": 0, "f1": 2 / 3}
    frontier = result["noninferior_to_reference_025"]
    assert any(
        row["nms_mode"] == "class_aware"
        and row["nms_iou"] == 0.6
        and row["confidence"] == 0.25
        and row["strict_improvement"]
        for row in frontier
    )
    assert all(row["nms_mode"] != "class_agnostic" for row in frontier)
    assert len(result["class_thresholds_at_nms_070"]["rows"]) == 25
    at_reference = next(
        row
        for row in result["class_thresholds_at_nms_070"]["rows"]
        if row["scratch"] == row["flaking"] == 0.25
    )
    assert {k: at_reference[k] for k in ("tp", "fp", "fn", "f1")} == result["reference_025"]


def test_input_960_reuses_the_model_and_keeps_the_canonical_nms(monkeypatch):
    model = object()
    item = _item("val", (0, 0, 0, 10, 10))
    cfg = _config()
    predictions = [{"val": Detections.empty()}]

    def predict(actual, items, *, root, imgsz, device, batch_size, posts):
        assert actual is model and items == [item] and imgsz == (960, 960)
        assert posts == [core.PostCfg.eval_mode(cfg.eval)]
        assert batch_size == cfg.budget.batch_size
        return predictions

    monkeypatch.setattr(core, "predict", predict)
    assert core.input_960_predictions(model, [item], None, cfg, None) is predictions


@pytest.mark.parametrize("action", core.OUTPUTS)
def test_new_val_artifacts_use_raw_and_leave_original_miss_report_untouched(
    tmp_path, monkeypatch, capsys, action
):
    original = tmp_path / "miss_decomposition_val.json"
    original.write_bytes(b"original report")
    earlier_grid = tmp_path / "nms_iou_grid_val.json"
    if action != "nms-grid":
        earlier_grid.write_bytes(b"original N22 grid")
    cfg = _config()
    item = _item("key", (0, 1, 1, 4, 4))
    report = {
        "code_commit": "b" * 40,
        "checkpoints": {"raw": {"sha256": "a" * 64}},
        "selected_checkpoint": "demo_last_ema.pt",
    }
    monkeypatch.setattr(core, "read_run_report", lambda *args: (tmp_path, b"val report", report))

    def prepare(*args, splits):
        assert splits == ("val",)
        return tmp_path, [item], cfg, None, "synthetic"

    empty = {item.image_key: Detections.empty()}

    def predict(*args, kinds, predictor):
        assert kinds == ("raw",)
        if action == "nms-grid":
            assert predictor is core.nms_predictions
            yield "raw", [empty] * 3
        elif action == "nms-low-grid":
            assert predictor is core.nms_low_predictions
            yield "raw", [empty] * 7
        elif action == "input-960":
            assert predictor is core.input_960_predictions
            yield "raw", [empty]
        else:
            assert predictor is None
            yield "raw", empty

    monkeypatch.setattr(core, "prepare_validation", prepare)
    monkeypatch.setattr(core, "validation_runtime", lambda *a: nullcontext())
    monkeypatch.setattr(core, "validation_predictions", predict)
    name, marker = core.OUTPUTS[action]
    digest, result = core.run(tmp_path, tmp_path, tmp_path, "demo_interim_fedavg", "g", action)
    assert result["split"] == "val" and result["weights"] == "raw"
    if action == "input-960":
        assert result["input_wh"] == [960, 960] and result["trained_input_wh"] == [640, 640]
    assert result["val_report_sha256"] == sha256_bytes(b"val report")
    assert digest == sha256_bytes((tmp_path / name).read_bytes())
    assert original.read_bytes() == b"original report"
    if action != "nms-grid":
        assert earlier_grid.read_bytes() == b"original N22 grid"
    monkeypatch.setattr(core, "prepare_validation", pytest.fail)
    with pytest.raises(FileExistsError):
        core.run(tmp_path, tmp_path, tmp_path, "demo_interim_fedavg", "g", action)

    monkeypatch.setattr(core, "run", lambda *a: (digest, result))
    core.main(
        [
            action,
            "--work",
            str(tmp_path),
            "--vm",
            str(tmp_path),
            "--code",
            str(tmp_path),
            "--family",
            "demo_interim_fedavg",
            "--run-tag",
            "g",
        ]
    )
    assert capsys.readouterr().out.splitlines()[-1] == f"{marker}_DONE demo_interim_fedavg g"


@pytest.mark.parametrize("split", ["train", "test", "r0", "final_holdout", "holdout_v2"])
def test_new_diagnostic_paths_reject_non_validation_items(split):
    item = replace(_item("not-val"), split=split)
    with pytest.raises(PermissionError, match="only approved validation"):
        core.miss_relations([item], {})
    with pytest.raises(PermissionError, match="only approved validation"):
        core.nms_grid([item], [])
    with pytest.raises(PermissionError, match="only approved validation"):
        core.nms_predictions(None, [item], None, None, None)
    with pytest.raises(PermissionError, match="only approved validation"):
        core.nms_low_predictions(None, [item], None, None, None)

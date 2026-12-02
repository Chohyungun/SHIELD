import json
from types import SimpleNamespace

import numpy as np
import pytest

from training import e02v2_demo_misses as misses
from training.data import Item
from training.e02v2_demo_sweep import sweep
from training.evaluate import Detections


def _det(*rows):
    if not rows:
        return Detections.empty()
    boxes, scores, classes = zip(*rows, strict=True)
    return Detections(np.array(boxes, float), np.array(scores), np.array(classes))


def _item(key, rows):
    return Item(key, "unused.jpg", 640, 640, "s1", "val", key, not rows, rows)


def _fixtures():
    box = (0, 0, 0, 100, 20)
    tally = {
        "duplicates": (
            (box, (0, 0, 0, 90, 20), (1, 200, 200, 10, 150)),
            _det(([0, 0, 100, 20], 0.9, 0), ([200, 200, 210, 350], 0.7, 1)),
        ),
        "wrong": ((box,), _det(([0, 0, 100, 20], 0.7, 1), ([0, 0, 100, 20], 0.05, 0))),
        "near": ((box,), _det(([0, 9, 100, 29], 0.25, 0), ([0, 0, 100, 20], 0.06, 0))),
        "low": ((box,), _det(([0, 0, 100, 20], 0.10, 0))),
        "below_floor": ((box,), _det(([0, 0, 100, 20], 0.0005, 0))),
        "fp": (
            (box,),
            _det(
                ([0, 0, 100, 20], 0.80, 0),
                ([0, 0, 100, 20], 0.40, 1),
                ([300, 300, 350, 350], 0.50, 0),
            ),
        ),
    }
    return [_item(key, boxes) for key, (boxes, _) in tally.items()], {
        key: det for key, (_, det) in tally.items()
    }


def test_priority_axes_and_fp_partition_agree_with_n6_matching():
    items, preds = _fixtures()
    n6 = sweep(items, preds, (0, 1), 0.5)
    cases = misses.decompose(items, preds, 0.25)
    assert cases["causes"] == {cause: 1 for cause in misses.CAUSES}
    assert cases["fp_causes"] == {cause: 1 for cause in misses.FP_CAUSES}
    assert cases["by_photo_gt_count"]["ge_3"]["duplicate_gt"] == 1
    assert cases["by_photo_has_other_match"]["yes"]["duplicate_gt"] == 1
    assert cases["by_aspect_ratio"]["5_to_lt_10"]["wrong_class"] == 1
    assert cases["by_size_640"]["medium"]["localization"] == 1
    assert cases["by_category"]["scratch"]["low_score"] == 1
    assert len({(m["image_key"], m["gt_index"]) for m in cases["missed_gt"]}) == 5
    for conf in misses.CONFIDENCES:
        counts = misses.decompose(items, preds, conf)
        expected = next(row for row in n6["rows"] if row["confidence"] == conf)["primary"]["boxes"]
        assert all(counts[k] == expected[k] for k in ("tp", "fp", "fn"))
    assert misses.decompose(items, preds, 0.10)["causes"]["low_score"] == 0


def test_cli_uses_selected_weights_and_val_stage_and_writes_one_file(tmp_path, monkeypatch, capsys):
    items, preds = _fixtures()
    report = {
        "selected_checkpoint": "demo_last_ema.pt",
        "code_commit": "f" * 40,
        "checkpoints": {"ema": {"sha256": "a" * 64}},
    }
    monkeypatch.setattr(misses, "read_run_report", lambda *a: (tmp_path, b"val report", report))
    seen = []

    def prepare(*args, splits):
        assert splits == ("val",)
        cfg = SimpleNamespace(
            runtime=SimpleNamespace(deterministic=False),
            eval=SimpleNamespace(match_iou=0.5, conf_eval=0.001),
        )
        return tmp_path, items, cfg, None, "synthetic"

    def infer(*args, kinds):
        seen.append(kinds)
        yield kinds[0], preds

    monkeypatch.setattr(misses, "prepare_validation", prepare)
    monkeypatch.setattr(misses, "validation_predictions", infer)
    args = [
        "--work",
        str(tmp_path),
        "--vm",
        str(tmp_path),
        "--code",
        str(tmp_path),
        "--family",
        "demo_interim",
        "--run-tag",
        "g",
    ]
    misses.main(args)
    assert seen == [("ema",)]
    path = tmp_path / misses.REPORT
    assert list(tmp_path.iterdir()) == [path]
    result = json.loads(path.read_bytes())
    assert result["selected_weights"] == "ema" and result["split"] == "val"
    assert result["checkpoint_sha256"] == "a" * 64
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 10 and lines[-1] == "MISS_DONE demo_interim g"
    with pytest.raises(FileExistsError):
        misses.run(tmp_path, tmp_path, tmp_path, "demo_interim", "g")
    assert seen == [("ema",)]

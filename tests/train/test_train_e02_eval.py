import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import e02_eval
from training.config import load_config
from training.data import Item
from training.e02_subset import SCHEMA as SUBSET_SCHEMA
from training.evaluate import Detections, DuplicateFinalEval
from training.hashing import sha256_file
from training.scoring import scorer_sha256

MATCH = (2, 2, 8, 8)
MISS = (14, 14, 5, 5)


def item(key, classes, split="r0", bucket="s1"):
    boxes = tuple((cls, *(MATCH if i == 0 else MISS)) for i, cls in enumerate(classes))
    return Item(key, key, 32, 32, bucket, split, f"g_{key}", not boxes, boxes)


def dets(*classes):
    coordinates = np.repeat([[2, 2, 10, 10]], len(classes), axis=0)
    return Detections(coordinates, np.full(len(classes), 0.9), np.array(classes, dtype=int))


def test_r0_metrics_aggregate_per_class_and_per_image():
    items = [item("scratch", [0, 0]), item("flaking", [1]), item("mixed", [0, 1])]
    pred = {"scratch": dets(0), "flaking": dets(1), "mixed": dets(1)}
    scores = e02_eval.r0_metrics(items, pred, pred, (302, 303), 300)
    assert scores["n_images"] == 3
    a, b = (scores["by_class"][str(k)] for k in (302, 303))
    assert a["operating_box_recall"] == pytest.approx(1 / 3)
    assert a["operating_image_detection_rate"] == 0.5
    assert b["operating_box_recall"] == b["operating_image_detection_rate"] == 0.5
    assert 0 < a["ap50"] < b["ap50"] < 1
    assert "precision" not in scores and "fp_per_normal_image" not in scores


def test_e01_r0_filters_images_and_boxes_by_gated_policy():
    items = [item("scratch", [0]), item("flaking", [1]), item("mixed", [0, 1])]
    present = e02_eval._review_items(items, "E01", "scratch_present")
    assert [it.image_key for it in present] == ["scratch", "mixed"]
    assert all(box[0] == 0 for it in present for box in it.boxes)
    pure = e02_eval._review_items(items, "E01", "scratch_only")
    assert [it.image_key for it in pure] == ["scratch"]
    assert e02_eval._review_items(items, "E02", None) == items
    with pytest.raises(ValueError, match="G4"):
        e02_eval._review_items(items, "E01", None)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    (data / ".nova508_synthetic").write_text('{"synthetic":true}')
    (data / "COMPLETE").write_text("a" * 64)
    (data / "meta.json").write_text(json.dumps({"schema": SUBSET_SCHEMA, "purpose": "r0"}))
    gate = tmp_path / "gate.json"
    exclusion = tmp_path / "test_exclude.json"
    exclusion.write_text(json.dumps({"image_keys": ["x", "y"]}))
    hashes = {
        "schema": e02_eval.GATE_SCHEMA,
        "suite": "r0",
        "eval_code_sha256": sha256_file(Path(e02_eval.__file__)),
        "shared_scorer_sha256": scorer_sha256(),
        "data_complete_sha256": "a" * 64,
        "checkpoint_sha256s": {"e02-pool-0": "b" * 64},
        "test_reviewed_x_sha256": sha256_file(exclusion),
    }
    gate.write_text(json.dumps(hashes))
    cfg = load_config(["configs/train/base.yaml", "configs/train/e02_v1.yaml"])
    calls = []

    def verify(_work, run_id, expected_checkpoint_sha256):
        assert run_id == "e02-pool-0" and expected_checkpoint_sha256 == "b" * 64
        return SimpleNamespace(cfg=cfg, model_state_sha256="c" * 64, result_sha256="d" * 64)

    def predict(_model, items, **_kwargs):
        calls.append([it.image_key for it in items])
        preds = {it.image_key: dets(0, 1) for it in items}
        return preds, preds

    def index(items):
        return SimpleNamespace(
            items=tuple(items),
            class_map=SimpleNamespace(det_aihub_ids=(302, 303)),
        )

    monkeypatch.setattr(e02_eval, "verify_run", verify)
    monkeypatch.setattr(e02_eval, "_model", lambda *_: None)
    monkeypatch.setattr(e02_eval, "predict", predict)
    monkeypatch.setattr(e02_eval, "load_index", lambda *_: index([item("r0", [0])]))
    monkeypatch.setattr(
        e02_eval,
        "_index",
        lambda *_: (
            "synthetic",
            index(
                [
                    item("x", [0], "test"),
                    item("y", [0], "test", "s2"),
                    item("z", [0], "test"),
                    item("h", [0], "holdout", "holdout"),
                ]
            ),
        ),
    )
    return (
        {
            "work": work,
            "run_id": "e02-pool-0",
            "data": data,
            "approval": None,
            "gate_path": gate,
            "suite": "r0",
            "device": torch.device("cpu"),
        },
        hashes,
        exclusion,
        calls,
    )


def test_r0_denies_changed_gate_and_rejects_second_score(environment):
    args, gate, _, calls = environment
    args["gate_path"].write_text(json.dumps({**gate, "data_complete_sha256": "e" * 64}))
    with pytest.raises(ValueError, match="G4 identity"):
        e02_eval.score(**args)
    assert not args["work"].exists()
    args["gate_path"].write_text(json.dumps(gate))
    published = e02_eval.score(**args)
    result = args["work"] / "e02_eval/r0/e02-pool-0/result.json"
    assert published["result_sha256"] == sha256_file(result)
    with pytest.raises(DuplicateFinalEval):
        e02_eval.score(**args)
    assert calls == [["r0"]]


def test_legacy_infers_once_and_leaves_e01_records_intact(environment):
    args, gate, exclusion, calls = environment
    args["gate_path"].write_text(json.dumps({**gate, "suite": "legacy"}))
    old = args["work"] / "final_eval" / "e01" / "final_test.json"
    old.parent.mkdir(parents=True)
    old.write_text("existing E01 record")
    args.update(suite="legacy", test_reviewed_x=exclusion)
    published = e02_eval.score(**args)
    result = args["work"] / "e02_eval/legacy/e02-pool-0/result.json"
    assert published["result_sha256"] == sha256_file(result)
    out = json.loads(result.read_text())
    assert out["interpretation"] == "redesigned_evaluation"
    assert out["scores"]["test"]["scratch_ap50"] == pytest.approx(1)
    assert out["scores"]["test"]["n_flaking_detections"] == 3
    assert out["scores"]["test"]["flaking_detections_per_image"] == 1.0
    assert out["scores"]["holdout"]["n_images"] == 1
    assert out["scores"]["test_without_reviewed_x"]["n_images"] == 1
    assert out["scores"]["test_by_silo"]["s2"]["n_images"] == 1
    assert old.read_text() == "existing E01 record"
    assert calls == [["x", "y", "z", "h"]]


def test_interrupted_score_does_not_reopen_automatically(environment, monkeypatch):
    args, _, _, calls = environment

    def interrupted(*_args, **_kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(e02_eval, "predict", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        e02_eval.score(**args)
    output = args["work"] / "e02_eval/r0/e02-pool-0"
    assert (output / "opened.json").is_file() and not (output / "result.json").exists()
    with pytest.raises(DuplicateFinalEval):
        e02_eval.score(**args)
    assert not calls

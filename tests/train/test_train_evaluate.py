import json

import numpy as np
import pytest
import torch

from training.config import EvalCfg, LossCfg
from training.data import Item, SplitAccessError, load_index
from training.evaluate import (
    Detections,
    DuplicateFinalEval,
    EvalAssetDenied,
    append_access_row,
    evaluate_items,
    open_eval_set,
    score_detection_set,
    write_result,
)
from training.hashing import sha256_file
from training.model import build_model

NC = 8


def _item(key, boxes, w=200, h=100, normal=False):
    return Item(key, f"images/{key}", w, h, "s1", "val", "g", normal, tuple(boxes))


def _dets(rows):
    """rows: [(x, y, w, h, score, det)] 원본 픽셀 xywh."""
    if not rows:
        return Detections.empty()
    a = np.array(rows, dtype=np.float64)
    xyxy = np.stack([a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]], 1)
    return Detections(xyxy, a[:, 4], a[:, 5].astype(int))


ITEMS = [
    _item("a", [(0, 10.0, 10.0, 40.0, 30.0), (2, 100.0, 50.0, 30.0, 20.0)]),
    _item("b", [(0, 50.0, 20.0, 40.0, 40.0)]),
    _item("n1", [], normal=True),
    _item("n2", [], normal=True),
]


def _perfect():
    return {
        it.image_key: _dets([(x, y, w, h, 0.9, d) for d, x, y, w, h in it.boxes]) for it in ITEMS
    }


def test_perfect_predictions():
    p = _perfect()
    m = score_detection_set(ITEMS, p, p, NC)
    assert m["map50_95"] == pytest.approx(1.0) and m["map50"] == pytest.approx(1.0)
    assert m["gt_per_class"] == [2, 0, 1, 0, 0, 0, 0, 0]
    assert m["map50_95_per_class"][1] is None and m["map50_95_per_class"][0] == pytest.approx(1.0)
    assert m["recall_macro"] == 1.0 and m["recall_micro"] == 1.0
    assert m["recall_per_class"] == [1.0, None, 1.0, None, None, None, None, None]
    assert m["fp_per_normal_image"] == 0.0 and m["normal_images_with_fp_fraction"] == 0.0
    assert m["n_images"] == 4 and m["n_normal"] == 2


def test_empty_predictions_score_zero_without_crash():
    empty = {it.image_key: Detections.empty() for it in ITEMS}
    m = score_detection_set(ITEMS, empty, empty, NC)
    assert m["map50_95"] == 0.0 and m["map50"] == 0.0
    assert m["recall_macro"] == 0.0 and m["recall_micro"] == 0.0


def test_half_width_shift_misses_and_small_shift_hits():
    shifted = dict(_perfect())
    shifted["b"] = _dets([(70.0, 20.0, 40.0, 40.0, 0.9, 0)])  # 폭의 절반 이동 → IoU 1/3
    m = score_detection_set(ITEMS, shifted, shifted, NC)
    assert m["recall_per_class"][0] == 0.5
    near = dict(_perfect())
    near["b"] = _dets([(52.0, 20.0, 40.0, 40.0, 0.9, 0)])  # IoU 0.905
    assert score_detection_set(ITEMS, near, near, NC)["recall_per_class"][0] == 1.0


def test_matching_is_one_to_one_and_class_aware():
    p = dict(_perfect())
    p["b"] = _dets([(50.0, 20.0, 40.0, 40.0, 0.9, 0), (50.0, 20.0, 40.0, 40.0, 0.8, 0)])
    m = score_detection_set(ITEMS, p, p, NC)
    assert m["recall_per_class"][0] == 1.0
    wrong_cls = dict(_perfect())
    wrong_cls["b"] = _dets([(50.0, 20.0, 40.0, 40.0, 0.9, 5)])
    assert score_detection_set(ITEMS, wrong_cls, wrong_cls, NC)["recall_per_class"][0] == 0.5


def test_false_positives_on_normal_images():
    p = dict(_perfect())
    p["n1"] = _dets(
        [
            (5.0, 5.0, 10.0, 10.0, 0.5, 1),
            (50.0, 5.0, 10.0, 10.0, 0.4, 2),
            (90.0, 5.0, 9.0, 9.0, 0.3, 2),
        ]
    )
    m = score_detection_set(ITEMS, p, p, NC)
    assert m["fp_per_normal_image"] == 1.5
    assert m["normal_images_with_fp_fraction"] == 0.5
    assert m["map50_95"] < 1.0  # 정상 이미지 오탐은 mAP 에도 들어간다


def test_eval_assets_need_final_flag_once_and_are_logged(imported_subset, tmp_path):
    """E01 도 최종 평가로는 연다(평가 계약 v1 §4) — final 필수 · 실행 · split 당 1회 · holdout 은 동결 sha 필수."""
    idx = load_index(imported_subset.root, "noniid")
    log = tmp_path / "eval_access_log.jsonl"
    kw = {
        "silos": ("s1", "s2", "s3"),
        "access_log": log,
        "run_id": "r1",
        "checkpoint_sha256": "c" * 64,
    }
    assert open_eval_set(idx, "val", experiment="E01", final=False, **kw)
    with pytest.raises(SplitAccessError):
        open_eval_set(idx, "test", experiment="E01", final=False, **kw)
    with pytest.raises(EvalAssetDenied):
        open_eval_set(idx, "holdout", experiment="E01", final=True, **kw)  # 동결 목록 없음
    with pytest.raises(EvalAssetDenied):
        open_eval_set(idx, "test", experiment="E01", final=True, **kw)  # 검증 규칙: test 도 동결 필수
    assert not log.exists()
    with pytest.raises(EvalAssetDenied, match="등록된 유일한 동결"):  # 원장에 freeze 없음
        open_eval_set(
            idx, "holdout", experiment="E01", final=True, frozen_manifest_sha256="f" * 64, **kw
        )
    append_access_row(log, {"event": "freeze", "frozen_sha256": "f" * 64})
    items = open_eval_set(
        idx, "holdout", experiment="E01", final=True, frozen_manifest_sha256="f" * 64, **kw
    )
    with pytest.raises(DuplicateFinalEval):
        open_eval_set(
            idx, "holdout", experiment="E01", final=True, frozen_manifest_sha256="f" * 64, **kw
        )
    assert open_eval_set(
        idx, "test", experiment="E01", final=True, frozen_manifest_sha256="f" * 64, **kw
    )  # split 이 다르면 따로 1회
    rows = [json.loads(x) for x in log.read_text().splitlines()][1:]
    assert [r["split"] for r in rows] == ["holdout", "test"]
    assert rows[0]["n_images"] == len(items) and rows[0]["frozen_manifest_sha256"] == "f" * 64
    assert {"time_utc", "run_id", "checkpoint_sha256", "experiment", "silos"} <= set(rows[0])


def test_evaluate_items_smoke_and_determinism(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    items = [it for it in idx.items if it.split == "val"]
    torch.manual_seed(0)
    model = build_model("yolo11n", NC, LossCfg(), total_epochs=1)
    kw = {
        "root": imported_subset.root,
        "imgsz": (64, 64),
        "eval_cfg": EvalCfg(),
        "device": torch.device("cpu"),
        "batch_size": 4,
        "nc": NC,
    }
    m1, preds1 = evaluate_items(model, items, **kw)
    m2, _ = evaluate_items(model, items, **kw)
    assert m1 == m2
    assert 0.0 <= m1["map50_95"] <= 1.0 and m1["n_images"] == len(items)
    assert set(preds1) == {it.image_key for it in items}
    for det in preds1.values():
        assert det.boxes_xyxy.shape[1] == 4 and (det.scores >= EvalCfg().conf_eval).all()


def test_write_result_hashes_raw_bytes(tmp_path):
    pub = write_result({"b": 1, "a": [1.5, None]}, tmp_path, "result.json")
    assert pub.sha256 == sha256_file(tmp_path / "result.json")
    assert (tmp_path / "result.json.sha256").read_text() == f"{pub.sha256}  result.json\n"
    assert json.loads((tmp_path / "result.json").read_text()) == {"a": [1.5, None], "b": 1}

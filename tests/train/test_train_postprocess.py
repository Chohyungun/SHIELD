import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from training.config import EvalCfg
from training.golden import GOLDEN_PATH, build_golden_v0, golden_bytes, record_from_case
from training.postprocess import (
    ModelIdent,
    PostCfg,
    detection_record,
    postprocess_raw,
)
from training.preprocess import PAD_VALUE, letterbox_params

ROOT = Path(__file__).resolve().parents[2]
NC = 8


def _raw(anchors):
    """anchors: [(cx, cy, w, h, {cls: score})] → [1, 4+NC, A]."""
    out = torch.zeros(1, 4 + NC, len(anchors))
    for a, (cx, cy, w, h, scores) in enumerate(anchors):
        out[0, :4, a] = torch.tensor([cx, cy, w, h])
        for c, s in scores.items():
            out[0, 4 + c, a] = s
    return out


EVAL = PostCfg.eval_mode(EvalCfg())
DEPLOY = PostCfg.deploy_mode(EvalCfg())


def test_modes_follow_eval_config():
    assert (EVAL.conf, EVAL.iou, EVAL.max_det) == (0.001, 0.7, 300)
    assert (DEPLOY.conf, DEPLOY.iou, DEPLOY.max_det) == (0.25, 0.7, 100)


def test_argmax_single_label_and_conf_filter():
    raw = _raw([(50, 50, 20, 20, {2: 0.9, 5: 0.6}), (200, 200, 10, 10, {1: 0.1})])
    ((boxes, scores, cls),) = postprocess_raw(raw, DEPLOY)
    assert cls.tolist() == [2] and scores.tolist() == pytest.approx([0.9])
    assert np.allclose(boxes, [[40, 40, 60, 60]])
    ((_, _scores_e, cls_e),) = postprocess_raw(raw, EVAL)
    assert sorted(cls_e.tolist()) == [1, 2]  # 단일 라벨: 5 번 점수는 후보가 되지 않는다


def test_nms_is_per_class():
    same = _raw([(50, 50, 20, 20, {3: 0.9}), (51, 50, 20, 20, {3: 0.8})])
    diff = _raw([(50, 50, 20, 20, {3: 0.9}), (51, 50, 20, 20, {4: 0.8})])
    assert len(postprocess_raw(same, DEPLOY)[0][1]) == 1
    assert len(postprocess_raw(diff, DEPLOY)[0][1]) == 2


def test_max_det_keeps_highest_scores():
    anchors = [(10 + 30 * i, 10, 8, 8, {0: 0.3 + 0.001 * i}) for i in range(150)]
    ((_, scores, _),) = postprocess_raw(_raw(anchors), DEPLOY)
    assert len(scores) == 100
    assert scores.min() == pytest.approx(0.3 + 0.001 * 50, abs=1e-6)


def test_deploy_equals_filtered_eval():
    g = torch.Generator().manual_seed(0)
    raw = torch.rand(1, 4 + NC, 500, generator=g)
    raw[0, :2] *= 640
    raw[0, 2:4] = raw[0, 2:4] * 60 + 2
    ((_be, se, _ce),) = postprocess_raw(raw, EVAL)
    ((_bd, sd, _cd),) = postprocess_raw(raw, DEPLOY)
    keep = se >= DEPLOY.conf
    order = np.argsort(-se[keep], kind="stable")[: DEPLOY.max_det]
    assert np.allclose(np.sort(sd), np.sort(se[keep][order]))
    assert len(sd) == min(DEPLOY.max_det, int(keep.sum()))


def test_record_fields_rounding_and_order():
    lb = letterbox_params(4032, 1816, 640, 640)
    ident = ModelIdent("yolo11n", "run:ckpt", "a" * 64)
    boxes = np.array(
        [[10.0, 300.0, 30.0, 320.0], [5.0, 400.0, 25.0, 420.0], [100.0, 200.0, 160.0, 240.0]]
    )
    rec = detection_record(
        boxes,
        np.array([0.6, 0.6, 0.9]),
        np.array([2, 1, 3]),
        lb,
        ident=ident,
        det_aihub_ids=(202, 203, 204, 205, 206, 301, 302, 303),
        class_map_version="cmap-x",
        post=DEPLOY,
    )
    assert [d["det_index"] for d in rec["detections"]] == [3, 1, 2]
    assert rec["detections"][0]["aihub_id"] == 205
    x, y, w, _h = rec["detections"][0]["bbox_xywh"]
    assert x == pytest.approx(100.0 * 4032 / 640, abs=5e-4)
    assert y == pytest.approx((200.0 - 176) * 1816 / 288, abs=5e-4)
    assert w == pytest.approx(60.0 * 4032 / 640, abs=1e-3)
    assert all(
        len(f"{v:.10f}".rstrip("0").split(".")[1]) <= 3 for v in rec["detections"][0]["bbox_xywh"]
    )
    assert rec["letterbox"] == {
        "r": round(640 / 4032, 8),
        "new_w": 640,
        "new_h": 288,
        "pad_x": 0,
        "pad_y": 176,
    }
    assert "area" not in json.dumps(rec)


def test_model_ident_validates_sha():
    with pytest.raises(ValueError):
        ModelIdent("yolo11n", "v", "xyz")


def test_golden_file_is_reproducible():
    assert (ROOT / GOLDEN_PATH).read_bytes() == golden_bytes(build_golden_v0())


def test_golden_cases_round_trip_through_adapter():
    golden = json.loads((ROOT / GOLDEN_PATH).read_text())
    assert golden["model_io_version"] == "nova508.model_io/v0"
    assert len(golden["cases"]) >= 4
    for case in golden["cases"]:
        assert record_from_case(case) == case["expected_record"], case["name"]


def test_golden_wide_case_by_hand():
    golden = json.loads((ROOT / GOLDEN_PATH).read_text())
    case = next(c for c in golden["cases"] if c["name"] == "wide_4032x1816_square640")
    rec = case["expected_record"]
    # 손 계산: r = 640/4032, new = 640×288, pad = (0, 176); 입력 (100,200)-(160,240), score 0.9, det 3
    first = rec["detections"][0]
    assert first["det_index"] == 3 and first["score"] == 0.9
    assert first["bbox_xywh"] == [630.0, 151.333, 378.0, 252.222]
    names = [(d["score"], d["det_index"]) for d in rec["detections"]]
    assert names == sorted(names, key=lambda t: (-t[0], t[1]))
    assert (
        len(rec["detections"]) == len(case["model_output_input_xyxy"]) - 1
    )  # 패딩 안 상자 1개 버림


def test_model_io_yaml_is_consistent():
    spec = yaml.safe_load((ROOT / "configs/train/model_io_v0.yaml").read_text())
    assert spec["name"] == "nova508.model_io" and spec["version"] == "v0"
    assert spec["input"]["letterbox"]["pad_value"] == PAD_VALUE
    ev = EvalCfg()
    assert spec["postprocess"]["modes"]["eval"] == {
        "conf": ev.conf_eval,
        "max_det": ev.max_det_eval,
    }
    assert spec["postprocess"]["modes"]["deploy"] == {
        "conf": ev.conf_deploy,
        "max_det": ev.max_det_deploy,
    }
    assert spec["postprocess"]["nms"]["iou"] == ev.nms_iou
    golden = json.loads((ROOT / GOLDEN_PATH).read_text())
    rec = golden["cases"][0]["expected_record"]
    assert list(rec) == spec["record"]["fields"]
    assert list(rec["letterbox"]) == spec["record"]["letterbox_fields"]
    assert list(rec["detections"][0]) == spec["record"]["detection_fields"]
    assert spec["golden"] == GOLDEN_PATH

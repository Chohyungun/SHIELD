"""E01 평가 계약 v1 채점기(training/scoring.py) — 오류 분해 합계 · 경계값 · pycocotools 대조 · 부트스트랩."""

import numpy as np
import pytest

from training.data import Item
from training.evaluate import Detections, coco_map, contract_records
from training.scoring import (
    FN_KINDS,
    FP_KINDS,
    ScoreConsistencyError,
    bootstrap,
    bundle_resamples,
    iou_matrix,
    score_image,
    summarize,
)

GT = np.array([[0.0, 0.0, 10.0, 10.0]])
NONE = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64))


def _dets(boxes, scores, cls=None):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    cls = np.zeros(len(boxes), np.int64) if cls is None else np.asarray(cls, np.int64)
    return boxes, np.asarray(scores, float), cls


def _one(boxes, scores, gt=GT, normal=False, key="i", bundle="g"):
    d = _dets(boxes, scores)
    gt_cls = np.zeros(len(gt), np.int64)
    return score_image(key, bundle, normal, gt, gt_cls, d, d)


@pytest.mark.parametrize(
    ("box", "kind"),
    [
        ([0, 0, 10, 5], "tp"),  # IoU 정확히 0.5 → 매칭(≥)
        ([0, 0, 10, 4.99], "localization"),  # 0.499
        ([0, 0, 10, 1], "localization"),  # 정확히 0.1 → 위치 오류(≥ 0.1)
        ([0, 0, 10, 0.99], "background"),  # 0.099
        ([20, 20, 30, 30], "background"),  # 0
    ],
)
def test_fp_boundaries(box, kind):
    r = _one([box], [0.9])
    if kind == "tp":
        assert r.op_tp == 1 and sum(r.op_fp.values()) == 0 and sum(r.op_fn.values()) == 0
    else:
        assert r.op_tp == 0 and r.op_fp[kind] == 1 and sum(r.op_fp.values()) == 1
        assert r.op_fn == {"near": int(kind == "localization"), "missed": int(kind == "background")}


def test_fn_near_and_missed_boundaries():
    assert _one([[0, 0, 10, 1]], [0.9]).op_fn == {"near": 1, "missed": 0}  # IoU 0.1
    assert _one([[0, 0, 10, 0.99]], [0.9]).op_fn == {"near": 0, "missed": 1}
    assert _one(np.zeros((0, 4)), []).op_fn == {"near": 0, "missed": 1}


def test_duplicate_and_score_order():
    # 점수 높은 예측이 IoU 가 낮아도(0.5) 먼저 정답을 가져가고, 더 잘 맞는 낮은 점수 예측은 중복이 된다
    r = _one([[0, 0, 10, 5], [0, 0, 10, 10]], [0.9, 0.3])
    assert r.op_tp == 1 and r.op_fp == {**dict.fromkeys(FP_KINDS, 0), "duplicate": 1}
    # 1:1 — 두 정답 · 두 예측이면 둘 다 매칭
    two = np.array([[0, 0, 10, 10], [0, 0, 10, 9]], float)
    r2 = _one([[0, 0, 10, 10], [0, 0, 10, 9]], [0.9, 0.8], gt=two)
    assert r2.op_tp == 2 and sum(r2.op_fp.values()) == 0


def test_class_aware_matching():
    d = _dets([[0, 0, 10, 10]], [0.9], [1])
    r = score_image("i", "g", False, GT, np.array([0]), d, d)
    assert r.op_tp == 0 and r.op_fp["background"] == 1 and r.op_fn["missed"] == 1


def test_normal_image_fp_and_guard():
    r = _one([[1, 1, 5, 5], [6, 6, 9, 9]], [0.9, 0.5], gt=np.zeros((0, 4)), normal=True)
    assert r.op_fp == {**dict.fromkeys(FP_KINDS, 0), "normal_image": 2}
    with pytest.raises(ValueError, match="정상"):
        _one([], [], normal=True)


def _random_set(seed, n_img=40, n_bundles=12, nc=1):
    rng = np.random.default_rng(seed)
    recs, items, pe, pd = [], [], {}, {}
    for i in range(n_img):
        normal = rng.random() < 0.3
        n_gt = 0 if normal else int(rng.integers(1, 4))
        xy = rng.uniform(0, 150, (n_gt, 2))
        wh = rng.uniform(8, 60, (n_gt, 2))
        gt = np.concatenate([xy, xy + wh], 1)
        gcls = rng.integers(0, nc, n_gt)
        # 정답 근처 흔들린 예측 + 배경 예측
        jit = gt + rng.normal(0, 6, gt.shape) if n_gt else np.zeros((0, 4))
        bg_xy = rng.uniform(0, 150, (int(rng.integers(0, 4)), 2))
        bg = np.concatenate([bg_xy, bg_xy + rng.uniform(5, 40, bg_xy.shape)], 1)
        boxes = np.concatenate([jit, bg])
        boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
        scores = rng.uniform(0.001, 1, len(boxes))
        cls = np.concatenate([gcls, rng.integers(0, nc, len(bg))]).astype(np.int64)
        key, bundle = f"im{i}", f"b{i % n_bundles}"
        items.append(
            Item(
                key,
                f"images/{key}",
                200,
                200,
                "s1",
                "val",
                bundle,
                normal,
                tuple(
                    (int(c), *map(float, (b[0], b[1], b[2] - b[0], b[3] - b[1])))
                    for c, b in zip(gcls, gt, strict=True)
                ),
            )
        )
        pe[key] = Detections(boxes, scores, cls)
        keep = scores >= 0.25
        pd[key] = Detections(boxes[keep], scores[keep], cls[keep])
    recs = contract_records(items, pe, pd)
    return items, pe, pd, recs


@pytest.mark.parametrize(("seed", "nc"), [(0, 1), (1, 1), (2, 3)])
def test_map_equals_pycocotools_and_sums_hold(seed, nc):
    items, pe, _, recs = _random_set(seed, nc=nc)
    s = summarize(recs, nc)
    ref = coco_map(items, pe, nc, max_det=300)
    assert s["map50"] == pytest.approx(ref["map50"], abs=1e-12)
    assert s["map50_95"] == pytest.approx(ref["map50_95"], abs=1e-12)
    assert s["tp"] + s["fn"] == sum(s["gt_per_class"])
    assert sum(s["fp_breakdown"].values()) == s["fp"] and sum(s["fn_breakdown"].values()) == s["fn"]
    n_op = sum(r.op_tp + sum(r.op_fp.values()) for r in recs)
    assert s["tp"] + s["fp"] == n_op
    assert set(s["fp_breakdown"]) == set(FP_KINDS) and set(s["fn_breakdown"]) == set(FN_KINDS)


def test_summarize_rejects_inconsistent_records():
    _, _, _, recs = _random_set(0)
    bad = recs[0].__class__(**{**recs[0].__dict__, "op_tp": recs[0].op_tp + 1})
    with pytest.raises(ScoreConsistencyError):
        summarize([bad, *recs[1:]], 1)


def test_bootstrap_is_deterministic_and_shared_across_arms():
    _, _, _, recs = _random_set(0)
    a = bootstrap(recs, 1, n=50)
    b = bootstrap(recs, 1, n=50)
    assert a == b and a["seed"] == 0 and a["n_bundles"] == 12
    for m in a["metrics"].values():
        assert m["lo"] <= m["hi"] and m["n_defined"] <= 50
    # 같은 묶음 목록(순서 무관) → 같은 재표집 번호
    x, y = bundle_resamples(["b2", "b1", "b1"], 5), bundle_resamples(["b1", "b2"], 5)
    assert all(np.array_equal(p, q) for p, q in zip(x, y, strict=True))
    one = [r.__class__(**{**r.__dict__, "bundle": "only"}) for r in recs]
    c = bootstrap(one, 1, n=20)["metrics"]["map50"]
    assert c["lo"] == c["hi"] == pytest.approx(c["point"])  # 묶음 1개 → 폭 0


def test_iou_matrix_degenerate():
    assert iou_matrix(np.zeros((0, 4)), GT).shape == (0, 1)
    assert iou_matrix([[1, 1, 1, 1]], [[1, 1, 1, 1]])[0, 0] == 0.0


# ---- ultralytics val 지표와의 차이(표는 구현 규약) --------------------------------


def test_known_difference_from_ultralytics_on_perfect_predictions():
    """완전 예측: COCO 101점 = 1.0, ultralytics 보간(경계 보초값 · 사다리꼴) = 0.995."""
    from ultralytics.utils.metrics import compute_ap

    ap, *_ = compute_ap([0.5, 1.0], [1.0, 1.0])
    assert ap == pytest.approx(0.995)
    rec = _one([[0, 0, 10, 10]], [0.9])
    assert summarize([rec], 1)["map50"] == pytest.approx(1.0)  # pycocotools 와 같은 eps

"""단계 6: 참조 후처리(letterbox 역변환 · 클래스별 NMS → 원본 픽셀 COCO xywh) 와 Kotlin 공용 fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from export import nms

FIXTURE = Path("mobile/app/src/test/resources/nms_cases.json")


def _raw(boxes_cxcywh, scores):
    """[(cx,cy,w,h)], [[class scores]] → raw 출력 [4+nc, A]."""
    b = np.asarray(boxes_cxcywh, np.float32).T
    s = np.asarray(scores, np.float32).T
    return np.concatenate([b, s], 0)


def test_letterbox_params_wide_source_to_square():
    p = nms.letterbox_params(src_w=4032, src_h=1816, dst_w=640, dst_h=640)
    assert p.r == pytest.approx(640 / 4032)
    assert (p.new_w, p.new_h) == (640, 288)
    assert (p.left, p.top) == (0, 176)


def test_letterbox_rounding_is_half_to_even():
    # Python round 과 Kotlin Math.rint 는 둘 다 half-to-even — 두 구현이 같은 크기를 낸다.
    p = nms.letterbox_params(src_w=5, src_h=3, dst_w=4, dst_h=4)  # 3 * 0.8 = 2.4 → 2
    assert (p.new_w, p.new_h) == (4, 2)
    assert nms.round_half_even(2.5) == 2 and nms.round_half_even(3.5) == 4


def test_inverse_letterbox_roundtrip():
    # 축별 순방향(x·new_w/w + left) → 축별 역방향((x − left)·w/new_w) 이 원래 값으로 돌아온다(v0.1 §4).
    p = nms.letterbox_params(src_w=4032, src_h=1816, dst_w=640, dst_h=640)
    x0, y0, x1, y1 = 1000.0, 500.0, 1200.0, 640.0
    fwd = nms.letterbox_xyxy(np.array([[x0, y0, x1, y1]]), p, src_w=4032, src_h=1816)
    assert fwd[0, 1] == pytest.approx(500 * 288 / 1816 + 176)  # 세로 배율 36/227, 공통 r(10/63) 아님
    back = nms.unletterbox_xyxy(fwd, p, src_w=4032, src_h=1816)[0]
    assert back == pytest.approx([x0, y0, x1, y1], abs=1e-6)


def test_letterbox_minimum_dimension_and_floor_padding():
    # v0.1 §3: max(1, ·) — 4096×1 → 640×0 이 아니라 640×1, 패딩 ⌊(640 − 1)/2⌋ = 319 위 · 320 아래.
    p = nms.letterbox_params(4096, 1, 640, 640)
    assert (p.new_w, p.new_h, p.left, p.top, p.right, p.bottom) == (640, 1, 0, 319, 0, 320)


def test_class_wise_nms_keeps_other_class_and_suppresses_same_class():
    raw = _raw([(50, 50, 20, 20), (51, 50, 20, 20), (50, 50, 20, 20)],
               [[0.9, 0.0], [0.8, 0.0], [0.0, 0.7]])
    dets = nms.postprocess_raw(raw, conf=0.25, iou=0.7, max_det=100, src_w=100, src_h=100,
                               dst_w=100, dst_h=100)
    assert [(d["anchor_index"], d["class_index"]) for d in dets] == [(0, 0), (2, 1)]


def test_conf_threshold_inclusive_and_iou_threshold_exclusive():
    # 점수 == conf 는 남긴다(B 7-3 "conf ≥ τ"). IoU == iou 는 억제하지 않는다(IoU > iou 만 억제).
    raw = _raw([(5, 5, 10, 10), (5, 2.5, 10, 5)], [[0.5], [0.25]])  # IoU 정확히 0.5
    dets = nms.postprocess_raw(raw, conf=0.25, iou=0.5, max_det=10, src_w=10, src_h=10,
                               dst_w=10, dst_h=10)
    assert [d["anchor_index"] for d in dets] == [0, 1]
    dets = nms.postprocess_raw(raw, conf=0.26, iou=0.5, max_det=10, src_w=10, src_h=10,
                               dst_w=10, dst_h=10)
    assert [d["anchor_index"] for d in dets] == [0]


def test_ties_broken_by_anchor_index_and_max_det():
    raw = _raw([(10, 10, 4, 4), (30, 30, 4, 4), (50, 50, 4, 4)], [[0.6], [0.6], [0.6]])
    dets = nms.postprocess_raw(raw, conf=0.1, iou=0.7, max_det=2, src_w=64, src_h=64,
                               dst_w=64, dst_h=64)
    assert [d["anchor_index"] for d in dets] == [0, 1]


def test_output_is_original_pixel_coco_xywh_clipped():
    # 640×640 레터박스 입력의 박스를 4032×1816 원본 픽셀 COCO xywh(좌상단 원점) 로 되돌린다(공통 결정 C4).
    p = nms.letterbox_params(4032, 1816, 640, 640)
    cx, cy = 320.0, p.top + 10.0  # 위쪽 가장자리 근처, 일부는 패딩 영역으로 넘친다
    raw = _raw([(cx, cy, 64.0, 40.0)], [[0.9]])
    det = nms.postprocess_raw(raw, conf=0.25, iou=0.7, max_det=10, src_w=4032, src_h=1816,
                              dst_w=640, dst_h=640)[0]
    x, y, w, h = det["bbox_xywh"]
    assert y == 0.0  # 원본 위쪽 경계로 잘림
    assert x == pytest.approx((320 - 32) * 4032 / p.new_w) and w == pytest.approx(64 * 4032 / p.new_w)
    assert h == pytest.approx((cy + 20 - p.top) * 1816 / p.new_h)  # 세로는 세로 배율(축별)


def test_fixture_file_is_current():
    # Kotlin 단위시험이 읽는 fixture 가 지금 참조 구현의 결과와 같아야 한다.
    assert FIXTURE.exists(), "regenerate: python -m export.nms --write-fixture"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == nms.build_fixture()


def test_fixture_has_edge_and_random_cases():
    cases = nms.build_fixture()["cases"]
    names = {c["name"] for c in cases}
    assert {"class_wise", "conf_inclusive_iou_exclusive", "ties_and_max_det",
            "wide_source_clip"} <= names
    assert sum(name.startswith("random_") for name in names) >= 3
    for c in cases:
        dets = nms.postprocess_raw(np.asarray(c["raw"], np.float32), **c["params"])
        assert dets == c["expected"]


@pytest.mark.parametrize("dst_w,dst_h,src_w,src_h", [(640, 640, 640, 640),
                                                  (640, 288, 1280, 576)])
def test_normalized_coords_match_pixels_without_mutating_input(dst_w, dst_h, src_w, src_h):
    normalized = _raw([(0.5, 0.5, 0.125, 0.25)], [[0.9]])
    original = normalized.copy()
    pixels = normalized.copy()
    pixels[:4] *= np.asarray([dst_w, dst_h, dst_w, dst_h])[:, None]
    params = {"conf": 0.25, "iou": 0.7, "max_det": 10, "src_w": src_w, "src_h": src_h,
              "dst_w": dst_w, "dst_h": dst_h}
    expected = nms.postprocess_raw(pixels, coords="input_pixels", **params)
    assert nms.postprocess_raw(normalized, coords="normalized", **params) == expected
    assert expected[0]["bbox_xywh"] == pytest.approx(
        [0.4375 * src_w, 0.375 * src_h, 0.125 * src_w, 0.25 * src_h])
    np.testing.assert_array_equal(normalized, original)


@pytest.mark.parametrize("coords", [None, "pixels", "", "other"])
def test_unknown_coords_rejected(coords):
    with pytest.raises(ValueError, match="unsupported output coords"):
        nms.postprocess_raw(_raw([(10, 10, 4, 4)], [[0.9]]), conf=0.25, iou=0.7,
                            max_det=10, src_w=64, src_h=64, dst_w=64, dst_h=64, coords=coords)


@pytest.mark.parametrize("src_w,src_h,box", [
    (4032, 1816, (10, 10, 20, 20)),
    (4032, 1816, (320, 166, 32, 20)),
    (4032, 1816, (320, 475, 32, 20)),
    (1816, 4032, (166, 320, 20, 32)),
    (1816, 4032, (475, 320, 20, 32)),
])
def test_padding_and_edge_touching_boxes_are_removed(src_w, src_h, box):
    assert nms.postprocess_raw(_raw([box], [[0.9]]), conf=0.25, iou=0.7, max_det=10,
                               src_w=src_w, src_h=src_h, dst_w=640, dst_h=640) == []


def test_partly_clipped_box_is_preserved_after_empty_boxes():
    raw = _raw([(10, 10, 20, 20), (320, 166, 32, 20), (320, 181, 32, 20)],
               [[0.9], [0.8], [0.7]])
    detections = nms.postprocess_raw(raw, conf=0.25, iou=0.7, max_det=10,
                                    src_w=4032, src_h=1816, dst_w=640, dst_h=640)
    assert len(detections) == 1
    assert detections[0]["anchor_index"] == 2
    assert detections[0]["bbox_xywh"] == pytest.approx([1915.2, 0.0, 201.6, 15 * 1816 / 288])

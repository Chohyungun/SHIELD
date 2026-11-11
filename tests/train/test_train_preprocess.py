import numpy as np
import pytest

from training.preprocess import (
    PAD_VALUE,
    apply_letterbox,
    boxes_to_input,
    boxes_to_original,
    letterbox_params,
)


def test_letterbox_params_wide_image():
    lb = letterbox_params(4032, 1816, 640, 640)
    assert lb.new_w == 640 and lb.new_h == round(1816 * 640 / 4032)
    assert lb.pad_x == 0 and lb.pad_y == (640 - lb.new_h) // 2
    assert lb.r == pytest.approx(640 / 4032)


def test_apply_letterbox_shape_and_padding():
    img = np.full((64, 128, 3), 7, dtype=np.uint8)
    lb = letterbox_params(128, 64, 64, 64)
    out = apply_letterbox(img, lb)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert (out[0, 0] == PAD_VALUE).all() and (out[32, 32] == 7).all()


@pytest.mark.parametrize(
    "wh,target", [((4032, 1816), (640, 640)), ((128, 64), (64, 64)), ((333, 777), (640, 480))]
)
def test_box_round_trip(wh, target):
    rng = np.random.default_rng(0)
    w, h = wh
    x1 = rng.uniform(0, w - 2, 50)
    y1 = rng.uniform(0, h - 2, 50)
    boxes = np.stack(
        [
            x1,
            y1,
            np.minimum(x1 + rng.uniform(1, 200, 50), w),
            np.minimum(y1 + rng.uniform(1, 200, 50), h),
        ],
        1,
    )
    lb = letterbox_params(w, h, *target)
    back = boxes_to_original(boxes_to_input(boxes, lb), lb)
    assert np.abs(back - boxes).max() <= 1e-4

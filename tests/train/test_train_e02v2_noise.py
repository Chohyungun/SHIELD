from pathlib import Path

import numpy as np
import pytest
import torch

from training.config import load_config
from training.data import Item, make_loader
from training.e02v2_noise import (
    FieldNoiseDataset,
    RoundEMA,
    calibration_from_sessions,
    collate_field_noise,
    degrade_image,
    load_noise_profile,
    photometric,
    plan_noise,
    warp_boxes,
)

CONFIG = Path("configs/train")


@pytest.fixture
def profile():
    return load_noise_profile(CONFIG / "e02v2_noise.yaml")


def test_noon_field_calibration_excludes_holdout_test_and_unapproved(profile):
    row = {
        "split": "val",
        "approved": True,
        "available_at": "2026-12-01T03:00:00Z",
        "long_edge": 640,
        "lap_var": 20,
        "brightness": 80,
    }
    early = row | {"lap_var": 60, "brightness": 160, "split": "train"}
    ignored = [
        row | {"split": "test", "long_edge": 320},
        row | {"split": "holdout", "long_edge": 320},
        row | {"approved": False, "long_edge": 320},
        row | {"available_at": "2026-12-01T03:00:01Z", "long_edge": 320},
    ]
    calibration = calibration_from_sessions([row, early, *ignored], profile)
    assert calibration["samples"] == 2
    assert calibration["lap_reference"] == 50
    assert calibration["brightness_median"] == 120
    assert calibration["blur"][0] < calibration["blur"][1]
    assert calibration_from_sessions(ignored, profile)["source"] == "defaults"
    with pytest.raises(ValueError, match="fixed measurement size"):
        calibration_from_sessions([row | {"long_edge": 320}], profile)


def test_noise_caps_all_photometric_shapes_and_fixed_corruption(profile):
    fallback = calibration_from_sessions([], profile)
    rng = np.random.default_rng(42)
    img = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    for name, bounds in profile["photometric"].items():
        out = photometric(img, name, np.mean(bounds), rng)
        assert out.shape == img.shape and out.dtype == np.uint8, name
    profile["probability"] = {"photometric": 1.0, "geometry": 1.0}
    for i in range(40):
        selected = [n for n, _ in plan_noise(profile, fallback, np.random.default_rng(i))]
        assert len(set(selected)) == 3
        assert sum(n in profile["photometric"] for n in selected) == 2
        assert sum(n in profile["geometry"] for n in selected) == 1
    assert np.array_equal(
        degrade_image(img, profile, fallback, 23), degrade_image(img, profile, fallback, 23)
    )
    assert not np.array_equal(degrade_image(img, profile, fallback, 23), img)


def test_warp_projects_every_corner_and_clips():
    boxes = np.array([[0.0, 0, 10, 20], [12.0, 5, 14, 7], [30.0, 5, 40, 10]])
    matrix = np.array([[0.0, -1, 17], [1.0, 0, -4], [0.0, 0, 1.0]])
    clipped, keep = warp_boxes(boxes, matrix, 24, 16, 2, 0.5)
    np.testing.assert_array_equal(clipped[0], [0, 0, 17, 6])
    np.testing.assert_array_equal(keep, [True, True, False])
    empty, mask = warp_boxes(np.empty((0, 4)), matrix, 24, 16, 2, 0.5)
    assert empty.shape == (0, 4) and mask.shape == (0,)


def test_common_samples_and_mosaic_at_190(profile, tmp_path):
    cfg = load_config([CONFIG / "base.yaml", CONFIG / "e02_v1.yaml"])
    cfg = cfg.model_copy(update={"budget": cfg.budget.model_copy(update={"rounds": 40})})
    items = [
        Item(
            f"{bucket}/{n}",
            f"{bucket}/{n}",
            36,
            24,
            bucket,
            "train",
            "group",
            False,
            ((0, 10.0, 8.0, 8.0, 4.0),),
        )
        for bucket in ("s1", "s2")
        for n in range(4)
    ]

    class Cache:
        root = tmp_path

        def read(self, item):
            value = 18 * int(item.image_key[-1]) + (30 if item.bucket == "s2" else 0)
            return np.full((24, 36, 3), value, np.uint8)

    calibration = calibration_from_sessions([], profile)
    pooled = FieldNoiseDataset(list(reversed(items)), cfg, Cache(), profile, calibration)
    local = FieldNoiseDataset(items[:4], cfg, Cache(), profile, calibration)
    assert pooled.mosaic_until == local.mosaic_until == 190
    for epoch in (0, 99, 100, 189, 190, 199):
        a = pooled[(7, 17, epoch)]
        b = local[(0, 23, epoch)]
        assert torch.equal(a["img"], b["img"])
        assert torch.equal(a["bboxes"], b["bboxes"])
        assert a["field_dropped_boxes"] == b["field_dropped_boxes"]
    batch = next(
        iter(
            make_loader(
                local,
                2,
                seed=0,
                stream="test",
                epoch=192,
                shuffle=False,
                include_epoch=True,
                collate_fn=collate_field_noise,
            )
        )
    )
    assert "field_dropped_boxes" in batch


def test_ema_resume_preserves_raw_and_integer_buffers():
    init = {"weight": torch.tensor([0.0, 10.0]), "steps": torch.tensor(0)}
    raw = {"weight": torch.tensor([4.0, 2.0]), "steps": torch.tensor(3)}
    ema = RoundEMA(init, 0.9)
    ema.update(raw, 1)
    assert torch.equal(ema.shadow["weight"], raw["weight"])
    torch.testing.assert_close(raw["weight"], torch.tensor([4.0, 2.0]))
    assert ema.shadow["steps"].item() == 3
    checkpoint = ema.state_dict() | {"shadow": {k: v.clone() for k, v in ema.shadow.items()}}
    restored = RoundEMA(raw, 0.9)
    with pytest.raises(ValueError, match="raw training round"):
        restored.load_state_dict(checkpoint, 2)
    with pytest.raises(ValueError, match="schedule"):
        restored.load_state_dict({k: v for k, v in checkpoint.items() if k != "schedule"}, 1)
    restored.load_state_dict(checkpoint, 1)
    next_raw = {"weight": torch.tensor([1.0, 9.0]), "steps": torch.tensor(8)}
    for runner in (ema, restored):
        with pytest.raises(ValueError, match="consecutive"):
            runner.update(next_raw, 1)
        runner.update(next_raw, 2)
    for key in ema.shadow:
        torch.testing.assert_close(ema.shadow[key], restored.shadow[key])
    torch.testing.assert_close(ema.shadow["weight"], torch.tensor([2.0, 20 / 3]))


def test_round_ema_schedule_and_zero_initial_share():
    ema = RoundEMA({"w": torch.tensor(-10.0, dtype=torch.float64)}, 0.9)
    same = RoundEMA({"w": torch.tensor(90.0, dtype=torch.float64)}, 0.9)
    expected = 1.0
    for r in range(1, 41):
        state = {"w": torch.tensor(float(r), dtype=torch.float64)}
        for runner in (ema, same):
            runner.update(state, r)
        decay = min(0.9, (r - 1) / (r + 1))
        expected = decay * expected + (1 - decay) * r
        assert ema.shadow["w"].item() == pytest.approx(expected)
        assert torch.equal(ema.shadow["w"], same.shadow["w"])

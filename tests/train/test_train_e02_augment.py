from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from training.config import TrainConfig, config_sha256, config_to_yaml, load_config
from training.data import DetectionDataset, Item, make_loader
from training.e02_augment import E02DetectionDataset, _place, train_loader_factory

BASE = "configs/train/base.yaml"


def config(arm="pooled", *overrides):
    return load_config(
        [BASE, "configs/train/e02_v1.yaml", f"configs/train/e02_{arm}.yaml"],
        ["model.imgsz=[64,64]", *overrides],
    )


@pytest.fixture
def sources(tmp_path):
    items = []
    for idx in range(4):
        width, height = 100 + idx * 10, 100
        name = f"{idx}.png"
        rgb = np.random.default_rng(idx).integers(0, 256, (height, width, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(tmp_path / name)
        items.append(
            Item(
                name,
                name,
                width,
                height,
                "s1",
                "train",
                str(idx),
                False,
                ((idx % 2, 0, 0, width, height),),
            )
        )
    (tmp_path / "COMPLETE").write_text("fixture-complete\n")
    return tmp_path, items


def assert_same_batch(left, right):
    for key in ("img", "cls", "bboxes", "batch_idx"):
        assert torch.equal(left[key], right[key]), key
    for key in ("image_keys", "letterboxes"):
        assert left[key] == right[key], key


def test_visible_fraction_and_pixel_limit():
    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    source = np.full_like(canvas, 9)
    boxes = np.array([[0, 2, 30, 7], [19, 8, 21, 16], [0, 17, 22, 27], [0, 27, 22, 28]])
    clipped, keep = _place(canvas, source, boxes, 32, 32, (-20, 0), 2, 0.1)
    assert keep.tolist() == [True, False, False, False]
    assert clipped.tolist() == [[0, 2, 10, 7]]
    assert np.all(canvas[:, :12] == 9)
    assert np.all(canvas[:, 12:] == 0)
    clipped, keep = _place(canvas, source, np.array([[2, 2, 22, 10]]), 32, 32, (-20, 0), 2, 0.1)
    assert keep.tolist() == [True]
    assert clipped.tolist() == [[0, 2, 2, 10]]


def test_mosaic_tiles_geometry_and_cutoff(sources):
    root, items = sources
    cfg = config(
        "pooled",
        "augment.scale_min=1",
        "augment.scale_max=1",
        "augment.hflip=0",
        "e02_augment.vflip=0",
        "e02_augment.mosaic_translate=0",
    )
    items = [
        replace(item, width=100, rel_path=items[0].rel_path, boxes=((idx, 0, 0, 100, 100),))
        for idx, item in enumerate(items)
    ]
    ds = E02DetectionDataset(root, items, cfg)
    on, off = ds[(0, 314, 89)], ds[(0, 314, 90)]
    assert sorted(on["cls"].ravel().tolist()) == [0, 1, 2, 3]
    torch.testing.assert_close(
        on["bboxes"],
        torch.tensor(
            [
                [0.25, 0.25, 0.5, 0.5],
                [0.75, 0.25, 0.5, 0.5],
                [0.25, 0.75, 0.5, 0.5],
                [0.75, 0.75, 0.5, 0.5],
            ]
        ),
    )
    assert off["cls"].ravel().tolist() == [0]
    assert off["bboxes"].tolist() == [[0.5, 0.5, 1.0, 1.0]]
    assert E02DetectionDataset(root, items, config("fedavg")).mosaic_until == 90


def test_flip_transforms_image_and_box(sources):
    root, items = sources
    one = replace(items[0], boxes=((0, 10, 20, 30, 40),))
    common = (
        "augment.scale_min=1",
        "augment.scale_max=1",
        "augment.hsv_h=0",
        "augment.hsv_s=0",
        "augment.hsv_v=0",
    )
    before = E02DetectionDataset(
        root, [one], config("pooled", *common, "augment.hflip=0", "e02_augment.vflip=0")
    )[(0, 42, 90)]
    after = E02DetectionDataset(
        root, [one], config("pooled", *common, "augment.hflip=1", "e02_augment.vflip=1")
    )[(0, 42, 90)]
    torch.testing.assert_close(after["bboxes"], torch.tensor([[0.75, 0.6, 0.3, 0.4]]))
    assert torch.equal(after["img"], before["img"].flip((1, 2)))


@pytest.mark.parametrize("epoch", [89, 90])
def test_worker_determinism_and_cold_warm_cache(sources, tmp_path, epoch):
    root, items = sources
    cfg = config("pooled", "budget.batch_size=2")
    cold = train_loader_factory(cfg, root, items, "pooled", 2, tmp_path / "cache")
    uncached = train_loader_factory(cfg, root, items, "pooled", 0)
    expected = list(uncached(epoch=epoch))
    for left, right in zip(expected, cold(epoch=epoch), strict=True):
        assert_same_batch(left, right)
    assert len(list((tmp_path / "cache").glob("*/*.npy"))) == len(items)
    for item in items:
        (root / item.rel_path).rename(root / f"{item.rel_path}.moved")
    for left, right in zip(expected, cold(epoch=epoch), strict=True):
        assert_same_batch(left, right)


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("local", "7416215bab1036bef3ec8c073d08065268a9ef6f2fa732af49a941a3b9fa1dfb"),
        ("pooled", "942630a01cd4b783cca786928ad10fadc66ebb37acec0642d31e6183234fff1f"),
        ("fedavg", "8d1d3f3bb0ab46c12594b8baad12760b4e8ac7f5ac226b687f6595eb162d224a"),
    ],
)
def test_e01_hash_and_legacy_loader(sources, arm, expected):
    root, items = sources
    cfg = load_config(
        [BASE, "configs/train/e01_v1.yaml", f"configs/train/e01_{arm}.yaml"],
        ["local_silo=s1"] if arm == "local" else [],
    )
    assert config_sha256(cfg) == expected
    ds = DetectionDataset(root, items, cfg.model.imgsz, cfg.augment)
    legacy = make_loader(ds, 16, seed=cfg.seed, stream="s1", epoch=90, shuffle=True)
    current = train_loader_factory(cfg, root, items, "s1", 0)(epoch=90)
    assert_same_batch(next(iter(legacy)), next(iter(current)))


def test_e02_config_round_trip_and_digest():
    cfg = config()
    restored = TrainConfig.model_validate(yaml.safe_load(config_to_yaml(cfg)))
    assert restored == cfg
    assert config_sha256(restored) == config_sha256(cfg)
    assert config_sha256(config("pooled", "e02_augment.vflip=0")) != config_sha256(cfg)

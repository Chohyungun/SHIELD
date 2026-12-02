"""E02 training geometry and optional Colab-local RGB cache."""

from __future__ import annotations

import os
import tempfile
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from training.config import TrainConfig
from training.data import DetectionDataset, _augment_hsv, decode_rgb, make_loader
from training.hashing import canonical_json, sha256_bytes
from training.preprocess import PAD_VALUE, letterbox_params


def _fit(width, height, out_w, out_h, scale):
    ratio = min(out_w / width, out_h / height) * scale
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def _place(canvas, source, boxes, width, height, offset, min_px, min_fraction):
    """Paste a tile and return its clipped boxes and their original row mask."""
    ox, oy = offset
    out_h, out_w = canvas.shape[:2]
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + width, out_w), min(oy + height, out_h)
    if x0 < x1 and y0 < y1:
        tile = cv2.resize(source, (width, height), interpolation=cv2.INTER_LINEAR)
        canvas[y0:y1, x0:x1] = tile[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    projected = boxes + [ox, oy, ox, oy]
    area = (projected[:, 2] - projected[:, 0]) * (projected[:, 3] - projected[:, 1])
    clipped = projected.clip(0, [out_w, out_h, out_w, out_h])
    w, h = (clipped[:, 2:] - clipped[:, :2]).T
    keep = (w >= min_px) & (h >= min_px) & (w * h >= area * min_fraction)
    return clipped[keep], keep


def local_cache_dir(work: Path, enabled: bool) -> Path | None:
    if not enabled:
        return None
    cache = (Path(work) / "image_cache").resolve()
    content = Path("/content")
    if not cache.is_relative_to(content) or any(
        p.is_mount() for p in (cache, *cache.parents) if p != content and p.is_relative_to(content)
    ):
        raise ValueError("--cache-images requires a Colab VM-local work directory under /content")
    return cache


class E02DetectionDataset(DetectionDataset):
    def __init__(
        self, root, items, cfg: TrainConfig, cache_dir: Path | None = None, *, stage_end_epoch=None
    ):
        super().__init__(root, items, cfg.model.imgsz, cfg.augment)
        self.e02 = cfg.e02_augment
        if self.e02 is None:
            raise ValueError("e02_augment is required")
        end_epoch = cfg.budget.local_epochs * cfg.budget.rounds
        if self.e02.mosaic_off_scope == "stage":
            if stage_end_epoch is None or not 0 < stage_end_epoch <= end_epoch:
                raise ValueError("Per-stage mosaic needs the active stage's ending epoch")
            end_epoch = stage_end_epoch
        self.mosaic_until = end_epoch - self.e02.mosaic_off_epochs
        self.cache_dir = None
        if cache_dir is not None:
            namespace = sha256_bytes(
                canonical_json(
                    [
                        "rgb-linear-fit-v1",
                        (self.root / "COMPLETE").read_text().strip(),
                        self.in_w,
                        self.in_h,
                        cv2.__version__,
                    ]
                ).encode()
            )
            self.cache_dir = cache_dir / namespace
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _source(self, item):
        size = _fit(item.width, item.height, self.in_w, self.in_h, 1.0)
        path = None
        if self.cache_dir is not None:
            key = sha256_bytes(item.image_key.encode())
            path = self.cache_dir / f"{key}.npy"
            if path.is_file():
                cached = np.load(path, allow_pickle=False)
                if cached.shape != (size[1], size[0], 3) or cached.dtype != np.uint8:
                    raise ValueError("invalid resized RGB cache entry")
                return cached

        rgb = decode_rgb(self.root / item.rel_path, item.width, item.height)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        if path is not None:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                np.save(temp, rgb, allow_pickle=False)
            os.replace(temp.name, path)
        return rgb

    def _tile(self, canvas, idx, rng, corner=None):
        item = self.items[idx]
        W, H = self.in_w, self.in_h
        scale = rng.uniform(self.augment.scale_min, self.augment.scale_max)
        width, height = _fit(item.width, item.height, W, H, scale)
        if corner is None:
            ox = int(rng.integers(min(0, W - width), max(0, W - width) + 1))
            oy = int(rng.integers(min(0, H - height), max(0, H - height) + 1))
        else:
            cx, cy, left, top = corner
            ox = cx - width if left else cx
            oy = cy - height if top else cy
        boxes = np.array(
            [[x, y, x + w, y + h] for _, x, y, w, h in item.boxes], dtype=np.float64
        ).reshape(-1, 4)
        boxes *= [width / item.width, height / item.height] * 2
        clipped, keep = _place(
            canvas,
            self._source(item),
            boxes,
            width,
            height,
            (ox, oy),
            self.e02.min_box_px,
            self.e02.min_visible_fraction,
        )
        cls = np.array([b[0] for b in item.boxes], dtype=np.float32).reshape(-1, 1)
        return clipped, cls[keep]

    def _mosaic_peers(self, idx, rng):
        # Sample without replacement when the stream has at least four images.
        if len(self.items) < 4:
            return rng.integers(len(self.items), size=3)
        peers = rng.choice(len(self.items) - 1, 3, replace=False)
        return peers + (peers >= idx)

    def __getitem__(self, key):
        idx, sample_seed, epoch = key
        item = self.items[idx]
        rng = np.random.default_rng(sample_seed)
        W, H = self.in_w, self.in_h
        canvas = np.full((H, W, 3), PAD_VALUE, dtype=np.uint8)
        if epoch < self.mosaic_until and rng.random() < self.e02.mosaic:
            dx, dy = rng.uniform(-self.e02.mosaic_translate, self.e02.mosaic_translate, 2)
            cx, cy = round(W * (0.5 + dx)), round(H * (0.5 + dy))
            peers = self._mosaic_peers(idx, rng)
            tiles = [
                self._tile(canvas, tile_idx, rng, (cx, cy, left, top))
                for tile_idx, (left, top) in zip(
                    (idx, *peers),
                    ((True, True), (False, True), (True, False), (False, False)),
                    strict=True,
                )
            ]
            boxes = np.concatenate([b for b, _ in tiles])
            cls = np.concatenate([c for _, c in tiles])
        else:
            boxes, cls = self._tile(canvas, idx, rng)
        if rng.random() < self.augment.hflip:
            canvas = np.ascontiguousarray(canvas[:, ::-1])
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        if rng.random() < self.e02.vflip:
            canvas = np.ascontiguousarray(canvas[::-1, :])
            boxes[:, [1, 3]] = H - boxes[:, [3, 1]]
        gains = (
            rng.uniform(-1, 1, 3) * [self.augment.hsv_h, self.augment.hsv_s, self.augment.hsv_v] + 1
        )
        img = _augment_hsv(canvas, gains)
        xy0, xy1 = boxes[:, :2], boxes[:, 2:]
        labels = np.concatenate(((xy0 + xy1) / 2, xy1 - xy0), axis=1)
        labels = (labels / [W, H, W, H]).astype(np.float32)
        return {
            "img": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            "cls": torch.from_numpy(cls),
            "bboxes": torch.from_numpy(labels),
            "image_key": item.image_key,
            "letterbox": letterbox_params(item.width, item.height, W, H),
        }


def train_loader_factory(cfg, root, items, stream, num_workers, cache_dir=None):
    if cfg.e02_augment is None:
        if cache_dir is not None:
            raise ValueError("--cache-images requires E02 augmentation")
        dataset = DetectionDataset(root, items, cfg.model.imgsz, cfg.augment)
    else:
        dataset = E02DetectionDataset(root, items, cfg, cache_dir)
    return partial(
        make_loader,
        dataset,
        cfg.budget.batch_size,
        seed=cfg.seed,
        stream=stream,
        shuffle=True,
        num_workers=num_workers,
        include_epoch=cfg.e02_augment is not None,
    )

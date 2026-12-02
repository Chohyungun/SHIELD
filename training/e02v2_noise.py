"""Deterministic field degradation and rounded-block EMA for E02 v2."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

import cv2
import numpy as np
import torch
import yaml

from training.data import collate
from training.e02v2_arrivals import KST, _time
from training.e02v2_cache import V2DetectionDataset
from training.e02v2_policy import validate_ema_decay
from training.preprocess import PAD_VALUE
from training.seed import derive_seed

CALIBRATION_CUTOFF = datetime(2026, 12, 1, 12, tzinfo=KST)


def load_noise_profile(path):
    with path.open(encoding="utf-8") as file:
        profile = yaml.safe_load(file)
    validate_ema_decay(profile["ema_decay"])
    return profile


def calibration_from_sessions(rows, profile):
    """Return severity ranges for approved train/val measurements available by noon KST."""
    calib = profile["calibration"]
    selected = [
        row
        for row in rows
        if row["split"] in ("train", "val")
        and row["approved"] is True
        and _time(row["available_at"]) <= CALIBRATION_CUTOFF
    ]
    if not selected:
        return {"source": "defaults", "samples": 0, "blur": [0.0, 1.0], "light": [0.0, 1.0]}
    if any(row["long_edge"] != calib["long_edge"] for row in selected):
        raise ValueError("Field metrics must use the configured fixed measurement size")
    lap, bright = np.array([(row["lap_var"], row["brightness"]) for row in selected], dtype=float).T
    if (
        not np.isfinite([lap, bright]).all()
        or np.any(lap < 0)
        or np.any((bright < 0) | (bright > 255))
    ):
        raise ValueError("Invalid field noise measurement")
    lap_ref = max(np.quantile(lap, calib["lap_reference_quantile"]), calib["lap_floor"])
    weak = np.maximum(0, 1 - lap / lap_ref)
    uneven = np.abs(bright - np.median(bright)) / calib["brightness_span"]

    def limits(values):
        mid, tail = np.quantile(values, [0.5, 0.9]).clip(0, 1)
        return [float(mid), float(min(1, max(tail, mid + calib["minimum_span"])))]

    return {
        "source": "field",
        "samples": len(selected),
        "lap_reference": float(lap_ref),
        "brightness_median": float(np.median(bright)),
        "blur": limits(weak),
        "light": limits(uneven),
    }


def _choice(names, rng, probability, cap):
    n = min(len(names), int(np.count_nonzero(rng.random(cap) < probability)))
    return rng.choice(sorted(names), n, replace=False)


def plan_noise(profile, calibration, rng, *, geometry=True, require_corruption=False):
    photo = profile["photometric"]
    geom = profile["geometry"]
    selection = []
    selected = _choice(photo, rng, profile["probability"]["photometric"], 2)
    if require_corruption and not len(selected):
        selected = rng.choice(sorted(photo), 1)
    for name in selected:
        kind = (
            "blur"
            if name in {"motion_blur", "defocus_blur", "resample", "jpeg", "sensor_noise"}
            else "light"
        )
        a, b = photo[name]
        selection.append((str(name), a + (b - a) * rng.uniform(*calibration[kind])))
    if geometry:
        for name in _choice(geom, rng, profile["probability"]["geometry"], 1):
            selection.append((str(name), rng.uniform(*geom[name])))
    rng.shuffle(selection)
    return selection


def _u8(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def _spot(h, w, rng):
    y, x = np.ogrid[:h, :w]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    sx, sy = rng.uniform(0.15, 0.45) * w, rng.uniform(0.15, 0.45) * h
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))[:, :, None]


def photometric(image, name, strength, rng):
    h, w = image.shape[:2]
    if name == "motion_blur":
        k = max(3, round(strength) | 1)
        kernel = np.zeros((k, k), np.float32)
        angle = rng.uniform(0, np.pi)
        mid = k // 2
        dx, dy = np.round(mid * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        cv2.line(kernel, (mid - dx, mid - dy), (mid + dx, mid + dy), 1, 1)
        return cv2.filter2D(image, -1, kernel / kernel.sum())
    if name == "defocus_blur":
        return cv2.GaussianBlur(image, (0, 0), strength)
    if name == "resample":
        small = max(1, round(w * strength)), max(1, round(h * strength))
        return cv2.resize(cv2.resize(image, small, interpolation=cv2.INTER_AREA), (w, h))
    if name == "jpeg":
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, round(strength)])
        if not ok:
            raise ValueError("JPEG augmentation could not encode the image")
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if name == "sensor_noise":
        return _u8(image + rng.normal(0, strength, size=image.shape).astype(np.float32))
    if name == "brightness":
        return _u8(image + strength * rng.choice([-1, 1]))
    if name == "contrast":
        return _u8(128 + (image.astype(np.float32) - 128) * (1 + strength * rng.choice([-1, 1])))
    if name == "gamma":
        lut = _u8(255 * (np.arange(256) / 255) ** (1 + strength * rng.choice([-1, 1])))
        return cv2.LUT(image, lut)
    if name == "highlight":
        return _u8(image + strength * _spot(h, w, rng) * (255 - image))
    if name == "shadow":
        return _u8(image * (1 - strength * _spot(h, w, rng)))
    if name == "white_balance":
        return _u8(image * rng.uniform(1 - strength, 1 + strength, size=3))
    if name == "haze":
        return _u8(image * (1 - strength) + 224 * strength)
    if name == "droplets":
        mask = np.zeros((h, w), np.float32)
        for _ in range(3):
            cv2.circle(
                mask,
                (int(rng.integers(w)), int(rng.integers(h))),
                max(1, round(strength * min(w, h) * rng.uniform(0.35, 0.7))),
                1.0,
                -1,
            )
        mask = cv2.GaussianBlur(mask, (0, 0), max(1, min(w, h) * 0.008))[:, :, None]
        return _u8(image * (1 - mask) + cv2.GaussianBlur(image, (0, 0), 3) * mask * 0.7 + mask * 55)
    raise ValueError(f"Unknown field photometric operation {name!r}")


def warp_boxes(boxes, matrix, width, height, min_px, min_visible):
    if not len(boxes):
        return boxes.copy(), np.empty(0, dtype=bool)
    x0, y0, x1, y1 = boxes.T
    corners = np.stack((x0, y0, x1, y0, x1, y1, x0, y1), axis=-1).reshape(-1, 4, 2)
    points = cv2.perspectiveTransform(corners.astype(np.float64), matrix)
    projected = np.concatenate((points.min(axis=1), points.max(axis=1)), axis=1)
    clipped = projected.clip(0, [width, height, width, height])
    edge = clipped[:, 2:] - clipped[:, :2]
    full_area = (projected[:, 2:] - projected[:, :2]).prod(axis=1)
    keep = (edge >= min_px).all(axis=1) & (edge.prod(axis=1) >= full_area * min_visible)
    return clipped, keep


def _geometry(image, boxes, name, strength, rng, retention):
    h, w = image.shape[:2]
    if name == "occlusion":
        ow, oh = max(1, round(strength * w)), max(1, round(strength * h))
        x, y = int(rng.integers(w - ow + 1)), int(rng.integers(h - oh + 1))
        image = image.copy()
        image[y : y + oh, x : x + ow] = PAD_VALUE
        overlap = np.maximum(
            0, np.minimum(boxes[:, 2:], [x + ow, y + oh]) - np.maximum(boxes[:, :2], [x, y])
        ).prod(axis=1)
        area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        return image, boxes, overlap <= area * (1 - retention["min_visible_fraction"])
    if name == "rotation":
        affine = cv2.getRotationMatrix2D((w / 2, h / 2), strength * rng.choice([-1, 1]), 1.0)
        matrix = np.vstack((affine, [0, 0, 1]))
    elif name == "perspective":
        source = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        offsets = rng.uniform(-strength, strength, size=(4, 2)) * [w, h]
        matrix = cv2.getPerspectiveTransform(source, (source + offsets).astype(np.float32))
    else:
        raise ValueError(f"Unknown field geometry operation {name!r}")
    warped = cv2.warpPerspective(image, matrix, (w, h), borderValue=(PAD_VALUE,) * 3)
    clipped, keep = warp_boxes(
        boxes, matrix, w, h, retention["min_box_px"], retention["min_visible_fraction"]
    )
    return warped, clipped, keep


def degrade_image(image, profile, calibration, seed):
    """Photometric-only fixed corruption for val and test images; coordinates are preserved."""
    rng = np.random.default_rng(seed)
    for name, strength in plan_noise(
        profile, calibration, rng, geometry=False, require_corruption=True
    ):
        image = photometric(image, name, strength, rng)
    return image


class FieldNoiseDataset(V2DetectionDataset):
    def __init__(self, items, cfg, cache, profile, calibration, *, stage_end_epoch=None):
        super().__init__(items, cfg, cache, stage_end_epoch=stage_end_epoch)
        self.seed = cfg.seed
        self.profile, self.calibration = profile, calibration
        members = defaultdict(list)
        for idx, item in enumerate(self.items):
            members[item.bucket].append(idx)
        self.members = {
            bucket: np.array(sorted(ids, key=lambda idx: self.items[idx].image_key))
            for bucket, ids in members.items()
        }

    def _mosaic_peers(self, idx, rng):
        peers = self.members[self.items[idx].bucket]
        if len(peers) < 4:
            return rng.choice(peers, 3)
        return rng.choice(peers[peers != idx], 3, replace=False)

    def __getitem__(self, key):
        idx, _, epoch = key
        item = self.items[idx]
        seed = derive_seed(self.seed, item.bucket, epoch, item.image_key)
        sample = super().__getitem__((idx, seed, epoch))
        rng = np.random.default_rng(derive_seed(seed, "field-noise"))
        image = np.ascontiguousarray(sample["img"].numpy().transpose(1, 2, 0))
        wh = np.array([self.in_w, self.in_h])
        center, size = np.split(sample["bboxes"].numpy() * np.tile(wh, 2), 2, axis=1)
        boxes = np.concatenate((center - size / 2, center + size / 2), axis=1)
        dropped = Counter()
        for name, strength in plan_noise(self.profile, self.calibration, rng):
            if name in self.profile["photometric"]:
                image = photometric(image, name, strength, rng)
                continue
            image, projected, keep = _geometry(
                image, boxes, name, strength, rng, self.profile["retention"]
            )
            for cls, area in zip(
                sample["cls"].numpy().ravel()[~keep],
                (size[~keep] / wh * 640).prod(axis=1),
                strict=True,
            ):
                size_bin = "small" if area < 1024 else ("medium" if area < 9216 else "large")
                dropped[f"{int(cls)}/{size_bin}"] += 1
            boxes, sample["cls"] = projected[keep], sample["cls"][keep]
        lo, hi = boxes[:, :2], boxes[:, 2:]
        labels = np.concatenate(((lo + hi) / 2, hi - lo), axis=1) / np.tile(wh, 2)
        sample["img"] = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        sample["bboxes"] = torch.from_numpy(labels.astype(np.float32))
        sample["field_dropped_boxes"] = dict(dropped)
        return sample


def collate_field_noise(samples):
    batch = collate(samples)
    dropped = Counter()
    for sample in samples:
        dropped.update(sample["field_dropped_boxes"])
    batch["field_dropped_boxes"] = dict(dropped)
    return batch


class RoundEMA:
    """Evaluate a moving average of completed raw round states, with integer buffers copied."""

    SCHEDULE = "round-warmup-v1"

    def __init__(self, raw, decay):
        self.decay = validate_ema_decay(decay)
        self.round = 0
        self.shadow = {k: v.detach().clone() for k, v in raw.items()}

    def _compatible(self, tensors):
        if self.shadow.keys() != tensors.keys() or any(
            a.shape != tensors[key].shape or a.dtype != tensors[key].dtype
            for key, a in self.shadow.items()
        ):
            raise ValueError("Incompatible EMA state")

    @torch.no_grad()
    def update(self, raw, round_number):
        if round_number != self.round + 1:
            raise ValueError("EMA updates once per consecutive completed round")
        self._compatible(raw)
        decay = min(self.decay, (round_number - 1) / (round_number + 1))
        for key, shadow in self.shadow.items():
            current = raw[key].detach().to(shadow.device)
            if decay and shadow.is_floating_point():
                shadow.lerp_(current, 1 - decay)
            else:
                shadow.copy_(current)
        self.round = round_number

    def state_dict(self):
        return {
            "schedule": self.SCHEDULE,
            "decay": self.decay,
            "round": self.round,
            "shadow": self.shadow,
        }

    def load_state_dict(self, checkpoint, round_number):
        if (
            checkpoint.get("schedule") != self.SCHEDULE
            or checkpoint["decay"] != self.decay
            or checkpoint["round"] != round_number
            or round_number < 0
        ):
            raise ValueError(
                "EMA checkpoint must match the schedule, raw training round and configured decay"
            )
        self._compatible(checkpoint["shadow"])
        for key, shadow in self.shadow.items():
            shadow.copy_(checkpoint["shadow"][key])
        self.round = round_number

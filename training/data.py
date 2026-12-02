"""학습 서브셋, 이미지 증강, 분할 격리.

- 학습 대상 = scheme 일치 · 격리 아님 · task_det = 1. 정상(101)은 상자 없는 배경으로 포함.
- test · holdout 은 allow_eval_assets=True(최종 평가 명령) 일 때만 연다.
- 난수는 (seed, stream, epoch) 에서 유도 — 같은 epoch 에 같은 순서 · 같은 증강.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler

from training.config import AugmentCfg
from training.hashing import canonical_json, sha256_bytes, sha256_file
from training.preprocess import PAD_VALUE, apply_letterbox, boxes_to_input, letterbox_params
from training.seed import derive_seed

TRAIN_SPLITS = ("train", "val")
EVAL_ASSET_SPLITS = ("test", "holdout")
EXIF_ORIENTATION = 0x0112
MIN_BOX_PX = 2.0


class SplitAccessError(PermissionError):
    pass


@dataclass(frozen=True)
class ClassMap:
    version: str
    det_aihub_ids: tuple[int, ...]
    digest: str

    @property
    def nc(self) -> int:
        return len(self.det_aihub_ids)


def load_class_map(path: Path) -> ClassMap:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    version = raw.get("class_map_version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("class_map_version 은 비어 있지 않은 문자열이어야 한다(X1)")
    det = sorted(
        (int(c["det_index"]), int(c["aihub_id"]))
        for c in raw.get("classes", [])
        if c.get("det_index") is not None
    )
    if [d for d, _ in det] != list(range(len(det))) or not det:
        raise ValueError("det_index 는 0 부터 빈틈 · 중복 없이 이어져야 한다")
    ids = tuple(a for _, a in det)
    if len(set(ids)) != len(ids):
        raise ValueError("aihub_id 중복")
    return ClassMap(version, ids, sha256_file(Path(path)))


@dataclass(frozen=True)
class Item:
    image_key: str
    rel_path: str
    width: int
    height: int
    bucket: str
    split: str
    group_id: str
    is_normal: bool
    boxes: tuple[tuple[int, float, float, float, float], ...]  # (det_index, x, y, w, h) 픽셀


@dataclass(frozen=True)
class SubsetIndex:
    root: Path
    scheme: str
    class_map: ClassMap
    items: tuple[Item, ...]
    n_excluded_other_class: int = 0  # det_classes 선택으로 뺀 결함 이미지 수
    train_excluded: tuple[str, ...] = ()  # data.train_exclude 로 train 에서 뺀 image_key


def select_classes(class_map: ClassMap, det_classes: Sequence[int]) -> tuple[ClassMap, dict]:
    """고른 AI Hub id 만 남긴 매핑과 원 det_index → 새 det_index 대응. 버전에 선택을 남긴다."""
    missing = [a for a in det_classes if a not in class_map.det_aihub_ids]
    if missing or len(set(det_classes)) != len(det_classes):
        raise ValueError(
            f"det_classes 가 클래스 매핑에 없거나 중복: {missing or list(det_classes)}"
        )
    remap = {class_map.det_aihub_ids.index(a): i for i, a in enumerate(det_classes)}
    version = f"{class_map.version}+select[{','.join(str(a) for a in det_classes)}]"
    return ClassMap(version, tuple(det_classes), class_map.digest), remap


def load_index(
    root: Path,
    scheme: str,
    det_classes: Sequence[int] | None = None,
    train_exclude: Sequence[str] = (),
) -> SubsetIndex:
    root = Path(root)
    class_map = load_class_map(root / "classes.yaml")
    remap = None
    if det_classes is not None:
        selected, remap = select_classes(class_map, det_classes)
    with open(root / "subset_images.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and not {"scheme", "bucket", "split"} <= set(rows[0]):
        rows = _join_assignments(root, rows)
    boxes = defaultdict(list)
    with open(root / "annotations.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            a = json.loads(line)
            det = int(a["det_index"])
            if not 0 <= det < class_map.nc or class_map.det_aihub_ids[det] != int(a["aihub_id"]):
                raise ValueError(f"det_index ↔ aihub_id 가 클래스 매핑과 다르다: {a['image_key']}")
            x, y, w, h = (float(v) for v in a["bbox_xywh"])
            boxes[a["image_key"]].append((det, x, y, w, h))
    items, excluded = [], 0
    for r in rows:
        if r["scheme"] != scheme or r.get("quarantine") or str(r["task_det"]) != "1":
            continue
        key, w, h = r["image_key"], int(r["width"]), int(r["height"])
        is_normal = r["category_ids"] == "101"
        bx = tuple(sorted(boxes.get(key, [])))
        if is_normal == bool(bx):
            raise ValueError(f"정상 이미지에 상자가 있거나 결함 이미지에 상자가 없다: {key}")
        for _, x, y, bw, bh in bx:
            if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x + bw > w + 1e-6 or y + bh > h + 1e-6:
                raise ValueError(f"이미지 밖 상자: {key}")
        if remap is not None:
            if any(b[0] not in remap for b in bx):  # 다른 결함 클래스가 있으면 이미지째 뺀다
                excluded += 1
                continue
            bx = tuple(sorted((remap[d], *rest) for d, *rest in bx))
        items.append(
            Item(key, r["tar_member"], w, h, r["bucket"], r["split"], r["group_id"], is_normal, bx)
        )
    items.sort(key=lambda it: it.image_key)
    drop = set(train_exclude)
    if drop:
        train_keys = {it.image_key for it in items if it.split == "train"}
        if len(drop) != len(train_exclude) or not drop <= train_keys:
            raise ValueError(
                f"train_exclude 가 중복이거나 train 항목이 아니다: {sorted(drop - train_keys)}"
            )
        items = [it for it in items if it.image_key not in drop]
    if remap is not None:
        class_map = selected
    return SubsetIndex(root, scheme, class_map, tuple(items), excluded, tuple(sorted(drop)))


def _join_assignments(root: Path, rows: list[dict]) -> list[dict]:
    """scheme, bucket, split 중 빠진 열이 있으면 assignments.csv를 image_key로 결합한다."""
    path = root / "assignments.csv"
    if not path.is_file():
        raise ValueError(
            "subset_images.csv 에 scheme · bucket · split 이 없고 assignments.csv 도 없다"
        )
    with open(path, newline="", encoding="utf-8") as f:
        assign = list(csv.DictReader(f))
    by_key = defaultdict(list)
    for a in assign:
        by_key[a["image_key"]].append(a)
    return [{**r, **a} for r in rows for a in by_key.get(r["image_key"], [])]


def data_inputs(index: SubsetIndex) -> dict:
    filenames = ["COMPLETE", "subset_images.csv", "annotations.jsonl", "classes.yaml"]
    filenames.extend(
        name
        for name in ("assignments.csv", "meta.json", "SHA256SUMS")
        if (index.root / name).is_file()
    )
    assignments = sorted(
        (item.image_key, item.group_id, item.bucket, item.split) for item in index.items
    )
    return {
        "data_identity_schema": "nova508.train.data_identity/v1",
        "subset_complete_sha256": (index.root / "COMPLETE").read_text().strip(),
        "data_files_sha256": {name: sha256_file(index.root / name) for name in filenames},
        "assignments_sha256": sha256_bytes(canonical_json(assignments).encode("utf-8")),
        "class_map_version": index.class_map.version,
        "class_map_sha256": index.class_map.digest,
        "det_classes": list(index.class_map.det_aihub_ids),
        "n_excluded_other_class": index.n_excluded_other_class,
        "train_excluded": list(index.train_excluded),
        "scheme": index.scheme,
    }


def select(
    index: SubsetIndex, split: str, silos: tuple[str, ...], *, allow_eval_assets: bool = False
) -> list[Item]:
    if split in EVAL_ASSET_SPLITS and not allow_eval_assets:
        raise SplitAccessError(f"{split} 는 최종 평가 명령으로만 연다(평가 자산 격리)")
    if split not in TRAIN_SPLITS + EVAL_ASSET_SPLITS:
        raise ValueError(f"모르는 split: {split}")
    if split == "holdout":
        return [it for it in index.items if it.bucket == "holdout"]
    return [it for it in index.items if it.split == split and it.bucket in silos]


def n_train_images(index: SubsetIndex, silo: str) -> int:
    """FedAvg 가중치 n_k = 사일로 train 의 원 이미지 수(정상 배경 포함, 증강 수 아님)."""
    return len(select(index, "train", (silo,)))


def check_normal_fraction(items: list[Item], max_fraction: float) -> None:
    if items:
        frac = sum(it.is_normal for it in items) / len(items)
        if frac > max_fraction + 1e-12:
            raise ValueError(f"train 안 정상 비율 {frac:.3f} 가 상한 {max_fraction} 를 넘는다")


def calibration_list(index: SubsetIndex, silos: tuple[str, ...], n: int, seed: int) -> list[str]:
    """INT8 보정 목록 — train 에서만 뽑는다(C 소비)."""
    keys = sorted(it.image_key for it in select(index, "train", silos))
    rng = np.random.default_rng(derive_seed(seed, "calibration"))
    return sorted(rng.choice(keys, size=min(n, len(keys)), replace=False).tolist())


def decode_rgb(path: Path, width: int, height: int) -> np.ndarray:
    """EXIF 적용 프레임 RGB(프레임 규약 D19 — 결함 · 정상 모두 EXIF 적용 프레임 = 라벨 프레임).

    EXIF Orientation 을 적용한 뒤(ImageOps.exif_transpose) 크기가 라벨 (width, height) 와 다르면 즉시
    오류다. 라벨 상자는 이 프레임 좌표 그대로 쓴다(변환 없음). D14 #3 의 저장 프레임 규칙 · "EXIF 표지가
    있는 결함 거부" 는 폐기했다(근거: 스크래치 352/352 · 정상 1,258장).
    """
    with Image.open(path) as im:
        orientation = im.getexif().get(EXIF_ORIENTATION)
        arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    if arr.shape[1::-1] != (width, height):
        raise ValueError(
            f"EXIF 적용 프레임 크기 {arr.shape[1::-1]} 가 라벨 크기 {(width, height)} 와 다르다"
            f"(Orientation {orientation}): {path.name}"
        )
    return arr


def _augment_hsv(img: np.ndarray, gains: np.ndarray) -> np.ndarray:
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    x = np.arange(0, 256, dtype=np.float64)
    lut_h = ((x * gains[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * gains[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * gains[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class DetectionDataset(Dataset):
    """인덱스는 (항목 번호, 표본 시드) 쌍. 출력 상자는 입력 W×H 기준 정규화 cx, cy, w, h."""

    def __init__(
        self,
        root: Path,
        items: list[Item],
        imgsz: tuple[int, int],
        augment: AugmentCfg | None = None,
    ):
        self.root, self.items, self.augment = Path(root), list(items), augment
        self.in_w, self.in_h = imgsz

    def __len__(self) -> int:
        return len(self.items)

    def _geometry(self, img, boxes, rng):
        a, (w, h), W, H = self.augment, (img.shape[1], img.shape[0]), self.in_w, self.in_h
        s = rng.uniform(a.scale_min, a.scale_max)
        r = min(W / w, H / h) * s
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        ox = int(rng.integers(min(0, W - nw), max(0, W - nw) + 1))
        oy = int(rng.integers(min(0, H - nh), max(0, H - nh) + 1))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((H, W, 3), PAD_VALUE, dtype=np.uint8)
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + nw, W), min(oy + nh, H)
        canvas[y0:y1, x0:x1] = resized[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        b = boxes.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * (nw / w) + ox
        b[:, [1, 3]] = b[:, [1, 3]] * (nh / h) + oy
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        return canvas, b

    def __getitem__(self, key):
        idx, sample_seed = key
        it = self.items[idx]
        img = decode_rgb(self.root / it.rel_path, it.width, it.height)
        cls = np.array([b[0] for b in it.boxes], dtype=np.float32).reshape(-1, 1)
        xyxy = np.array(
            [[x, y, x + w, y + h] for _, x, y, w, h in it.boxes], dtype=np.float64
        ).reshape(-1, 4)
        lb = letterbox_params(img.shape[1], img.shape[0], self.in_w, self.in_h)  # EXIF 라벨 프레임
        if self.augment is None:
            img, xyxy = apply_letterbox(img, lb), boxes_to_input(xyxy, lb)
        else:
            rng = np.random.default_rng(sample_seed)
            img, xyxy = self._geometry(img, xyxy, rng)
            if rng.random() < self.augment.hflip:
                img = np.ascontiguousarray(img[:, ::-1])
                xyxy[:, [0, 2]] = self.in_w - xyxy[:, [2, 0]]
            gains = (
                rng.uniform(-1, 1, 3) * [self.augment.hsv_h, self.augment.hsv_s, self.augment.hsv_v]
                + 1
            )
            img = _augment_hsv(img, gains)
            keep = ((xyxy[:, 2] - xyxy[:, 0]) >= MIN_BOX_PX) & (
                (xyxy[:, 3] - xyxy[:, 1]) >= MIN_BOX_PX
            )
            xyxy, cls = xyxy[keep], cls[keep]
        cxcywh = np.stack(
            [
                (xyxy[:, 0] + xyxy[:, 2]) / 2 / self.in_w,
                (xyxy[:, 1] + xyxy[:, 3]) / 2 / self.in_h,
                (xyxy[:, 2] - xyxy[:, 0]) / self.in_w,
                (xyxy[:, 3] - xyxy[:, 1]) / self.in_h,
            ],
            1,
        ).astype(np.float32)
        return {
            "img": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            "cls": torch.from_numpy(cls),
            "bboxes": torch.from_numpy(cxcywh.reshape(-1, 4)),
            "image_key": it.image_key,
            "letterbox": lb,
        }


def collate(batch: list[dict]) -> dict:
    return {
        "img": torch.stack([b["img"] for b in batch]),
        "cls": torch.cat([b["cls"] for b in batch]),
        "bboxes": torch.cat([b["bboxes"] for b in batch]),
        "batch_idx": torch.cat(
            [torch.full((len(b["cls"]),), float(i)) for i, b in enumerate(batch)]
        ),
        "image_keys": [b["image_key"] for b in batch],
        "letterboxes": [b["letterbox"] for b in batch],
    }


class EpochSampler(Sampler):
    """(seed, stream, epoch) 로 순열과 표본 시드를 정한다 — 워커 수와 무관하게 결정적."""

    def __init__(
        self, n: int, seed: int, stream: str, epoch: int, shuffle: bool, *, include_epoch=False
    ):
        self.n = n
        self.epoch = epoch if include_epoch else None
        rng = np.random.default_rng(derive_seed(seed, stream, epoch))
        self.order = rng.permutation(n) if shuffle else np.arange(n)
        self.sample_seeds = rng.integers(0, 2**32, size=n, dtype=np.uint64)

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        for pos, idx in enumerate(self.order):
            key = int(idx), int(self.sample_seeds[pos])
            yield key if self.epoch is None else (*key, self.epoch)


def make_loader(
    dataset: DetectionDataset,
    batch_size: int,
    *,
    seed: int,
    stream: str,
    epoch: int,
    shuffle: bool,
    num_workers: int = 0,
    include_epoch: bool = False,
    prefetch_factor: int | None = None,
    pin_memory: bool = False,
    timeout: float = 0,
    collate_fn=collate,
) -> DataLoader:
    sampler = EpochSampler(len(dataset), seed, stream, epoch, shuffle, include_epoch=include_epoch)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        drop_last=False,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        timeout=timeout,
    )

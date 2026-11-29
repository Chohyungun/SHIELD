"""실데이터 이미지 읽기(fail-closed) · 프레임 규약 · 앱과 같은 letterbox 전처리.

- 프레임 규약(D19, model_io v0.1 §2): 입력과 좌표는 EXIF Orientation 을 적용한 프레임(= 라벨 프레임) 픽셀이다.
  `read_label_frame` 은 B 와 같은 Pillow `ImageOps.exif_transpose` 로 한 번 적용한다. 1~8 밖(0 · 9 · 없음)은
  항등이다. 앱(ImageFolderSource) 은 BitmapFactory 해독 뒤 같은 대응을 한 번 적용한다. 11-02 의 "저장 프레임"
  규약(02_C_report §13-3)은 D19 로 대체됐다.
- 실데이터 경로는 미추적 로컬 설정(configs/local/realdata.yaml) 의 approved_roots 아래만 허용한다. 설정이 없거나
  승인 근거(approval) 가 비었거나 경로가 밖이면 거부한다. 이미지는 읽기만 하고 복사하지 않는다.
- 리사이즈는 PIL 쌍선형(축소 시 안티앨리어싱). 앱(Bitmap.createScaledBitmap 쌍선형) 과 보간이 다르다 — 좌표 ·
  letterbox 크기는 같고 픽셀 값만 조금 다르다(보정 · 대조 입력용, 폰 정확도 주장에 쓰지 않는다).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from export import nms

LOCAL_CONFIG = Path("configs/local/realdata.yaml")
EXIF_ORIENTATION = 0x0112
PAD = 114


class RealDataNotApproved(RuntimeError):
    """승인된 실데이터 경로 설정이 없거나 경로가 그 밖이다."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_approval(path: str | os.PathLike = LOCAL_CONFIG) -> dict:
    p = Path(path)
    if not p.is_file():
        raise RealDataNotApproved(f"no real-data approval config ({p.name})")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    roots = [Path(r).expanduser().resolve() for r in cfg.get("approved_roots") or []]
    if not str(cfg.get("approval") or "").strip() or not roots:
        raise RealDataNotApproved(f"{p.name}: approval and approved_roots are required")
    return {**cfg, "approved_roots": roots}


def require_approved(path: str | os.PathLike, approval: dict) -> Path:
    p = Path(path).expanduser().resolve()
    if not any(p.is_relative_to(r) for r in approval["approved_roots"]):
        raise RealDataNotApproved(f"path outside approved roots: {p.name}")
    return p


def read_label_frame(path: str | os.PathLike) -> tuple[np.ndarray, int | None]:
    """EXIF 적용 프레임(= 라벨 프레임) RGB uint8 [H, W, 3] 과 저장된 EXIF Orientation 원값(없으면 None).

    회전은 Pillow `ImageOps.exif_transpose` 로 한 번만 적용한다(B `training/data.py` decode_rgb 와 같은 함수).
    """
    with Image.open(path) as im:
        orientation = im.getexif().get(EXIF_ORIENTATION)
        applied = ImageOps.exif_transpose(im)
        return np.asarray(applied.convert("RGB")), orientation


def _norm_orientation(o: int | None) -> int:
    return o if isinstance(o, int) and 1 <= o <= 8 else 1


def exif_applied_size(o: int | None, ws: int, hs: int) -> tuple[int, int]:
    """저장 크기 → 적용 프레임 크기(model_io v0.1 §2). 5~8 이면 가로 · 세로가 바뀌고, 1~8 밖은 항등."""
    return (hs, ws) if _norm_orientation(o) >= 5 else (ws, hs)


def exif_map(o: int | None, ws: int, hs: int, x: int, y: int) -> tuple[int, int]:
    """저장 프레임 화소 index → 적용 프레임 화소 index(v0.1 §2 표, Kotlin Orientation.map 과 같은 식)."""
    return {1: (x, y), 2: (ws - 1 - x, y), 3: (ws - 1 - x, hs - 1 - y), 4: (x, hs - 1 - y),
            5: (y, x), 6: (hs - 1 - y, x), 7: (hs - 1 - y, ws - 1 - x),
            8: (y, ws - 1 - x)}[_norm_orientation(o)]


def letterbox_nchw(rgb: np.ndarray, dst_h: int, dst_w: int) -> tuple[np.ndarray, nms.Letterbox]:
    """앱과 같은 letterbox(nms.letterbox_params, 빈 곳 114) → NCHW float32 [0, 1]."""
    src_h, src_w = rgb.shape[:2]
    lb = nms.letterbox_params(src_w, src_h, dst_w, dst_h)
    scaled = np.asarray(Image.fromarray(rgb).resize((lb.new_w, lb.new_h), Image.Resampling.BILINEAR))
    canvas = np.full((dst_h, dst_w, 3), PAD, np.uint8)
    canvas[lb.top: lb.top + lb.new_h, lb.left: lb.left + lb.new_w] = scaled
    return (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None], lb


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def select_files(d: Path, n: int, seed: int) -> dict:
    """폴더의 이미지 파일명(정렬) 에서 seed 고정 n 개 → {"files", "ids_sha256", "candidates"}. 같은 규칙을 앱 입력 ·
    대조 입력이 공유한다(파일명 목록은 저장소 · manifest 에 남기지 않고 해시만)."""
    names = sorted(p.name for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if n > len(names):
        raise ValueError(f"requested {n} images, only {len(names)} in {d.name}")
    rng = np.random.default_rng(seed)
    chosen = sorted(names[i] for i in rng.choice(len(names), size=n, replace=False))
    return {"files": [d / f for f in chosen], "candidates": len(names),
            "ids_sha256": hashlib.sha256("\n".join(chosen).encode("utf-8")).hexdigest()}


def load_inputs(paths: list[Path], hw: tuple[int, int]) -> np.ndarray:
    return np.concatenate([letterbox_nchw(read_label_frame(p)[0], *hw)[0] for p in paths])


def roundtrip_box(box_xywh: list[float], src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[float]:
    """라벨 프레임 COCO xywh → 축별 순방향(nms.letterbox_xyxy) → 입력 cx, cy, w, h → nms.postprocess_raw →
    라벨 프레임 xywh.

    앱 · 참조 후처리가 예측을 학습 · 평가와 같은 좌표계(EXIF 적용 프레임 픽셀) 로 되돌리는지 보는 시험용.
    """
    lb = nms.letterbox_params(src_w, src_h, dst_w, dst_h)
    x, y, w, h = box_xywh
    x0, y0, x1, y1 = nms.letterbox_xyxy(np.array([[x, y, x + w, y + h]]), lb, src_w, src_h)[0]
    raw = np.array([[(x0 + x1) / 2], [(y0 + y1) / 2], [x1 - x0], [y1 - y0], [0.9]], np.float64)
    det = nms.postprocess_raw(raw, conf=0.25, iou=0.7, max_det=1, src_w=src_w, src_h=src_h,
                              dst_w=dst_w, dst_h=dst_h)
    return det[0]["bbox_xywh"]


def golden_spec(path: str | os.PathLike = LOCAL_CONFIG) -> dict | None:
    """A 가 지정한 골든 프레임(로컬 설정 golden: {path, sha256, width, height, boxes_xywh}). 없으면 None."""
    try:
        appr = load_approval(path)
    except RealDataNotApproved:
        return None
    g = appr.get("golden")
    if not g:
        return None
    return {**g, "path": require_approved(g["path"], appr)}

"""INT8 보정 표본. train 범위만 허용한다.

- 공통 보류 평가셋 · 사일로 val/test 는 보정에 쓰지 않는다(docs/REPRODUCIBILITY.md 불변조건 2).
- from_image_dir(1102a): 승인된 로컬 경로(realdata.require_approved) 의 YOLO train 폴더에서 seed 고정 n 장.
  이미지는 읽기만 하고 남기지 않는다. descriptor 에는 파일명 목록 대신 해시만 둔다.
- from_manifest: 데이터 의 데이터 manifest 계약 소비는 아직 없다(거부).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from export import realdata, synth

TRAIN = "train"


class CalibrationLeakError(ValueError):
    """train 이 아닌 표본(또는 split 이 없는 표본) 이 보정 후보에 섞였다."""


class RealDataNotApproved(RuntimeError):
    """1단계에는 실데이터 보정 경로가 없다."""


@dataclass(frozen=True)
class CalibrationSet:
    data: np.ndarray  # NCHW float32 [0,1], 앱과 같은 전처리 뒤
    descriptor: dict


def synthetic(n: int, h: int, w: int, seed: int = 0, kind: str = "pattern") -> CalibrationSet:
    data = synth.make_inputs(kind, n=n, h=h, w=w, seed=seed)
    desc = {"source": "synthetic", "smoke_only": True, "kind": kind, "n": n, "seed": seed,
            "shape": list(data.shape),
            "data_sha256": hashlib.sha256(data.tobytes()).hexdigest()}
    return CalibrationSet(data, desc)


def check_train_only(records: Iterable[Mapping]) -> list[Mapping]:
    """모든 후보의 split 이 정확히 'train' 인지 확인한다. 하나라도 아니면 전체를 거부한다."""
    recs = list(records)
    bad = [r.get("id") for r in recs if r.get("split") != TRAIN]
    if bad:
        raise CalibrationLeakError(f"{len(bad)} non-train calibration candidates, e.g. {bad[:3]}")
    return recs


def select_ids(records: Iterable[Mapping], n: int, seed: int) -> dict:
    """train 후보에서 seed 고정으로 n 개 id 를 뽑는다. 목록과 sha256 을 돌려준다(이미지는 남기지 않는다)."""
    recs = check_train_only(records)
    ids = sorted(str(r["id"]) for r in recs)
    if n > len(ids):
        raise ValueError(f"requested {n} calibration samples, only {len(ids)} train candidates")
    rng = np.random.default_rng(seed)
    chosen = sorted(ids[i] for i in rng.choice(len(ids), size=n, replace=False))
    digest = hashlib.sha256("\n".join(chosen).encode("utf-8")).hexdigest()
    return {"ids": chosen, "ids_sha256": digest, "n": n, "seed": seed}


def from_image_dir(image_dir, n: int, seed: int, hw: tuple[int, int], approval: dict) -> CalibrationSet:
    """YOLO 폴더(<root>/<split>/images) 의 train 이미지에서 seed 고정 n 장 → 앱과 같은 letterbox 입력."""
    d = realdata.require_approved(image_dir, approval)
    split = d.parent.name if d.name == "images" else d.name
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    sel = select_ids([{"id": p.name, "split": split} for p in files], n=n, seed=seed)
    data = realdata.load_inputs([d / name for name in sel["ids"]], hw)
    desc = {"source": "image_dir", "smoke_only": False, "split": split, "n": n, "seed": seed,
            "candidates": len(files), "ids_sha256": sel["ids_sha256"], "shape": list(data.shape),
            "data_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
            "preprocess": "stored frame (no EXIF rotation), letterbox pad 114, PIL bilinear",
            "approval": approval["approval"]}
    return CalibrationSet(data, desc)


def from_manifest(*args, **kwargs) -> CalibrationSet:
    raise RealDataNotApproved(
        "real-data calibration is not available in phase 1 "
        "(needs A's manifest contract and approved data-root mechanism)")

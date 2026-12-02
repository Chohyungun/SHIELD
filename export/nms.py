"""참조 후처리: raw `[4+nc, A]`(input_pixels/normalized cx, cy, w, h + 점수) → 원본 픽셀 COCO xywh.

앱(Kotlin) 은 같은 규칙을 구현하고 `mobile/app/src/test/resources/nms_cases.json` 으로 일치를 확인한다.
규칙(기하는 model_io v0.1 §3 · §4 · 기하 골든 v0.1, NMS 는 ultralytics 와 같은 방향):
- letterbox: r = min(W/w, H/h), 새 크기 = max(1, round(n·r)), 왼쪽 · 위 패딩 = ⌊(W − new_w)/2⌋,
  ⌊(H − new_h)/2⌋(남는 1 px 은 오른쪽 · 아래). 반올림은 half-to-even(Python round = Kotlin Math.rint).
  w · h 는 EXIF 적용 프레임 크기(D19).
- 앵커마다 최고 점수 클래스 하나(같은 점수면 낮은 클래스 번호). 점수 ≥ conf 만 후보.
- 점수 내림차순(같으면 낮은 앵커 번호 먼저) 으로 클래스별 greedy NMS: 같은 클래스 · IoU > iou 면 억제.
  max_det 개에서 멈춘다. 계산은 float64(Kotlin Double).
- 역변환(축별): x = (x_in − left)·w/new_w, y = (y_in − top)·h/new_h, 원본 [0, w] × [0, h] 로 자르고
  폭 · 높이가 엄격히 양수인 상자만 남겨 COCO xywh(좌상단).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIXTURE_PATH = Path("mobile/app/src/test/resources/nms_cases.json")


@dataclass(frozen=True)
class Letterbox:
    r: float
    new_w: int
    new_h: int
    left: int
    top: int
    right: int
    bottom: int


def round_half_even(x: float) -> int:
    return round(x)


def letterbox_params(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Letterbox:
    if min(src_w, src_h, dst_w, dst_h) <= 0:
        raise ValueError(f"sizes {src_w}x{src_h} -> {dst_w}x{dst_h}")
    r = min(dst_w / src_w, dst_h / src_h)
    new_w, new_h = max(1, round_half_even(src_w * r)), max(1, round_half_even(src_h * r))
    left, top = (dst_w - new_w) // 2, (dst_h - new_h) // 2
    return Letterbox(r, new_w, new_h, left, top, dst_w - new_w - left, dst_h - new_h - top)


def unletterbox_xyxy(xyxy: np.ndarray, p: Letterbox, src_w: int, src_h: int) -> np.ndarray:
    """입력 xyxy → 원본 프레임 xyxy(축별 역변환 뒤 자르기). 연산 순서는 Kotlin Letterbox.toFrame 과 같다."""
    b = np.asarray(xyxy, np.float64).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - p.left) * src_w / p.new_w, 0.0, float(src_w))
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - p.top) * src_h / p.new_h, 0.0, float(src_h))
    return b


def letterbox_xyxy(xyxy: np.ndarray, p: Letterbox, src_w: int, src_h: int) -> np.ndarray:
    """순방향(원본 프레임 → 입력): x_in = x·new_w/w + left, y_in = y·new_h/h + top. 자르지 않는다(v0.1 §4)."""
    b = np.asarray(xyxy, np.float64).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * p.new_w / src_w + p.left
    b[:, [1, 3]] = b[:, [1, 3]] * p.new_h / src_h + p.top
    return b


def retained(xyxy) -> bool:
    """자른 뒤 유지 판정: 폭 · 높이 모두 엄격히 양수(v0.1 §4, Kotlin Postprocess.retained)."""
    return bool(xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def postprocess_raw(raw: np.ndarray, conf: float, iou: float, max_det: int, src_w: int,
                    src_h: int, dst_w: int, dst_h: int, coords: str = "input_pixels", *, class_agnostic: bool = False) -> list[dict]:
    if coords not in {"input_pixels", "normalized"}:
        raise ValueError(f"unsupported output coords: {coords}")
    out = np.asarray(raw, np.float64)
    if out.ndim == 3:
        out = out[0]
    if coords == "normalized":
        out = out.copy()
        out[:4] *= np.asarray([dst_w, dst_h, dst_w, dst_h])[:, None]
    scores = out[4:]
    cls = scores.argmax(0)
    best = scores[cls, np.arange(scores.shape[1])]
    cand = sorted(np.nonzero(best >= conf)[0].tolist(), key=lambda i: (-best[i], i))
    cx, cy, w, h = out[0], out[1], out[2], out[3]
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    kept: list[int] = []
    for i in cand:
        if any((class_agnostic or cls[j] == cls[i]) and _iou(xyxy[i], xyxy[j]) > iou for j in kept):
            continue
        kept.append(i)
        if len(kept) == max_det:
            break
    if not kept:
        return []
    p = letterbox_params(src_w, src_h, dst_w, dst_h)
    orig = unletterbox_xyxy(xyxy[kept], p, src_w, src_h)
    return [{"anchor_index": int(i), "class_index": int(cls[i]), "score": float(best[i]),
             "bbox_xywh": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
            for i, b in zip(kept, orig) if retained(b)]


def _case(name: str, raw: np.ndarray, **params) -> dict:
    raw = np.asarray(raw, np.float32)
    return {"name": name, "params": params, "raw": raw.astype(np.float64).tolist(),
            "expected": postprocess_raw(raw, **params)}


def _raw(boxes, scores) -> np.ndarray:
    return np.concatenate([np.asarray(boxes, np.float32).T, np.asarray(scores, np.float32).T], 0)


def build_fixture() -> dict:
    sq = {"src_w": 100, "src_h": 100, "dst_w": 100, "dst_h": 100}
    cases = [
        _case("class_wise", _raw([(50, 50, 20, 20), (51, 50, 20, 20), (50, 50, 20, 20)],
                                 [[0.9, 0.0], [0.8, 0.0], [0.0, 0.7]]),
              conf=0.25, iou=0.7, max_det=100, **sq),
        _case("conf_inclusive_iou_exclusive", _raw([(5, 5, 10, 10), (5, 2.5, 10, 5)],
                                                   [[0.5], [0.25]]),
              conf=0.25, iou=0.5, max_det=10, src_w=10, src_h=10, dst_w=10, dst_h=10),
        _case("ties_and_max_det", _raw([(10, 10, 4, 4), (30, 30, 4, 4), (50, 50, 4, 4)],
                                       [[0.6], [0.6], [0.6]]),
              conf=0.1, iou=0.7, max_det=2, src_w=64, src_h=64, dst_w=64, dst_h=64),
        _case("wide_source_clip", _raw([(320.0, 186.0, 64.0, 40.0), (100.0, 400.0, 30.0, 30.0)],
                                       [[0.9, 0.1], [0.2, 0.3]]),
              conf=0.25, iou=0.7, max_det=10, src_w=4032, src_h=1816, dst_w=640, dst_h=640),
        _case("empty", _raw([(10, 10, 4, 4)], [[0.1]]),
              conf=0.25, iou=0.7, max_det=10, **sq),
        _case("normalized_square", _raw([(0.5, 0.5, 0.125, 0.25)], [[0.9]]),
              conf=0.25, iou=0.7, max_det=10, src_w=640, src_h=640,
              dst_w=640, dst_h=640, coords="normalized"),
        _case("normalized_rectangular", _raw([(0.5, 0.5, 0.125, 0.25)], [[0.9]]),
              conf=0.25, iou=0.7, max_det=10, src_w=1280, src_h=576,
              dst_w=640, dst_h=288, coords="normalized"),
        _case("padding_and_touching_edge", _raw([(10, 10, 20, 20), (320, 166, 32, 20),
                                               (320, 181, 32, 20)], [[0.9], [0.8], [0.7]]),
              conf=0.25, iou=0.7, max_det=10, src_w=4032, src_h=1816,
              dst_w=640, dst_h=640),
    ]
    for k, (dst_w, dst_h) in enumerate([(640, 640), (640, 288), (320, 320)]):
        rng = np.random.default_rng(100 + k)
        a, nc = 60, 3
        cxcy = rng.uniform(0, [dst_w, dst_h], (a, 2))
        wh = rng.uniform(4, 120, (a, 2))
        sc = rng.random((a, nc)) ** 3  # 대부분 낮고 일부만 높게
        cases.append(_case(f"random_{k}", _raw(np.concatenate([cxcy, wh], 1), sc),
                           conf=0.3, iou=0.5, max_det=20, src_w=4032, src_h=1816,
                           dst_w=dst_w, dst_h=dst_h))
    return {"fixture_version": 1, "generator": "export/nms.py build_fixture",
            "rules": __doc__.strip().splitlines()[2:], "cases": cases}


def write_fixture(path: Path = FIXTURE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_fixture(), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m export.nms")
    ap.add_argument("--write-fixture", action="store_true")
    if ap.parse_args().write_fixture:
        write_fixture()
        print(FIXTURE_PATH)

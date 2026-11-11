"""레터박스 전처리와 좌표 역변환(모델 입출력 계약 nova508.model_io/v0 §7-1).

r = min(W/w, H/h), 새 크기 = (round(w·r), round(h·r)), 패딩 = floor((W−new_w)/2) · floor((H−new_h)/2),
값 114, 쌍선형 보간. 좌표 변환은 축별 실제 배율 new_w/w · new_h/h 를 쓴다(반올림 오차 없이 왕복).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass(frozen=True)
class Letterbox:
    w: int
    h: int
    in_w: int
    in_h: int
    r: float
    new_w: int
    new_h: int
    pad_x: int
    pad_y: int

    @property
    def sx(self) -> float:
        return self.new_w / self.w

    @property
    def sy(self) -> float:
        return self.new_h / self.h

    def as_dict(self) -> dict:
        return {"r": self.r, "new_wh": [self.new_w, self.new_h], "pad_xy": [self.pad_x, self.pad_y]}


def letterbox_params(w: int, h: int, in_w: int, in_h: int) -> Letterbox:
    r = min(in_w / w, in_h / h)
    new_w, new_h = max(1, round(w * r)), max(1, round(h * r))
    return Letterbox(w, h, in_w, in_h, r, new_w, new_h, (in_w - new_w) // 2, (in_h - new_h) // 2)


def apply_letterbox(img: np.ndarray, lb: Letterbox) -> np.ndarray:
    if img.shape[:2] != (lb.h, lb.w):
        raise ValueError(f"이미지 크기 {img.shape[:2]} 가 레터박스 기준 {(lb.h, lb.w)} 와 다르다")
    resized = cv2.resize(img, (lb.new_w, lb.new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((lb.in_h, lb.in_w, 3), PAD_VALUE, dtype=np.uint8)
    canvas[lb.pad_y : lb.pad_y + lb.new_h, lb.pad_x : lb.pad_x + lb.new_w] = resized
    return canvas


def boxes_to_input(boxes_xyxy: np.ndarray, lb: Letterbox) -> np.ndarray:
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * lb.sx + lb.pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * lb.sy + lb.pad_y
    return b


def boxes_to_original(boxes_xyxy: np.ndarray, lb: Letterbox) -> np.ndarray:
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - lb.pad_x) / lb.sx, 0, lb.w)
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - lb.pad_y) / lb.sy, 0, lb.h)
    return b

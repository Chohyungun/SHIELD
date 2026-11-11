"""seed 고정 합성 입력(NCHW float32, [0,1]). 수치 동등성 · 변환 smoke 전용 — 정확도 입증에 쓰지 않는다."""

from __future__ import annotations

import numpy as np

KINDS = ("noise", "pattern", "edge")
EDGE_VALUES = (0.0, 1.0, 114.0 / 255.0)


def _pattern(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty((3, h, w), np.float32)
    img[0] = xx / max(w - 1, 1)  # 가로 그라디언트
    img[1] = (yy / max(h - 1, 1)) ** 2  # 세로 그라디언트(비선형 — 뒤집으면 달라진다)
    period = int(rng.integers(4, 9))
    img[2] = ((xx // period + yy // (period + 1)) % 2) * 0.8
    for _ in range(int(rng.integers(3, 7))):  # 크기 · 색이 다른 사각형
        x0, y0 = int(rng.integers(0, w - 4)), int(rng.integers(0, h - 4))
        x1, y1 = x0 + int(rng.integers(2, max(3, w // 3))), y0 + int(rng.integers(2, max(3, h // 3)))
        img[:, y0:y1, x0:x1] = rng.random(3, dtype=np.float32)[:, None, None]
    for _ in range(int(rng.integers(1, 4))):  # 원
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(2, max(3, min(h, w) / 4))
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img[:, mask] = rng.random(3, dtype=np.float32)[:, None]
    marker = np.array([1.0, 0.0, 0.5], np.float32)[:, None, None]
    img[:, : max(1, h // 8), : max(1, w // 8)] = marker  # 좌상단 표지(뒤집기 · 전치 구별용)
    return np.clip(img, 0.0, 1.0)


def make_inputs(kind: str, n: int, h: int, w: int, seed: int = 0) -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    rng = np.random.default_rng([seed, KINDS.index(kind), h, w])
    if kind == "noise":
        out = rng.random((n, 3, h, w), dtype=np.float32)
    elif kind == "pattern":
        out = np.stack([_pattern(rng, h, w) for _ in range(n)])
    else:
        out = np.stack([np.full((3, h, w), EDGE_VALUES[i % len(EDGE_VALUES)], np.float32)
                        for i in range(n)])
    return np.ascontiguousarray(out, dtype=np.float32)

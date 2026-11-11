"""FedAvg 참조 구현과 통신량 계산(구현 규약).

w = Σ_k (n_k / Σ_j n_j) · w_k, n_k = 사일로 k 의 원 학습 이미지 수. 입력 순서대로 float64 로 누적하고
float32 로 돌려준다 — 호출자가 partition-id 순으로 넘기면 합산 순서가 고정된다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
from flwr.app import ArrayRecord


def is_integer_at_least(value: object, minimum: int) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def fedavg(
    states: Sequence[Mapping[str, np.ndarray]], weights: Sequence[int]
) -> dict[str, np.ndarray]:
    if not states or len(states) != len(weights):
        raise ValueError("state 와 가중치 수가 맞지 않거나 비어 있다")
    if any(not is_integer_at_least(weight, 1) for weight in weights):
        raise ValueError("가중치 n_k 는 양의 정수여야 한다")
    first = states[0]
    for st in states[1:]:
        if list(st) != list(first):
            raise ValueError("클라이언트 state 의 키가 다르다")
        for k, v in st.items():
            if v.shape != first[k].shape or v.dtype != first[k].dtype:
                raise ValueError(f"shape · dtype 불일치: {k}")
    total = float(sum(weights))
    out = {}
    for k, ref in first.items():
        acc = np.zeros(ref.shape, dtype=np.float64)
        for st, w in zip(states, weights, strict=True):
            acc += st[k].astype(np.float64) * (w / total)
        out[k] = acc.astype(np.float32)
    return out


def nbytes_calc(state: Mapping[str, np.ndarray]) -> int:
    """배열 원소 바이트 합(계산값)."""
    return int(sum(v.nbytes for v in state.values()))


def serialized_nbytes(record: ArrayRecord) -> int:
    """Flower 직렬화 크기(Array.data 길이 합 — npy 헤더 포함)."""
    return int(sum(len(a.data) for a in record.values()))

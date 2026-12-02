"""시드 유도와 결정성 설정.

난수 흐름은 (base seed, stream, 전역 epoch, …) 에서 유도한다. 그래서 재개 때 RNG 상태를
저장하지 않아도 epoch 경계에서 같은 순서 · 같은 증강이 나온다. 그래도 전역 RNG(python · numpy · torch ·
CUDA)를 체크포인트에 남긴다. 별도 시드를 쓰지 않는 난수 연산도 재개할 수 있도록 상태를 복원한다.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def _key_int(key: int | str) -> int:
    if isinstance(key, bool):
        raise TypeError("bool 은 시드 키로 쓰지 않는다")
    if isinstance(key, int):
        if key < 0:
            raise ValueError("시드 키는 0 이상")
        return key
    return int.from_bytes(hashlib.sha256(str(key).encode("utf-8")).digest()[:8], "big")


def derive_seed(base: int, *keys: int | str) -> int:
    ss = np.random.SeedSequence([_key_int(base), *(_key_int(k) for k in keys)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def configure_determinism(enabled: bool) -> bool:
    """결정적 알고리즘 설정을 바꾸고 이전 값을 돌려준다(시험에서 복원용)."""
    prev = torch.are_deterministic_algorithms_enabled()
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(enabled, warn_only=True)
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled
    return prev


def capture_rng() -> dict:
    """weights_only 로 다시 읽을 수 있는 꼴(텐서 · 정수 · 튜플)로 전역 RNG 상태를 담는다."""
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "kind": kind,
            "keys": torch.from_numpy(keys.astype(np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state(
        (
            n["kind"],
            n["keys"].numpy().astype(np.uint32),
            n["pos"],
            n["has_gauss"],
            n["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])

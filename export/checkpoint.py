"""학습된 ultralytics 체크포인트(.pt) 를 export 꼴로 적재한다(1102a: 모듈 중간 과제 모델).

- sha256 을 먼저 대조하고, 다르면 열지 않는다(pickle 적재 전 확인).
- ultralytics 저장 꼴: {"model": half 모델, "ema": None, ...} 또는 ema 에 모델. float 로 올린 뒤
  standin.export_form 과 같은 순서(fuse → eval → head.export) 로 둔다.
- 출력 [1, 4+nc, A] raw. normalize_coords=True 면 좌표 0–1(INT8 점수 보존, 스펙 §2-7 3).
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from export import env, realdata, standin


class CheckpointMismatch(ValueError):
    """체크포인트 sha256 이 기록과 다르다."""


def load_ultralytics(path: str | os.PathLike, expected_sha256: str, nc: int,
                     normalize_coords: bool = False, imgsz: Sequence[int] | None = None):
    actual = realdata.sha256_file(path)
    if actual != expected_sha256:
        raise CheckpointMismatch(f"checkpoint sha256 {actual[:12]}… != expected {expected_sha256[:12]}…")
    env.apply_offline_env()
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float()
    head = model.model[-1]
    if head.nc != nc:
        raise ValueError(f"checkpoint nc={head.nc}, config nc={nc}")
    return standin.export_form(model, normalize_coords=normalize_coords, imgsz=imgsz)

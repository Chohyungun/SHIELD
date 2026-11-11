"""Flower 없이 같은 클라이언트 함수 · 같은 집계로 FedAvg 를 순서대로 돌리는 참조 루프(시험 대조용).

Flower 경로(파티션 대응 · 라운드 오프셋 · epoch 범위 · n_k 가중) 가 이 단순 루프와 같은 전역 모델을 내는지 본다.
"""

from __future__ import annotations

import numpy as np

from fl.aggregate import fedavg
from fl.client_app import ClientEnv, client_train
from training.model import build_model, float_state, load_state_file


def reference_fedavg(
    spec: dict, init_path: str, init_sha256: str, rounds: int
) -> dict[str, np.ndarray]:
    env = ClientEnv(spec)
    cfg = env.get().cfg
    model = build_model(
        cfg.model.arch, cfg.model.nc, cfg.loss, cfg.budget.local_epochs * cfg.budget.rounds
    )
    model.load_state_dict(load_state_file(init_path, init_sha256), strict=True)
    state = float_state(model)
    for r in range(1, rounds + 1):
        outs = [
            client_train(env, pid, r, state, init_path, init_sha256)
            for pid in range(len(cfg.data.silos))
        ]
        state = fedavg([o[0] for o in outs], [o[1]["num-examples"] for o in outs])
    return state

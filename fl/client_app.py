"""Flower ClientApp — 사일로 k 의 지역 학습 · 평가(구현 규약).

partition-id k → cfg.data.silos[k]. 앱은 팩토리로 만들고 클로저에는 경로 문자열만 담는다(데이터 객체를
Ray 로 피클하지 않는다). 지역 학습은 Local · Pooled 와 같은 엔진 · 같은 난수 흐름(stream = 사일로 이름,
epoch = 전역 epoch)이라 Local_k 와 FedAvg 클라이언트 k 가 같은 순서 · 같은 증강을 본다.
optimizer 는 라운드마다 새로 만든다(표준 FedAvg, §3-2).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from training.checkpoint import COUNTERS_SCHEMA
from training.config import TrainConfig, load_config
from training.data import (
    DetectionDataset,
    SubsetIndex,
    load_index,
    make_loader,
    n_train_images,
    select,
)
from training.device import PeakMemory, resolve_device
from training.engine import Counters, build_optimizer, train_epochs
from training.evaluate import evaluate_items
from training.model import build_model, float_state, load_float_state, load_state_file
from training.paths import check_data_source


@dataclass
class _Loaded:
    cfg: TrainConfig
    root: Path
    index: SubsetIndex
    device: torch.device
    init: dict = field(default_factory=dict)


class ClientEnv:
    """프로세스(Ray actor) 안에서 한 번만 설정 · 인덱스를 읽는다."""

    def __init__(self, spec: dict):
        self.spec = spec
        self._loaded: _Loaded | None = None

    def get(self) -> _Loaded:
        if self._loaded is None:
            cfg = load_config(self.spec["configs"], self.spec["overrides"])
            root = Path(self.spec["data_root"])
            approval = self.spec.get("approval")
            check_data_source(root, Path(approval) if approval else None)
            self._loaded = _Loaded(
                cfg,
                root,
                load_index(root, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude),
                resolve_device(cfg.runtime.device),
            )
        return self._loaded

    def model_from(self, global_state: dict[str, np.ndarray], init_path: str, init_sha256: str):
        env = self.get()
        if init_sha256 not in env.init:
            env.init[init_sha256] = load_state_file(Path(init_path), init_sha256)
        cfg = env.cfg
        model = build_model(
            cfg.model.arch, cfg.model.nc, cfg.loss, cfg.budget.local_epochs * cfg.budget.rounds
        )
        model.load_state_dict(env.init[init_sha256], strict=True)  # 정수 버퍼(전송 안 함)는 init 값
        load_float_state(model, global_state)
        return model.to(env.device)


def _debug_hooks(spec: dict, pid: int, r: int) -> None:
    """시험 전용 주입(실패 · 지연). 운영 진입점(CLI)은 debug 를 넘기지 않는다."""
    debug = spec.get("debug") or {}
    if debug.get("fail_partition") == pid and debug.get("fail_round") == r:
        raise RuntimeError(f"debug: partition {pid} round {r} 주입 실패")
    if debug.get("client_delay_s"):
        time.sleep(float(debug["client_delay_s"]))


def client_train(
    env: ClientEnv,
    pid: int,
    r: int,
    global_state: dict[str, np.ndarray],
    init_path: str,
    init_sha256: str,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    loaded = env.get()
    cfg = loaded.cfg
    silo = cfg.data.silos[pid]
    _debug_hooks(env.spec, pid, r)
    E, R, B = cfg.budget.local_epochs, cfg.budget.rounds, cfg.budget.batch_size
    ds = DetectionDataset(
        loaded.root, select(loaded.index, "train", (silo,)), cfg.model.imgsz, cfg.augment
    )
    model = env.model_from(global_state, init_path, init_sha256)
    optimizer = build_optimizer(model, cfg.optim)
    counters, memory = Counters(), PeakMemory(loaded.device)
    t_start = time.time()
    train_epochs(
        model,
        loader_for_epoch=lambda e: make_loader(
            ds,
            B,
            seed=cfg.seed,
            stream=silo,
            epoch=e,
            shuffle=True,
            num_workers=cfg.runtime.num_workers,
        ),
        epochs=range((r - 1) * E, r * E),
        optimizer=optimizer,
        optim_cfg=cfg.optim,
        total_epochs=E * R,
        device=loaded.device,
        counters=counters,
        memory=memory,
        nan_patience=cfg.runtime.nan_patience,
    )
    mem = memory.as_dict()
    metrics = {
        "num-examples": n_train_images(loaded.index, silo),
        "partition-id": pid,
        "samples-processed": counters.samples_processed,
        "samples-updated": counters.samples_updated,
        "optimizer-steps": counters.optimizer_steps,
        "skipped-steps": counters.skipped_nonfinite_steps,
        "train-seconds": counters.train_seconds,
        "train-start": t_start,
        "train-end": time.time(),
        "host-rss-peak": mem["host_rss_peak_bytes"],
        "host-rss-increase": mem["host_rss_increase_bytes"],
        "device-allocated-peak": mem["device_allocated_peak_bytes"] or 0,
    }
    details = {
        "counter-schema": COUNTERS_SCHEMA,
        "silo": silo,
        "loss-json": json.dumps(counters.as_dict()["loss_means"]),
        "memory-json": json.dumps(mem),
    }
    return float_state(model), metrics, details


def client_evaluate(
    env: ClientEnv, pid: int, global_state: dict[str, np.ndarray], init_path: str, init_sha256: str
) -> tuple[dict, dict]:
    loaded = env.get()
    cfg = loaded.cfg
    silo = cfg.data.silos[pid]
    items = select(loaded.index, "val", (silo,))
    model = env.model_from(global_state, init_path, init_sha256)
    m, _ = evaluate_items(
        model,
        items,
        root=loaded.root,
        imgsz=cfg.model.imgsz,
        eval_cfg=cfg.eval,
        device=loaded.device,
        batch_size=cfg.budget.batch_size,
        nc=cfg.model.nc,
    )
    return {"num-examples": len(items), "partition-id": pid}, {
        "silo": silo,
        "metrics-json": json.dumps(m),
    }


def _state(record: ArrayRecord) -> dict[str, np.ndarray]:
    return {k: a.numpy() for k, a in record.items()}


def make_client_app(spec: dict) -> ClientApp:
    app = ClientApp()
    env = ClientEnv(spec)

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        pid = int(context.node_config["partition-id"])
        c = msg.content["config"]
        r = int(c["round-offset"]) + int(c["server-round"])
        state, metrics, details = client_train(
            env, pid, r, _state(msg.content["arrays"]), str(c["init-path"]), str(c["init-sha256"])
        )
        content = RecordDict(
            {
                "arrays": ArrayRecord({k: Array(v) for k, v in state.items()}),
                "metrics": MetricRecord(metrics),
                "details": ConfigRecord(details),
            }
        )
        return Message(content=content, reply_to=msg)

    @app.evaluate()
    def evaluate(msg: Message, context: Context) -> Message:
        pid = int(context.node_config["partition-id"])
        c = msg.content["config"]
        metrics, details = client_evaluate(
            env, pid, _state(msg.content["arrays"]), str(c["init-path"]), str(c["init-sha256"])
        )
        return Message(
            content=RecordDict(
                {"metrics": MetricRecord(metrics), "details": ConfigRecord(details)}
            ),
            reply_to=msg,
        )

    return app

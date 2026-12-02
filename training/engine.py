"""모델의 `loss`를 사용하는 학습 루프.

LR 은 전역 epoch 진행도 t 의 함수다 — 같은 t 에서 Local · Pooled · FedAvg 가 같은 LR 을 쓴다.
비유한 손실 · 기울기 step 은 건너뛰고 세며, 연속 nan_patience 회면 SafetyAbort(안전 중단, 별도 기록).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch
from torch import nn

from training.config import OptimCfg
from training.device import PeakMemory, synchronize
from training.model import set_loss_epoch


class SafetyAbort(RuntimeError):
    pass


@dataclass
class Counters:
    samples_processed: int = 0
    samples_updated: int = 0
    optimizer_steps: int = 0
    skipped_nonfinite_steps: int = 0
    train_seconds: float = 0.0
    loss_sums: dict[str, float] = field(default_factory=dict)
    loss_batches: int = 0

    def add_loss(self, items: dict[str, torch.Tensor]) -> None:
        for k, v in items.items():
            self.loss_sums[k] = self.loss_sums.get(k, 0.0) + float(v)
        self.loss_batches += 1

    def as_dict(self) -> dict:
        means = (
            {k: v / self.loss_batches for k, v in self.loss_sums.items()}
            if self.loss_batches
            else {}
        )
        return {
            "samples_processed": self.samples_processed,
            "samples_updated": self.samples_updated,
            "optimizer_steps": self.optimizer_steps,
            "skipped_nonfinite_steps": self.skipped_nonfinite_steps,
            "train_seconds": self.train_seconds,
            "loss_means": means,
        }


def lr_at(t: float, cfg: OptimCfg, total_epochs: int) -> float:
    """cosine(t/T) 에 선형 warmup 배율을 곱한다. t = 전역 epoch 진행도(0 ≤ t ≤ T)."""
    frac = min(max(t / total_epochs, 0.0), 1.0)
    lr = cfg.lr0 * (cfg.lrf + (1 - cfg.lrf) * 0.5 * (1 + math.cos(math.pi * frac)))
    if cfg.warmup_epochs > 0 and t < cfg.warmup_epochs:
        ws = cfg.warmup_start_factor
        lr *= ws + (1 - ws) * t / cfg.warmup_epochs
    return lr


def build_optimizer(model: nn.Module, cfg: OptimCfg) -> torch.optim.SGD:
    """ultralytics 와 같은 3 묶음: 가중치(decay) · 정규화 가중치(no decay) · bias(no decay)."""
    norm_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k and isinstance(v, type))
    decay, norm, bias = [], [], []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if name == "bias":
                bias.append(p)
            elif isinstance(module, norm_types):
                norm.append(p)
            else:
                decay.append(p)
    opt = torch.optim.SGD(
        bias, lr=cfg.lr0, momentum=cfg.momentum, nesterov=cfg.nesterov, weight_decay=0.0
    )
    opt.add_param_group({"params": decay, "weight_decay": cfg.weight_decay})
    opt.add_param_group({"params": norm, "weight_decay": 0.0})
    return opt


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


def _loss_batch(batch: dict, device: torch.device) -> dict:
    return {
        "img": batch["img"].to(device).float() / 255.0,
        "cls": batch["cls"].to(device),
        "bboxes": batch["bboxes"].to(device),
        "batch_idx": batch["batch_idx"].to(device),
    }


def _fp32_predictions(predictions):
    if isinstance(predictions, torch.Tensor) and predictions.is_floating_point():
        return predictions.float()
    if isinstance(predictions, dict):
        return {key: _fp32_predictions(value) for key, value in predictions.items()}
    if isinstance(predictions, list):
        return [_fp32_predictions(value) for value in predictions]
    if isinstance(predictions, tuple):
        return tuple(_fp32_predictions(value) for value in predictions)
    return predictions


def train_epochs(
    model: nn.Module,
    *,
    loader_for_epoch: Callable[[int], Iterable],
    epochs: Iterable[int],
    optimizer: torch.optim.Optimizer,
    optim_cfg: OptimCfg,
    total_epochs: int,
    device: torch.device,
    counters: Counters,
    memory: PeakMemory,
    nan_patience: int = 3,
    on_epoch: Callable[[int, float], None] | None = None,
    precision: str = "fp32",
    scaler=None,
    stop_on_nonfinite_loss: bool = False,
) -> None:
    """전역 epoch 번호들(epochs)을 차례로 돈다. 모델은 이미 device 위에 있어야 한다.

    혼합 정밀도에서는 순전파만 낮은 정밀도로 하고 손실은 FP32 로 계산한다.
    """
    dtypes = {"fp32": None, "amp_bf16": torch.bfloat16, "amp_fp16": torch.float16}
    if precision not in dtypes or (precision == "amp_fp16") != (scaler is not None):
        raise ValueError("FP16 autocast requires a scaler and other modes do not use one")
    dtype = dtypes[precision]
    model.train()
    t0 = time.perf_counter()
    consecutive = 0
    try:
        for epoch in epochs:
            t_epoch = time.perf_counter() if on_epoch is not None else None
            set_loss_epoch(model, epoch, total_epochs)
            loader = loader_for_epoch(epoch)
            nb = len(loader)
            for i, batch in enumerate(loader):
                _set_lr(optimizer, lr_at(epoch + i / nb, optim_cfg, total_epochs))
                prepared = _loss_batch(batch, device)
                if dtype:
                    with torch.autocast(device.type, dtype=dtype):
                        predictions = model(prepared["img"])
                    with torch.autocast(device.type, enabled=False):
                        loss, items = model.loss(prepared, preds=_fp32_predictions(predictions))
                    del predictions
                else:
                    loss, items = model.loss(prepared)
                loss = loss.sum()
                optimizer.zero_grad(set_to_none=True)
                loss_finite = finite = bool(torch.isfinite(loss))
                if finite:
                    if scaler is None:
                        loss.backward()
                    else:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    counters.samples_processed += int(batch["img"].shape[0])
                    norm = nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=optim_cfg.grad_clip
                    )
                    finite = bool(torch.isfinite(norm))
                if not finite:
                    optimizer.zero_grad(set_to_none=True)
                    counters.skipped_nonfinite_steps += 1
                    consecutive += 1
                    if not loss_finite and stop_on_nonfinite_loss:
                        raise SafetyAbort(
                            f"Non-finite {precision} loss (epoch {epoch + 1}, batch {i + 1})"
                        )
                    if scaler is not None and loss_finite:
                        scaler.update()
                    if consecutive >= nan_patience:
                        raise SafetyAbort(
                            f"비유한 손실 · 기울기 {consecutive} 회 연속(epoch {epoch}, batch {i})"
                        )
                    continue
                if scaler is None:
                    optimizer.step()
                else:
                    scaler.step(optimizer)
                    scaler.update()
                consecutive = 0
                counters.optimizer_steps += 1
                counters.samples_updated += int(batch["img"].shape[0])
                counters.add_loss(items)
                memory.sample()
            if on_epoch is not None:
                synchronize(device)
                on_epoch(epoch + 1, time.perf_counter() - t_epoch)
    finally:
        synchronize(device)
        counters.train_seconds += time.perf_counter() - t0

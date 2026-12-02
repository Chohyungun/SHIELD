import math

import pytest
import torch

from training.config import AugmentCfg, LossCfg, OptimCfg
from training.data import DetectionDataset, load_index, make_loader, select
from training.device import PeakMemory, resolve_device
from training.engine import Counters, SafetyAbort, build_optimizer, lr_at, train_epochs
from training.model import build_model


def _loader_factory(imported, silos=("s1",), batch=4):
    idx = load_index(imported.root, "noniid")
    ds = DetectionDataset(imported.root, select(idx, "train", silos), (64, 64), AugmentCfg())
    return ds, lambda e: make_loader(ds, batch, seed=0, stream="s1", epoch=e, shuffle=True)


def _run(imported, device="cpu", epochs=range(1), total=1, model=None, batch=4):
    torch.manual_seed(0)
    model = model or build_model("yolo11n", 8, LossCfg(), total_epochs=total)
    dev = resolve_device(device)
    model.to(dev)
    ds, factory = _loader_factory(imported, batch=batch)
    opt = build_optimizer(model, OptimCfg())
    counters, mem = Counters(), PeakMemory(dev)
    train_epochs(
        model,
        loader_for_epoch=factory,
        epochs=epochs,
        optimizer=opt,
        optim_cfg=OptimCfg(),
        total_epochs=total,
        device=dev,
        counters=counters,
        memory=mem,
    )
    return model, ds, counters, mem


def test_lr_schedule_shape():
    cfg = OptimCfg(lr0=0.01, lrf=0.01, warmup_epochs=1.0, warmup_start_factor=0.1)
    assert lr_at(0.0, cfg, 10) == pytest.approx(0.01 * 0.1)
    assert lr_at(1.0, cfg, 10) == pytest.approx(
        0.01 * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 0.1)))
    )
    assert lr_at(10.0, cfg, 10) == pytest.approx(0.01 * 0.01)
    after = [lr_at(t, cfg, 10) for t in (1, 3, 5, 7, 9)]
    assert after == sorted(after, reverse=True)


def test_optimizer_groups_decay_only_weights():
    m = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    opt = build_optimizer(m, OptimCfg(weight_decay=5e-4))
    decays = sorted(g["weight_decay"] for g in opt.param_groups)
    assert decays == [0.0, 0.0, 5e-4]
    n_params = sum(len(g["params"]) for g in opt.param_groups)
    assert n_params == len(list(m.parameters()))


def test_one_epoch_counts_samples_and_steps(imported_subset, no_network):
    torch.manual_seed(0)  # _run 과 같은 초기 가중치
    before = {k: v.clone() for k, v in build_model("yolo11n", 8, LossCfg(), 1).state_dict().items()}
    model, ds, counters, mem = _run(imported_subset)
    n = len(ds)
    assert counters.samples_processed == n
    assert counters.samples_updated == n
    assert counters.optimizer_steps == math.ceil(n / 4)
    assert counters.skipped_nonfinite_steps == 0
    assert counters.train_seconds > 0
    assert mem.as_dict()["host_rss_peak_bytes"] > 0
    changed = any(
        not torch.equal(before[k], v)
        for k, v in model.state_dict().items()
        if v.is_floating_point()
    )
    assert changed


def test_two_epochs_are_cpu_deterministic(imported_subset):
    m1, _, c1, _ = _run(imported_subset, epochs=range(2), total=2)
    m2, _, c2, _ = _run(imported_subset, epochs=range(2), total=2)
    assert c1.optimizer_steps == c2.optimizer_steps
    for (k, a), b in zip(m1.state_dict().items(), m2.state_dict().values()):
        assert torch.equal(a, b), k


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS 없음")
def test_mps_two_steps(imported_subset):
    _, ds, counters, mem = _run(imported_subset, device="mps", batch=8)
    assert counters.optimizer_steps == math.ceil(len(ds) / 8)
    assert counters.skipped_nonfinite_steps == 0
    assert mem.as_dict()["device_allocated_peak_bytes"] > 0


def test_nonfinite_loss_aborts_after_patience(imported_subset, monkeypatch):
    model = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def nan_loss(batch, preds=None):
        return torch.full((3,), float("nan"), requires_grad=True), torch.zeros(3)

    monkeypatch.setattr(model, "loss", nan_loss)
    _, factory = _loader_factory(imported_subset, batch=1)
    counters = Counters()
    with pytest.raises(SafetyAbort):
        train_epochs(
            model,
            loader_for_epoch=factory,
            epochs=range(1),
            optimizer=build_optimizer(model, OptimCfg()),
            optim_cfg=OptimCfg(),
            total_epochs=1,
            device=torch.device("cpu"),
            counters=counters,
            memory=PeakMemory(torch.device("cpu")),
            nan_patience=3,
        )
    assert counters.skipped_nonfinite_steps == 3 and counters.optimizer_steps == 0
    assert counters.samples_processed == counters.samples_updated == 0
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v)


def test_nonfinite_gradient_counts_backward_and_partial_batch(imported_subset):
    model = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    backward_calls = []

    def inject_first_nonfinite_gradient(gradient):
        backward_calls.append(1)
        return gradient * float("inf") if len(backward_calls) == 1 else gradient

    hook = next(model.parameters()).register_hook(inject_first_nonfinite_gradient)
    try:
        _, dataset, counters, _ = _run(imported_subset, model=model, batch=3)
    finally:
        hook.remove()
    assert len(dataset) == 8
    assert len(backward_calls) == 3
    assert counters.samples_processed == 8
    assert counters.samples_updated == 5
    assert counters.optimizer_steps == 2
    assert counters.skipped_nonfinite_steps == 1
    assert counters.as_dict()["samples_updated"] == 5


def test_no_download_during_build_and_train(imported_subset, no_network, monkeypatch):
    import ultralytics.utils.downloads as dl
    from ultralytics.utils import WEIGHTS_DIR

    def forbidden(*a, **k):
        raise AssertionError("자동 다운로드 호출")

    for name in ("attempt_download_asset", "safe_download", "download"):
        monkeypatch.setattr(dl, name, forbidden)
    before = set(WEIGHTS_DIR.iterdir()) if WEIGHTS_DIR.exists() else set()
    _run(imported_subset)
    after = set(WEIGHTS_DIR.iterdir()) if WEIGHTS_DIR.exists() else set()
    assert after == before


def test_yolo26_one_epoch_runs(imported_subset):
    torch.manual_seed(0)
    model = build_model("yolo26n", 8, LossCfg(), total_epochs=1)
    _, ds, counters, _ = _run(imported_subset, model=model)
    assert counters.optimizer_steps == math.ceil(len(ds) / 4)
    assert counters.as_dict()["loss_means"]


class _PrecisionProbe(torch.nn.Module):
    def __init__(self, bad=False):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.bad = bad
        self.observed = []
        self.criterion = []

    def forward(self, img):
        result = self.linear(img.reshape(-1, 1))
        self.observed.append(result.dtype)
        return result

    def loss(self, batch, preds=None):
        result = self(batch["img"]) if preds is None else preds
        self.criterion.append((result.dtype, torch.is_autocast_enabled("cpu")))
        loss = result.square().mean()
        if self.bad:
            loss = loss + torch.nan
        return loss, {"test": loss.detach()}


def _precision_step(probe, precision, counters, monkeypatch, *, stop=True, batches=1):
    monkeypatch.setattr("training.engine.set_loss_epoch", lambda *_: None)
    d = torch.device("cpu")
    batch = {
        "img": torch.full((2, 1, 1, 1), 255, dtype=torch.uint8),
        "cls": torch.empty(0, 1),
        "bboxes": torch.empty(0, 4),
        "batch_idx": torch.empty(0),
    }
    config = OptimCfg()
    train_epochs(
        probe,
        loader_for_epoch=lambda _: [batch] * batches,
        epochs=[0],
        optimizer=build_optimizer(probe, config),
        optim_cfg=config,
        total_epochs=1,
        device=d,
        counters=counters,
        memory=PeakMemory(d),
        precision=precision,
        stop_on_nonfinite_loss=stop,
    )


@pytest.mark.parametrize(("mode", "dtype"), (("fp32", torch.float32), ("amp_bf16", torch.bfloat16)))
def test_precision_one_step_keeps_fp32_parameters(mode, dtype, monkeypatch):
    probe = _PrecisionProbe()
    counter = Counters()
    _precision_step(probe, mode, counter, monkeypatch)
    assert probe.observed == [dtype]
    assert probe.criterion == [(torch.float32, False)]
    assert counter.optimizer_steps == 1
    assert all(p.dtype == torch.float32 for p in probe.parameters())


def test_amp_aborts_on_first_nonfinite_loss_without_switching_precision(monkeypatch):
    probe = _PrecisionProbe(bad=True)
    before = {k: t.clone() for k, t in probe.state_dict().items()}
    counter = Counters()
    with pytest.raises(SafetyAbort, match=r"Non-finite amp_bf16 loss \(epoch 1, batch 1\)"):
        _precision_step(probe, "amp_bf16", counter, monkeypatch)
    assert probe.observed == [torch.bfloat16]
    assert counter.optimizer_steps == 0 and counter.skipped_nonfinite_steps == 1
    assert all(torch.equal(t, before[k]) for k, t in probe.state_dict().items())


@pytest.mark.parametrize("mode", ("fp32", "amp_bf16"))
def test_default_rule_skips_nonfinite_steps_until_patience_for_every_precision(mode, monkeypatch):
    probe = _PrecisionProbe(bad=True)
    counter = Counters()
    with pytest.raises(SafetyAbort, match="3 회 연속"):
        _precision_step(probe, mode, counter, monkeypatch, stop=False, batches=5)
    assert len(probe.observed) == 3
    assert counter.optimizer_steps == 0 and counter.skipped_nonfinite_steps == 3

    probe = _PrecisionProbe(bad=True)
    counter = Counters()
    _precision_step(probe, mode, counter, monkeypatch, stop=False, batches=2)
    assert counter.optimizer_steps == 0 and counter.skipped_nonfinite_steps == 2

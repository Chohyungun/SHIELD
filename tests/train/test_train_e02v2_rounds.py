from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch

from training import e02v2_rounds
from training.checkpoint import ResumeRefused, model_state_sha256, read_checkpoint
from training.config import load_config
from training.data import Item
from training.e02v2_arrivals import SCHEMA, SILOS
from training.e02v2_noise import calibration_from_sessions, load_noise_profile
from training.e02v2_rounds import ARMS, StageTrainSets, aggregate_round, run_rounds
from training.engine import SafetyAbort


def test_weighted_aggregation_and_single_silo_identity():
    lo = {"w": torch.tensor([1.0, 3.0]), "batches": torch.tensor(4)}
    hi = {"w": torch.tensor([5.0, 7.0]), "batches": torch.tensor(9)}
    expected = aggregate_round([lo, hi], [1, 3])
    torch.testing.assert_close(expected["w"], torch.tensor([4.0, 6.0]))
    assert expected["batches"].item() == 9
    for name, value in hi.items():
        torch.testing.assert_close(value, aggregate_round([hi], [3])[name])
    assert aggregate_round([lo, hi], [2, 2])["batches"].item() == 4


class _Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.3))
        self.register_buffer("steps", torch.tensor(0))
        self.args = SimpleNamespace(epochs=None)

    def init_criterion(self):
        return None

    def loss(self, batch):
        self.steps.add_(1)
        value = batch["img"].mean()
        loss = (self.bias - value).square()
        return loss, {"toy": loss.detach()}


class _PrecisionDetector(_Detector):
    """Has an autocast-eligible layer, so the low-precision forward pass is observable."""

    seen: ClassVar[list] = []
    bad_steps: ClassVar[frozenset] = frozenset()

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, img):
        out = self.linear(img.mean(dim=(1, 2, 3)).reshape(-1, 1))
        type(self).seen.append(("forward", out.dtype, torch.is_autocast_enabled("cpu")))
        return out

    def loss(self, batch, preds=None):
        self.steps.add_(1)
        out = self(batch["img"]) if preds is None else preds
        type(self).seen.append(("criterion", out.dtype, torch.is_autocast_enabled("cpu")))
        loss = (self.bias - out.mean()).square()
        if int(self.steps) in self.bad_steps:
            loss = loss + torch.nan
        return loss, {"toy": loss.detach()}


@pytest.fixture
def probe():
    _PrecisionDetector.seen = []
    _PrecisionDetector.bad_steps = frozenset()
    yield _PrecisionDetector
    _PrecisionDetector.seen = []
    _PrecisionDetector.bad_steps = frozenset()


class _Cache:
    root = "."

    def read(self, item):
        return np.full((32, 32, 3), round(float(item.rel_path) * 255), dtype=np.uint8)


@pytest.fixture
def inputs():
    from pathlib import Path

    root = Path("configs/train")
    profile = load_noise_profile(root / "e02v2_noise.yaml")
    profile["probability"] = {"photometric": 0.0, "geometry": 0.0}
    cfg = load_config(
        [root / "base.yaml", root / "e02_v1.yaml"],
        [
            "arm=fedavg",
            "model.imgsz=[32,32]",
            "budget.local_epochs=1",
            "budget.rounds=40",
            "budget.batch_size=2",
            "runtime.device=cpu",
            "runtime.num_workers=0",
            "e02_augment.mosaic=0",
        ],
    )
    arrival, items = [], []
    for j, silo in enumerate(SILOS):
        for i, r in enumerate((1, 21, 21)):
            key = f"{silo}-{i}"
            arrival.append(
                {
                    "image_key": key,
                    "bucket": silo,
                    "group_id": key,
                    "is_normal": True,
                    "release_round": r,
                }
            )
            items.append(Item(key, str(0.2 * (j + i)), 32, 32, silo, "train", key, True, ()))
    datasets = StageTrainSets(
        {"schema": SCHEMA, "arrivals": arrival},
        items,
        cfg,
        _Cache(),
        profile,
        calibration_from_sessions([], profile),
    )
    return cfg, datasets, profile


def _val(model, round_number):
    return {"score": float(model.bias.detach()), "phase_round": round_number}


def test_arms_phase_switch_and_resume(inputs, tmp_path, monkeypatch):
    cfg, sets, profile = inputs
    l4 = {"gpu": "NVIDIA L4", "gpu_class": "l4"}
    h100 = {"gpu": "NVIDIA H100 80GB HBM3", "gpu_class": "h100"}
    hardware = l4
    monkeypatch.setattr(e02v2_rounds, "_hardware", lambda _: hardware)
    assert set(ARMS) == {
        "pooled",
        "fedavg",
        "local-s1",
        "local-s2",
        "local-s3",
        "fedavg-s1-s2",
        "fedavg-s1-s3",
        "fedavg-s2-s3",
    }
    assert len(sets.for_arm("pooled", 1)["pooled"]) == 3
    assert len(sets.for_arm("pooled", 21)["pooled"]) == 9
    assert list(sets.for_arm("local-s3", 21)) == ["s3"]
    common = {
        "identities": {"arrivals_sha256": "synthetic"},
        "profile": profile,
        "precision": "fp32",
    }
    first, resumed, uninterrupted = [], [], []
    run_rounds(
        cfg,
        "fedavg-s1-s3",
        _Detector(),
        sets,
        _val,
        work=tmp_path / "resume",
        run_id="e02v2-test",
        stop_after_round=20,
        on_round=first.append,
        **common,
    )
    hardware = h100
    run_rounds(
        cfg,
        "fedavg-s1-s3",
        _Detector(),
        sets,
        _val,
        work=tmp_path / "resume",
        run_id="e02v2-test",
        stop_after_round=21,
        on_round=resumed.append,
        **common,
    )
    hardware = l4
    run_rounds(
        cfg,
        "fedavg-s1-s3",
        _Detector(),
        sets,
        _val,
        work=tmp_path / "full",
        run_id="e02v2-test",
        stop_after_round=21,
        on_round=uninterrupted.append,
        **common,
    )
    assert first[-1]["extra"]["n_train"] == {"s1": 1, "s2": 0, "s3": 1}
    assert resumed[0]["extra"]["n_train"] == {"s1": 3, "s2": 0, "s3": 3}
    assert first[-1]["extra"]["phase"] == 1 and resumed[0]["extra"]["phase"] == 2
    assert resumed[0]["counters"]["clients"]["s1"]["samples_updated"] == 3
    assert resumed[0]["extra"]["logical_model_bytes"] > 0
    assert resumed[0]["extra"]["gpu_class"] == "h100"
    assert resumed[0]["extra"]["gpu_change_on_resume"] == {"from": l4, "to": h100}
    assert resumed[0]["segment"]["gpu_change_on_resume"] == {"from": l4, "to": h100}
    assert uninterrupted[-1]["extra"]["gpu_change_on_resume"] is None
    for key in ("precision", "deterministic", "physical_and_effective_batch"):
        assert resumed[0]["extra"][key] == uninterrupted[-1]["extra"][key]
    for key in ("val", "model_state_sha256"):
        assert resumed[0][key] == uninterrupted[-1][key]
    assert resumed[0]["extra"]["ema_sha256"] == uninterrupted[-1]["extra"]["ema_sha256"]
    ckpt = read_checkpoint(
        tmp_path / "resume/checkpoints/e02v2-test" / resumed[0]["checkpoint"]["name"]
    )
    assert ckpt["ema_state"]["round"] == 21
    assert ckpt["model_state"]["steps"].item() == 22
    with pytest.raises(ResumeRefused, match="데이터 식별자"):
        run_rounds(
            cfg,
            "fedavg-s1-s3",
            _Detector(),
            sets,
            _val,
            work=tmp_path / "resume",
            run_id="e02v2-test",
            stop_after_round=22,
            profile=profile,
            identities={"arrivals_sha256": "other"},
            precision="fp32",
        )


@pytest.fixture
def staged_inputs(inputs):
    cfg, sets, profile = inputs
    cfg = cfg.model_copy(
        update={
            "budget": cfg.budget.model_copy(update={"local_epochs": 5}),
            "e02_augment": cfg.e02_augment.model_copy(
                update={"mosaic": 1.0, "mosaic_off_scope": "stage", "mosaic_off_epochs": 3}
            ),
        }
    )
    return (
        cfg,
        StageTrainSets(
            sets.schedule,
            list(sets.index.values()),
            cfg,
            _Cache(),
            profile,
            calibration_from_sessions([], profile),
        ),
        profile,
    )


@pytest.mark.parametrize(("rounds", "off", "cutoffs"), [(40, 10, (90, 190)), (2, 1, (4, 9))])
def test_per_stage_mosaic_uses_same_boundary_for_every_arm(staged_inputs, rounds, off, cutoffs):
    cfg, sets, profile = staged_inputs
    cfg = cfg.model_copy(
        update={
            "budget": cfg.budget.model_copy(update={"rounds": rounds}),
            "e02_augment": cfg.e02_augment.model_copy(update={"mosaic_off_epochs": off}),
        }
    )
    sets = StageTrainSets(
        sets.schedule,
        list(sets.index.values()),
        cfg,
        _Cache(),
        profile,
        calibration_from_sessions([], profile),
    )
    for arm in ARMS:
        for marker, cutoff in zip((1, 21), cutoffs, strict=True):
            assert {stream.mosaic_until for stream in sets.for_arm(arm, marker).values()} == {
                cutoff
            }


def test_per_stage_mosaic_mid_round_and_after_resume(staged_inputs, tmp_path):
    cfg, sets, profile = staged_inputs
    common = {
        "run_id": "e02v2-stage-resume",
        "identities": {"training_policy": {"mosaic_off_scope": "stage", "mosaic_off_epochs": 3}},
        "profile": profile,
        "precision": "fp32",
    }
    first, resumed, uninterrupted = [], [], []
    for name, stop, history in (
        ("split", 20, first),
        ("split", 40, resumed),
        ("full", 40, uninterrupted),
    ):
        run_rounds(
            cfg,
            "fedavg",
            _Detector(),
            sets,
            _val,
            work=tmp_path / name,
            stop_after_round=stop,
            on_round=history.append,
            **common,
        )

    assert first[-1]["extra"]["mosaic_until"] == 97
    assert first[-1]["extra"]["mosaic_on_by_epoch"] == [True, True, False, False, False]
    assert resumed[0]["extra"]["mosaic_until"] == 197
    assert resumed[0]["extra"]["mosaic_on_by_epoch"] == [True] * 5
    assert resumed[-1]["extra"]["mosaic_on_by_epoch"] == [True, True, False, False, False]
    for partial, full in zip(first + resumed, uninterrupted, strict=True):
        assert partial["model_state_sha256"] == full["model_state_sha256"]
        for key in ("phase", "mosaic_until", "mosaic_on_by_epoch", "n_train", "ema_sha256"):
            assert partial["extra"][key] == full["extra"][key]


def test_round20_personalization_keeps_first_stage_dataset_and_epoch(staged_inputs, monkeypatch):
    from training import e02v2_eval

    cfg, sets, _ = staged_inputs
    observed = []
    load = e02v2_eval.epoch_loader

    def check(dataset, cfg, device, dropped, epoch):
        observed.append((dataset.mosaic_until, epoch, [item.image_key for item in dataset.items]))
        return load(dataset, cfg, device, dropped, epoch)

    monkeypatch.setattr(e02v2_eval, "epoch_loader", check)
    model = _Detector()
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    ckpt = {
        "round": 20,
        "inputs": {"arm": "fedavg", "precision": "fp32", "representative_weights": "ema"},
        "ema_state": {"round": 20, "shadow": state},
    }
    metrics = e02v2_eval.personalize_model(model, ckpt, "s1", sets, cfg, torch.device("cpu"))
    assert metrics["source_basis"] == "ema" and metrics["samples_updated"] == 1
    assert observed == [(97, 100, ["s1-0"])]


def test_candidate_pooled_switches_after_one_block_and_finishes(inputs, tmp_path):
    import json

    cfg, sets, profile = inputs
    cfg = cfg.model_copy(
        update={"arm": "pooled", "budget": cfg.budget.model_copy(update={"rounds": 2})}
    )
    seen = []
    final = run_rounds(
        cfg,
        "pooled",
        _Detector(),
        sets,
        _val,
        work=tmp_path,
        run_id="e02v2-pilot",
        identities={},
        profile=profile,
        on_round=seen.append,
        precision="fp32",
    )
    assert [r["counters"]["engine"]["samples_updated"] for r in seen] == [3, 9]
    assert final["extra"]["logical_model_bytes"] == 0
    result = json.loads((tmp_path / "runs/e02v2-pilot/result.json").read_bytes())
    assert result["status"] == "complete"
    assert result["selection"]["ema_sha256"] == final["extra"]["ema_sha256"]


def test_initial_state_mismatch_stops_before_the_run_begins(inputs, tmp_path):
    cfg, sets, profile = inputs
    with pytest.raises(PermissionError, match="common approved seed state"):
        run_rounds(
            cfg,
            "fedavg",
            _Detector(),
            sets,
            pytest.fail,
            work=tmp_path,
            run_id="e02v2-mismatch",
            identities={"init_state_sha256": "0" * 64},
            profile=profile,
            stop_after_round=1,
            precision="fp32",
        )
    assert not any(tmp_path.iterdir())


def test_personalization_is_one_epoch_and_leaves_source_raw_state_untouched(inputs):
    from training.e02v2_eval import personalize_model

    cfg, sets, _ = inputs
    model = _Detector()
    raw = {key: val.detach().clone() for key, val in model.state_dict().items()}
    digest = model_state_sha256(raw)
    ckpt = {
        "round": 20,
        "inputs": {"arm": "fedavg", "precision": "fp32"},
        "model_state": raw,
        "model_state_sha256": digest,
    }
    result = personalize_model(model, ckpt, "s1", sets, cfg, torch.device("cpu"))
    assert result["active_images"] == result["samples_updated"] == 1
    assert model.steps.item() == 1
    assert model_state_sha256(ckpt["model_state"]) == digest
    result = personalize_model(model, ckpt | {"round": 40}, "s1", sets, cfg, torch.device("cpu"))
    assert result["samples_updated"] == 3
    ema = raw | {"steps": torch.tensor(10)}
    result = personalize_model(
        model,
        ckpt
        | {
            "inputs": ckpt["inputs"] | {"representative_weights": "ema"},
            "ema_state": {"round": 20, "shadow": ema},
        },
        "s1",
        sets,
        cfg,
        torch.device("cpu"),
    )
    assert model.steps.item() == 11 and result["source_basis"] == "ema"
    assert result["source_model_state_sha256"] == model_state_sha256(ema)
    with pytest.raises(PermissionError, match="precision sealed in the checkpoint"):
        personalize_model(
            model, ckpt | {"inputs": {"arm": "fedavg"}}, "s1", sets, cfg, torch.device("cpu")
        )


@pytest.mark.parametrize("basis", ["ema", "raw"])
def test_round_scores_both_states_with_separate_timing_and_uses_the_approved_primary(
    inputs,
    tmp_path,
    basis,
):
    cfg, sets, profile = inputs
    row = run_rounds(
        cfg,
        "fedavg",
        _Detector(),
        sets,
        _val,
        work=tmp_path,
        run_id="e02v2-two-states",
        identities={"representative_weights": basis},
        profile=profile,
        stop_after_round=3,
        precision="fp32",
    )
    extra = row["extra"]
    assert set(extra["val_seconds_by_weights"]) == {"ema", "raw"}
    assert all(value >= 0 for value in extra["val_seconds_by_weights"].values())
    assert extra["val_by_weights"]["ema"]["score"] != extra["val_by_weights"]["raw"]["score"]
    assert row["val"] == extra["val_by_weights"][basis]
    assert row["score"] == row["val"]["score"]


def test_precision_is_sealed_with_checkpoint_and_cannot_change_on_resume(inputs, tmp_path, probe):
    cfg, datasets, profile = inputs
    args = (cfg, "fedavg", probe(), datasets, _val)
    common = {"work": tmp_path, "run_id": "e02v2-precision", "profile": profile}
    approved = {"precision": "amp_bf16"}
    with pytest.raises(PermissionError, match="differs from the approved precision"):
        run_rounds(*args, **common, identities=approved, precision="fp32", stop_after_round=1)
    final = run_rounds(
        *args, **common, identities=approved, precision="amp_bf16", stop_after_round=1
    )
    payload = read_checkpoint(
        tmp_path / "checkpoints/e02v2-precision" / final["checkpoint"]["name"]
    )
    assert payload["inputs"]["precision"] == final["extra"]["precision"] == "amp_bf16"
    new_model = (cfg, "fedavg", probe(), datasets, _val)
    with pytest.raises(ResumeRefused, match="precision"):
        run_rounds(
            *new_model,
            **common,
            identities={"precision": "fp32"},
            precision="fp32",
            stop_after_round=2,
        )


def test_precision_is_a_required_argument(inputs, tmp_path):
    cfg, datasets, profile = inputs
    with pytest.raises(TypeError, match="precision"):
        run_rounds(
            cfg,
            "fedavg",
            _Detector(),
            datasets,
            _val,
            work=tmp_path,
            run_id="e02v2-required",
            identities={},
            profile=profile,
        )
    assert not any(tmp_path.iterdir())


_FP32 = [("forward", torch.float32, False), ("criterion", torch.float32, False)]
_BF16 = [("forward", torch.bfloat16, True), ("criterion", torch.float32, False)]


@pytest.mark.parametrize(("precision", "step"), [("fp32", _FP32), ("amp_bf16", _BF16)])
def test_amp_runs_only_the_forward_pass_in_bf16(inputs, tmp_path, probe, precision, step):
    from training.e02v2_eval import personalize_model

    cfg, datasets, profile = inputs
    final = run_rounds(
        cfg,
        "fedavg",
        probe(),
        datasets,
        _val,
        work=tmp_path,
        run_id="e02v2-dtype",
        identities={},
        profile=profile,
        precision=precision,
        stop_after_round=1,
    )
    assert final["extra"]["precision"] == precision
    assert probe.seen and probe.seen == step * (len(probe.seen) // 2)

    probe.seen = []
    model = probe()
    raw = {key: val.detach().clone() for key, val in model.state_dict().items()}
    ckpt = {
        "round": 40,
        "inputs": {"arm": "fedavg", "precision": precision},
        "model_state": raw,
        "model_state_sha256": model_state_sha256(raw),
    }
    personalize_model(model, ckpt, "s1", datasets, cfg, torch.device("cpu"))
    assert probe.seen == step * 2
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize("precision", ["fp32", "amp_bf16"])
def test_nonfinite_step_is_skipped_and_three_in_a_row_abort(inputs, probe, precision):
    """The rule fixed before the experiment holds for every precision."""
    from training.device import PeakMemory
    from training.e02v2_eval import personalize_model

    cfg, datasets, _ = inputs
    cfg = cfg.model_copy(update={"arm": "pooled"})
    device = torch.device("cpu")
    dataset = datasets.for_arm("pooled", 21)["pooled"]
    assert cfg.runtime.nan_patience == 3 and len(dataset) == 9

    probe.bad_steps = frozenset({2})
    result = e02v2_rounds._fit_block(
        probe(), dataset, cfg, device, PeakMemory(device), 21, precision
    )
    assert result["skipped_nonfinite_steps"] == 1
    assert result["optimizer_steps"] == 4 and result["samples_updated"] == 7

    probe.bad_steps = frozenset({2, 3, 4})
    with pytest.raises(SafetyAbort, match="3 회 연속"):
        e02v2_rounds._fit_block(probe(), dataset, cfg, device, PeakMemory(device), 21, precision)

    probe.bad_steps = frozenset({1})
    model = probe()
    raw = {key: val.detach().clone() for key, val in model.state_dict().items()}
    ckpt = {
        "round": 40,
        "inputs": {"arm": "fedavg", "precision": precision},
        "model_state": raw,
        "model_state_sha256": model_state_sha256(raw),
    }
    branch = personalize_model(model, ckpt, "s1", datasets, cfg, device)
    assert branch["skipped_nonfinite_steps"] == 1 and branch["optimizer_steps"] == 1

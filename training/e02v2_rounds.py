"""Run the E02 v2 arms in a single-runtime, sequential cross-silo simulation."""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict
from functools import partial

import numpy as np
import torch
from flwr.app import ArrayRecord
from torch.utils.data import DataLoader

from fl.aggregate import fedavg, serialized_nbytes
from training.checkpoint import RunRecorder, model_state_sha256, now_utc
from training.device import PeakMemory, resolve_device
from training.e02v2_arrivals import SECOND_STAGE, SILOS, active_keys
from training.e02v2_benchmark import benchmark_gpu_class, check_precision_device
from training.e02v2_noise import FieldNoiseDataset, RoundEMA, collate_field_noise
from training.e02v2_policy import representative_weights
from training.engine import Counters, build_optimizer, train_epochs
from training.model import state_bytes
from training.seed import configure_determinism, derive_seed, restore_rng, seed_everything

ARMS = {
    "pooled": SILOS,
    "fedavg": SILOS,
    **{f"local-{s}": (s,) for s in SILOS},
    "fedavg-s1-s2": ("s1", "s2"),
    "fedavg-s1-s3": ("s1", "s3"),
    "fedavg-s2-s3": ("s2", "s3"),
}


def _cpu_state(model):
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def aggregate_round(states, weights):
    """Average floating state. For integer buffers use the largest silo, then the first silo."""
    if not states or len(states) != len(weights):
        raise ValueError("Each training state needs a silo image count")
    floats = [
        {
            k: t.numpy().astype(np.float32, copy=False)
            for k, t in st.items()
            if t.is_floating_point()
        }
        for st in states
    ]
    if any(not np.isfinite(t).all() for st in floats for t in st.values()):
        raise ValueError("A silo returned nonfinite training weights")
    mean = fedavg(floats, weights)
    integer_source = states[max(range(len(states)), key=weights.__getitem__)]
    return {
        key: torch.from_numpy(mean[key]).to(tensor.dtype) if key in mean else integer_source[key]
        for key, tensor in states[0].items()
    }


def _logical_state_bytes(state):
    payload = {k: t.numpy() for k, t in state.items()}
    return serialized_nbytes(ArrayRecord(numpy_ndarrays=list(payload.values())))


class StageTrainSets:
    def __init__(self, schedule, items, cfg, cache, profile, calibration):
        self.schedule = schedule
        self.cfg = cfg
        self.index = {item.image_key: item for item in items}
        if (
            len(self.index) != len(items)
            or len(schedule["arrivals"]) != len(items)
            or {r["image_key"] for r in schedule["arrivals"]} != self.index.keys()
        ):
            raise ValueError("Arrivals must cover the approved train image keys exactly once")
        for row in schedule["arrivals"]:
            item = self.index[row["image_key"]]
            if (
                item.split != "train"
                or item.bucket != row["bucket"]
                or item.group_id != row["group_id"]
                or item.is_normal != row["is_normal"]
            ):
                raise ValueError("Arrival metadata differs from the approved train index")
        self.make_dataset = partial(
            FieldNoiseDataset, cfg=cfg, cache=cache, profile=profile, calibration=calibration
        )

    def for_arm(self, arm, round_number):
        keys = {silo: active_keys(self.schedule, silo, round_number) for silo in ARMS[arm]}
        make_dataset = self.make_dataset
        if self.cfg.e02_augment.mosaic_off_scope == "stage":
            # The pilot keeps round 21 as the arrival marker for its second block.
            rounds = self.cfg.budget.rounds
            stage_rounds = rounds // 2 if round_number < SECOND_STAGE else rounds
            make_dataset = partial(
                make_dataset, stage_end_epoch=stage_rounds * self.cfg.budget.local_epochs
            )
        if arm == "pooled":
            return {
                "pooled": make_dataset([self.index[k] for k in sorted(set.union(*keys.values()))])
            }
        return {s: make_dataset([self.index[k] for k in sorted(ks)]) for s, ks in keys.items()}


def epoch_loader(dataset, cfg, device, dropped, epoch):
    # A site's relative order is the same within its own run and the pooled stream.
    order = sorted(
        range(len(dataset)),
        key=lambda i: (
            derive_seed(
                cfg.seed, dataset.items[i].bucket, epoch, dataset.items[i].image_key, "order"
            ),
            dataset.items[i].image_key,
        ),
    )
    sampler = [(idx, 0, epoch) for idx in order]
    workers = cfg.runtime.num_workers
    batches = DataLoader(
        dataset,
        batch_size=cfg.budget.batch_size,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate_field_noise,
        pin_memory=device.type == "cuda",
        prefetch_factor=1 if workers else None,
        timeout=120 if workers else 0,
    )

    class Measured:
        def __len__(self):
            return len(batches)

        def __iter__(self):
            for batch in batches:
                dropped.update(batch["field_dropped_boxes"])
                yield batch

    return Measured()


def _fit_block(model, dataset, cfg, device, memory, round_number, precision):
    counter, dropped = Counters(), Counter()
    times = {}
    E = cfg.budget.local_epochs

    def mark(epoch, elapsed):
        times[str(epoch)] = elapsed

    train_epochs(
        model,
        loader_for_epoch=partial(epoch_loader, dataset, cfg, device, dropped),
        epochs=range((round_number - 1) * E, round_number * E),
        optimizer=build_optimizer(model, cfg.optim),
        optim_cfg=cfg.optim,
        total_epochs=cfg.budget.rounds * E,
        device=device,
        counters=counter,
        memory=memory,
        nan_patience=cfg.runtime.nan_patience,
        on_epoch=mark,
        precision=precision,
    )
    return asdict(counter) | {"field_dropped_boxes": dict(dropped), "epoch_train_seconds": times}


def _hardware(device):
    if device.type != "cuda":
        return {"gpu": str(device), "gpu_class": None}
    name = torch.cuda.get_device_name(device)
    return {"gpu": name, "gpu_class": benchmark_gpu_class(name)}


def run_rounds(
    cfg,
    arm,
    model,
    train_sets,
    evaluate_round,
    *,
    work,
    run_id,
    identities,
    profile,
    mirror=None,
    stop_after_round=None,
    on_round=None,
    precision,
):
    """Train with validation-only callback. Stopping on a round boundary is resumable.

    A nonfinite loss or gradient skips that step and is counted; `nan_patience` consecutive
    skips abort the run. The rule is the same for every precision.
    """
    if not re.fullmatch(r"e02v2-[a-z0-9][a-z0-9-]*", run_id):
        raise ValueError("An integrated namespaced run ID is required")
    if arm not in ARMS:
        raise ValueError("Unknown integrated training arm")
    family = arm.split("-")[0]
    if family != cfg.arm or (family == "local" and ARMS[arm] != (cfg.local_silo,)):
        raise ValueError("The selected arm and training config disagree")
    rounds, E = cfg.budget.rounds, cfg.budget.local_epochs
    if cfg.runtime.amp or cfg.io.checkpoint_keep_every or rounds not in (2, 40):
        raise ValueError(
            "Integrated runs require explicit precision, round retention and a 2- or 40-round schedule"
        )
    if identities.get("precision", precision) != precision:
        raise PermissionError("Execution precision differs from the approved precision")
    if family != "pooled" and rounds == 2:
        raise ValueError("The two-round candidate trial uses pooled training")
    last = rounds if stop_after_round is None else stop_after_round
    if not 1 <= last <= rounds:
        raise ValueError("Stop round lies outside the selected training schedule")
    device = resolve_device(cfg.runtime.device)
    check_precision_device(precision, device)
    hardware = _hardware(device)
    old_determinism = configure_determinism(cfg.runtime.deterministic)
    cuda = device.type == "cuda"
    if cuda:
        old_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        return _run(
            cfg,
            model,
            train_sets,
            evaluate_round,
            work,
            run_id,
            identities | {"precision": precision},
            profile,
            mirror,
            on_round,
            arm,
            family,
            rounds,
            E,
            last,
            device,
            hardware,
        )
    finally:
        if cuda:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_tf32
        configure_determinism(old_determinism)


def _run(
    cfg,
    model,
    train_sets,
    evaluate_round,
    work,
    run_id,
    identities,
    profile,
    mirror,
    on_round,
    arm,
    family,
    rounds,
    E,
    last,
    device,
    hardware,
):
    seed_everything(cfg.seed)
    init = _cpu_state(model)
    init_sha = model_state_sha256(init)
    if identities.get("init_state_sha256", init_sha) != init_sha:
        raise PermissionError("Model initialization differs from the common approved seed state")
    recorder = RunRecorder(cfg, work=work, run_id=run_id, mirror=mirror)
    fixed = identities | {"arm": arm, "init_state_sha256": init_sha}
    representative = representative_weights(fixed)
    record_mosaic = "training_policy" in fixed or cfg.e02_augment.mosaic_off_scope == "stage"
    resume = recorder.begin(data_inputs=fixed)
    recorder.segment.update(hardware)
    if last < (resume.round if resume else 0):
        raise ValueError("Requested stop is behind the latest sealed round")
    recorder.publish("ckpts", "initial.pt", state_bytes(init), exclusive=True)
    recorder.sync()
    ema = RoundEMA(init, profile["ema_decay"])
    raw = init
    start = 1
    gpu_change = None
    if resume:
        raw = resume.payload["model_state"]
        ema.load_state_dict(resume.payload["ema_state"], resume.round)
        if model_state_sha256(ema.shadow) != resume.history[-1]["extra"]["ema_sha256"]:
            raise ValueError("EMA checkpoint hash disagrees with the sealed round metrics")
        start = resume.round + 1
        previous = {key: resume.history[-1]["extra"].get(key) for key in hardware}
        if previous["gpu"] is not None and previous != hardware:
            gpu_change = {"from": previous, "to": hardware}
            recorder.segment["gpu_change_on_resume"] = gpu_change
        restore_rng(resume.payload["rng_state"])
    model.to(device)
    prev_stage = None
    datasets = {}
    communication_total = sum(r["extra"]["logical_model_bytes"] for r in recorder.history)
    for r in range(start, last + 1):
        stage_round = 1 if r <= rounds // 2 else SECOND_STAGE
        if stage_round != prev_stage:
            datasets = train_sets.for_arm(arm, stage_round)
            prev_stage = stage_round
        if not datasets or any(not dataset for dataset in datasets.values()):
            raise ValueError("A participating stream has no active training images")
        t0 = time.perf_counter()
        memory = PeakMemory(device)
        records, states = {}, []
        n = {s: len(dataset) for s, dataset in datasets.items()}
        site_counts = {
            s: len(active_keys(train_sets.schedule, s, stage_round)) if s in ARMS[arm] else 0
            for s in SILOS
        }
        clients = list(datasets)
        for stream in clients:
            model.load_state_dict(raw, strict=True)
            seed_everything(derive_seed(cfg.seed, stream, r, "round-fit"))
            records[stream] = _fit_block(
                model, datasets[stream], cfg, device, memory, r, fixed["precision"]
            )
            states.append(_cpu_state(model))
        sent = 0
        if family == "fedavg":
            sent = len(clients) * _logical_state_bytes(raw) + sum(map(_logical_state_bytes, states))
        communication_total += sent
        raw = aggregate_round(states, [n[stream] for stream in clients])
        ema.update(raw, r)
        extra_val = {}
        if representative is None:
            model.load_state_dict(ema.shadow, strict=True)
            val = evaluate_round(model, r)
        else:
            by_weights, seconds = {}, {}
            for basis, state in (("ema", ema.shadow), ("raw", raw)):
                model.load_state_dict(state, strict=True)
                started = time.perf_counter()
                by_weights[basis] = evaluate_round(model, r)
                seconds[basis] = time.perf_counter() - started
            val = by_weights[representative]
            extra_val = {
                "representative_weights": representative,
                "val_by_weights": by_weights,
                "val_seconds_by_weights": seconds,
            }
        memory.sample()
        counters = {"clients": records} if family == "fedavg" else {"engine": records[clients[0]]}
        mosaic_schedule = {}
        if record_mosaic:
            cutoff = datasets[clients[0]].mosaic_until
            mosaic_schedule = {
                "mosaic_until": cutoff,
                "mosaic_on_by_epoch": [
                    cfg.e02_augment.mosaic > 0 and epoch < cutoff
                    for epoch in range((r - 1) * E, r * E)
                ],
            }
        report = recorder.end_round(
            r,
            state_dict=raw,
            ema_state=ema.state_dict(),
            epochs_done=r * E,
            score=val["score"],
            val=val,
            counters=counters,
            peak_memory=memory.as_dict(),
            extra={
                "phase": 1 if stage_round == 1 else 2,
                **hardware,
                "gpu_change_on_resume": gpu_change if r == start else None,
                "n_train": site_counts,
                "precision": fixed["precision"],
                "deterministic": cfg.runtime.deterministic,
                "physical_and_effective_batch": cfg.budget.batch_size,
                "epoch_train_seconds": {
                    s: row["epoch_train_seconds"] for s, row in records.items()
                },
                "round_optimizer_steps": sum(row["optimizer_steps"] for row in records.values()),
                "round_wall_seconds": time.perf_counter() - t0,
                "logical_model_bytes": sent,
                "ema_sha256": model_state_sha256(ema.shadow),
                **extra_val,
                **mosaic_schedule,
            },
        )
        if on_round:
            on_round(report)
    final = recorder.history[-1]
    if last == rounds:
        recorder.finish(
            {
                "schema": "nova508.train.result/v1",
                "run_id": run_id,
                "experiment": cfg.experiment,
                "arm": arm,
                "arch": cfg.model.arch,
                "seed": cfg.seed,
                "status": "complete",
                "data_source": "approved-aihub-v2-and-optional-field",
                "inputs": fixed,
                "budget": {
                    "rounds": rounds,
                    "epochs_per_round": E,
                },
                "communication": {
                    "logical_model_bytes": communication_total,
                    "transport": "simulated",
                },
                "selection": {
                    "round": rounds,
                    "checkpoint": final["checkpoint"],
                    "ema_sha256": final["extra"]["ema_sha256"],
                    **({"representative_weights": representative} if representative else {}),
                },
                "evaluation": final["val"],
                "scorer": "validation",
                "runtime": {key: final["extra"][key] for key in hardware},
                "segments": recorder.all_segments(),
                "sync_failures": recorder.sync_failures,
                "time_utc": now_utc(),
            }
        )
    return final

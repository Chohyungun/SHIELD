"""Approved three-silo FedAvg demo, with two local FP32 comparison epochs."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

from training.config import load_config
from training.device import PeakMemory
from training.e02_augment import local_cache_dir
from training.e02_colab import redact_mount
from training.e02v2_arrivals import SILOS
from training.e02v2_benchmark import PRECISIONS, check_precision_device
from training.e02v2_colab import _require_gpu
from training.e02v2_demo import (
    ARCH,
    ARCHS,
    CLASSES,
    COMPLETE,
    DEFAULT_MOSAIC,
    DEFAULT_MOSAIC_OFF_EPOCHS,
    DEFAULT_TIME_HOURS,
    DEFAULT_WORKERS,
    DEMO_CONFIG_FILES,
    INPUT,
    LOCAL_FAMILY,
    SIDES,
    _predictions,
    _prepare,
    add_demo_arguments,
    demo_box_override,
    demo_budget,
    demo_limits,
    demo_model,
    demo_mosaic_overrides,
    demo_output,
    demo_representative,
    demo_scale_override,
    demo_seed_override,
    final_weights_report,
    publish_weights,
    replanned_mosaic_until,
    require_demo_approval,
)
from training.e02v2_noise import FieldNoiseDataset, RoundEMA, load_noise_profile
from training.e02v2_rounds import _cpu_state, aggregate_round, epoch_loader
from training.e02v2_weights import require_pin, reviewed_pin
from training.engine import Counters, SafetyAbort, build_optimizer, train_epochs
from training.evaluate import coco_map
from training.hashing import canonical_json, pretty_json_bytes, sha256_file
from training.model import build_model, transfer_backbone
from training.seed import (
    capture_rng,
    configure_determinism,
    derive_seed,
    restore_rng,
    seed_everything,
)
from training.store import publish_bytes

ROUNDS, LOCAL_EPOCHS, EVAL_INTERVAL = 20, 5, 2
LOCAL_VAL_COUNT = 691


def _run_output(work, run_tag, silo):
    if silo is None:
        return demo_output(work, "demo_interim_fedavg", run_tag)
    if silo not in SILOS or run_tag != f"local_{silo}":
        raise ValueError("Local silo and run tag must agree")
    return demo_output(work, LOCAL_FAMILY, run_tag)


def _amp_precision(device):
    with torch.cuda.device(device):
        return "amp_bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "amp_fp16"


def _local_epoch(model, dataset, cfg, device, optimizer, index, total, precision, scaler=None):
    counters, dropped = Counters(), Counter()
    memory = PeakMemory(device)
    train_epochs(
        model,
        loader_for_epoch=partial(epoch_loader, dataset, cfg, device, dropped),
        epochs=[index],
        optimizer=optimizer,
        optim_cfg=cfg.optim,
        total_epochs=total,
        device=device,
        counters=counters,
        memory=memory,
        nan_patience=cfg.runtime.nan_patience,
        precision=precision,
        scaler=scaler,
        stop_on_nonfinite_loss=True,
    )
    if counters.optimizer_steps == 0:
        raise SafetyAbort(f"No finite optimizer step at local epoch {index + 1}")
    return {
        "epoch": index + 1,
        "mosaic_on": cfg.e02_augment.mosaic > 0 and index < dataset.mosaic_until,
        "precision": precision.removeprefix("amp_"),
        "precision_arg": precision,
        "epoch_wall_seconds": counters.train_seconds,
        "peak_memory": memory.as_dict(),
        "training": counters.as_dict(),
        "field_dropped_boxes": dict(dropped),
    }


def _fp32_probe(model, datasets, cfg, device, log, gpu):
    rng = capture_rng()
    probe = deepcopy(model).to(device)
    try:
        silo = next(iter(datasets))
        seed_everything(derive_seed(cfg.seed, silo, 1, "round-fit"))
        optimizer = build_optimizer(probe, cfg.optim)
        records = []
        for epoch in range(2):
            record = _local_epoch(
                probe,
                datasets[silo],
                cfg,
                device,
                optimizer,
                epoch,
                ROUNDS * LOCAL_EPOCHS,
                "fp32",
            ) | {"silo": silo, "round": 1, "gpu": gpu, "phase": "comparison"}
            _log(log, record)
            records.append(record)
        return records
    finally:
        del probe
        restore_rng(rng)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _log(log, value):
    line = canonical_json(value)
    log.write(line + "\n")
    log.flush()
    print(line, flush=True)


def _fit(
    model, datasets, val, root, cfg, profile, device, log, begin, precision, gpu, output, limit
):
    raw = _cpu_state(model)
    ema = RoundEMA(raw, profile["ema_decay"])
    counts = {s: len(dataset) for s, dataset in datasets.items()}
    first_silo = next(iter(datasets))
    local = len(datasets) == 1
    training = Counter()
    peak = Counter()
    goal, r = ROUNDS, 1
    augment = cfg.e02_augment
    cutoff = ROUNDS * LOCAL_EPOCHS - augment.mosaic_off_epochs
    for dataset in datasets.values():
        dataset.mosaic_until = cutoff
    first = []
    probe_start = time.perf_counter()
    while r <= goal:
        started = time.perf_counter()
        first_epoch = (r - 1) * LOCAL_EPOCHS
        mosaic_on = augment.mosaic > 0 and first_epoch < cutoff
        updates, clients = [], {}
        for silo in datasets:
            model.load_state_dict(raw, strict=True)
            seed_everything(derive_seed(cfg.seed, silo, r, "round-fit"))
            optimizer = build_optimizer(model, cfg.optim)
            scaler = torch.amp.GradScaler("cuda") if precision == "amp_fp16" else None
            history = []
            for e in range(first_epoch, r * LOCAL_EPOCHS):
                record = _local_epoch(
                    model,
                    datasets[silo],
                    cfg,
                    device,
                    optimizer,
                    e,
                    goal * LOCAL_EPOCHS,
                    precision,
                    scaler,
                ) | {"silo": silo, "round": r, "gpu": gpu}
                history.append(record)
                if local:
                    for key in ("samples_processed", "optimizer_steps"):
                        training[key] += record["training"][key]
                    for key, value in record["peak_memory"].items():
                        if key.endswith("_peak_bytes") and value is not None:
                            peak[key] = max(peak[key], value)
                if r == 1 and silo == first_silo and e < 2:
                    first.append(record)
                    phase = "training_comparison" if precision == "fp32" else "amp_comparison"
                    _log(log, record | {"phase": phase})
            clients[silo] = history
            updates.append(_cpu_state(model))
        if local:
            raw = updates[0]
            if not all(t.isfinite().all() for t in raw.values() if t.is_floating_point()):
                raise SafetyAbort("Local training returned nonfinite weights")
        else:
            raw = aggregate_round(updates, list(counts.values()))
        ema.update(raw, r)
        if r % EVAL_INTERVAL == 0:
            publish_weights(output / "snapshots", f"round_{r:04d}", raw, ema.shadow)
        scores = {"raw_val_map50": None, "ema_val_map50": None}
        val_start = time.perf_counter()
        if r % EVAL_INTERVAL == 0 and r < goal:
            for kind, state in (("raw", raw), ("ema", ema.shadow)):
                model.load_state_dict(state, strict=True)
                val_predictions = _predictions(model, val, root, cfg, device)
                scores[f"{kind}_val_map50"] = coco_map(
                    val, val_predictions, len(CLASSES), cfg.eval.max_det_eval
                )["map50"]
        finish = time.perf_counter()
        if r == EVAL_INTERVAL:
            goal = demo_budget(
                limit,
                finish - begin,
                finish - probe_start,
                finish - val_start,
                cadence=EVAL_INTERVAL,
                planned=ROUNDS,
                val_passes=2,
            )
            if local and goal != ROUNDS:
                raise SafetyAbort("Time limit cannot fit all 20 Local rounds")
            cutoff = replanned_mosaic_until(augment, goal * LOCAL_EPOCHS, r * LOCAL_EPOCHS, cutoff)
            for dataset in datasets.values():
                dataset.mosaic_until = cutoff
        row = {
            "phase": "training",
            "round": r,
            "round_goal": goal,
            # Round flag describes its first epoch; clients contains each local epoch's flag.
            "mosaic_on": mosaic_on,
            "round_wall_seconds": finish - started,
            "elapsed_seconds": finish - begin,
            "precision": precision.removeprefix("amp_"),
            "gpu": gpu,
            "n_train": counts,
            "clients": clients,
            **(
                {"training_total": dict(training), "training_peak_memory": dict(peak)}
                if local
                else {}
            ),
            **scores,
        }
        if r < goal:
            _log(log, row)
        r += 1
    return raw, ema.shadow, row, first


def _comparison(fp32, training, precision):
    comparison = {
        "reference_precision": "fp32",
        "training_precision": precision,
        "fp32": fp32,
    }
    if precision == "fp32":
        return comparison | {"training": training}
    training_seconds = training[1]["epoch_wall_seconds"]
    return comparison | {
        "amp": training,
        "speedup_second_epoch": fp32[1]["epoch_wall_seconds"] / training_seconds
        if training_seconds
        else None,
    }


def run_demo_fedavg(
    work,
    vm,
    code,
    commit,
    run_tag="a",
    *,
    time_limit_hours=DEFAULT_TIME_HOURS,
    num_workers=DEFAULT_WORKERS,
    arch=ARCH,
    side=INPUT[0],
    precision=None,
    mosaic=DEFAULT_MOSAIC,
    mosaic_off_epochs=DEFAULT_MOSAIC_OFF_EPOCHS,
    policy_approval_sha256=None,
    loss_box=None,
    scale_min=None,
    seed=None,
    silo=None,
):
    """Without a precision the device picks its mixed precision, as the first demo run did."""
    limit = demo_limits(time_limit_hours, num_workers)
    seed_override = demo_seed_override(seed)
    mosaic_overrides = demo_mosaic_overrides(mosaic, mosaic_off_epochs, ROUNDS * LOCAL_EPOCHS)
    box_override = demo_box_override(loss_box)
    scale_override = demo_scale_override(code, scale_min)
    arch, size, _ = demo_model(arch, side, precision or "amp_bf16")
    output = _run_output(work, run_tag, silo)
    approval = require_demo_approval(work)
    representative = demo_representative(work, policy_approval_sha256)
    weight = local_cache_dir(vm, True).parent / "weights" / f"{arch}.pt"
    digest, length = require_pin(work, weight, arch)
    device, gpu, gpu_class = _require_gpu()
    if precision is None:
        precision = _amp_precision(device)
    else:
        check_precision_device(precision, device)
    cfg = load_config(
        [code / name for name in DEMO_CONFIG_FILES],
        [
            "arm=fedavg",
            f"model.arch={arch}",
            f"model.imgsz=[{size[0]},{size[1]}]",
            f"model.init_file_sha256={canonical_json(digest)}",
            f"runtime.num_workers={num_workers}",
            "data.max_normal_fraction=1.0",
            *mosaic_overrides,
            *box_override,
            *scale_override,
            *seed_override,
        ],
    )
    profile = load_noise_profile(code / "configs/train/e02v2_noise.yaml")
    begin = time.perf_counter()
    combined, val, root = _prepare(work, vm, cfg, approval, profile)
    if silo is not None and (
        len(val) != LOCAL_VAL_COUNT or {item.bucket for item in val} != set(SILOS)
    ):
        raise PermissionError("Local comparison requires the full 691-image, three-silo val")
    datasets = {
        s: FieldNoiseDataset(
            [i for i in combined.items if i.bucket == s],
            cfg,
            combined.rgb_cache,
            profile,
            combined.calibration,
        )
        for s in (SILOS if silo is None else (silo,))
    }
    if any(not ds for ds in datasets.values()):
        raise ValueError(
            "All three approved silos need training images"
            if silo is None
            else "The selected Local silo needs training images"
        )
    for item in combined.items:
        if silo is None or item.bucket == silo:
            combined.rgb_cache.read(item)
    seed_everything(cfg.seed)
    model = build_model(arch, len(CLASSES), cfg.loss, total_epochs=ROUNDS * LOCAL_EPOCHS)
    transfer_backbone(model, weight, digest, approved_asset=(arch, length))
    previous = configure_determinism(cfg.runtime.deterministic)
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        output.mkdir(parents=True, exist_ok=silo is None)
        log_path = output / "rounds.jsonl"
        with log_path.open("x", encoding="utf-8") as log:
            comparison = None
            try:
                comparison = _fp32_probe(model, datasets, cfg, device, log, gpu)
                model.to(device)
                raw, ema, last, first = _fit(
                    model,
                    datasets,
                    val,
                    root,
                    cfg,
                    profile,
                    device,
                    log,
                    begin,
                    precision,
                    gpu,
                    output,
                    limit,
                )
            except SafetyAbort as exc:
                _log(
                    log,
                    {
                        "phase": "stopped",
                        "reason": str(exc),
                        "gpu": gpu,
                        "precision": precision.removeprefix("amp_") if comparison else "fp32",
                    },
                )
                raise
            validation_start = time.perf_counter()
            report = final_weights_report(
                work,
                output,
                model,
                raw,
                ema,
                val,
                root,
                cfg,
                device,
                representative=representative,
            )
            _log(
                log,
                last
                | {
                    "raw_val_map50": report["by_checkpoint"]["raw"]["val"]["map50"],
                    "ema_val_map50": report["by_checkpoint"]["ema"]["val"]["map50"],
                    "final_validation_seconds": time.perf_counter() - validation_start,
                },
            )
        report.update(
            {
                "schema": (
                    "nova508.e02v2.demo-interim-fedavg/v1"
                    if silo is None
                    else "nova508.e02v2.demo-interim-local/v1"
                ),
                "code_commit": commit,
                "run_tag": run_tag,
                "gpu": gpu,
                "gpu_class": gpu_class,
                "arch": arch,
                "input_wh": list(size),
                "precision": precision.removeprefix("amp_"),
                "precision_arg": precision,
                "mosaic": cfg.e02_augment.mosaic,
                "mosaic_off_epochs": cfg.e02_augment.mosaic_off_epochs,
                **({"loss_box": cfg.loss.box} if box_override else {}),
                **({"scale_min": cfg.augment.scale_min} if scale_override else {}),
                **({"seed": cfg.seed} if seed_override else {}),
                "subset_complete": COMPLETE,
                "pretrained_sha256": digest,
                "rounds_planned": ROUNDS,
                "rounds_done": last["round"],
                "time_limit_hours": time_limit_hours,
                "num_workers": num_workers,
                "local_epochs": LOCAL_EPOCHS,
                "wall_seconds": time.perf_counter() - begin,
                "train_images": {s: len(ds) for s, ds in datasets.items()},
                "val_images": len(val),
                **(
                    {
                        "silos": [silo],
                        "val_images_by_silo": dict(Counter(item.bucket for item in val)),
                        "training_total": last["training_total"],
                        "training_peak_memory": last["training_peak_memory"],
                    }
                    if silo is not None
                    else {}
                ),
                "first_epoch_comparison": _comparison(comparison, first, precision),
                "operating_point_rule": "val F1 over 0.25, 0.50, 0.70; higher confidence on ties",
                "round_log": {"path": log_path.name, "sha256": sha256_file(log_path)},
            }
        )
        return publish_bytes(pretty_json_bytes(report), output, "val_report.json", exclusive=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        configure_determinism(previous)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run"))
    for key in ("work", "vm", "code"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--run-tag", default="a")
    p.add_argument("--silos", dest="silo", choices=SILOS, help="train a single Local silo")
    p.add_argument("--arch", choices=ARCHS, default=ARCH)
    p.add_argument("--imgsz", type=int, choices=SIDES, default=INPUT[0])
    p.add_argument("--precision", choices=PRECISIONS, help="default: the device's mixed precision")
    add_demo_arguments(p)
    a = p.parse_args(argv)
    try:
        if a.action == "plan":
            demo_limits(a.time_limit_hours, a.num_workers)
            demo_mosaic_overrides(a.mosaic, a.mosaic_off_epochs, ROUNDS * LOCAL_EPOCHS)
            demo_box_override(a.loss_box)
            demo_scale_override(a.code, a.scale_min)
            demo_seed_override(a.seed)
            demo_model(a.arch, a.imgsz, a.precision or "amp_bf16")
            _run_output(a.work, a.run_tag, a.silo)
            require_demo_approval(a.work)
            demo_representative(a.work, a.policy_approval_sha256)
            reviewed_pin(a.work, a.arch)
            device = _require_gpu()[0]
            if a.precision:
                check_precision_device(a.precision, device)
        else:
            print(
                run_demo_fedavg(
                    a.work,
                    a.vm,
                    a.code,
                    a.commit,
                    a.run_tag,
                    time_limit_hours=a.time_limit_hours,
                    num_workers=a.num_workers,
                    arch=a.arch,
                    side=a.imgsz,
                    precision=a.precision,
                    mosaic=a.mosaic,
                    mosaic_off_epochs=a.mosaic_off_epochs,
                    policy_approval_sha256=a.policy_approval_sha256,
                    loss_box=a.loss_box,
                    scale_min=a.scale_min,
                    seed=a.seed,
                    silo=a.silo,
                ).sha256
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        p.exit(1, redact_mount(str(exc), a.work) + "\n")


if __name__ == "__main__":
    main()

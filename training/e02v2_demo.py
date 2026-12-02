"""Train the approved val-only 640 px demo detector in a Colab GPU runtime."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from training.checkpoint import model_state_sha256, read_checkpoint
from training.config import load_config
from training.data import load_index, select
from training.device import PeakMemory
from training.e02_augment import local_cache_dir
from training.e02_colab import redact_mount
from training.e02v2_arrivals import SILOS
from training.e02v2_benchmark import PRECISIONS, check_precision_device
from training.e02v2_cache import RGBCache
from training.e02v2_colab import CAMPAIGN, PILOT_APPROVAL, _require_gpu, pinned_json
from training.e02v2_eval import size_recall
from training.e02v2_noise import (
    FieldNoiseDataset,
    RoundEMA,
    calibration_from_sessions,
    load_noise_profile,
)
from training.e02v2_policy import representative_weights
from training.e02v2_rounds import _cpu_state, epoch_loader
from training.e02v2_stage import stage_splits
from training.e02v2_weights import require_pin, reviewed_pin
from training.engine import Counters, build_optimizer, train_epochs
from training.evaluate import Detections, coco_map, predict
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import _read_rows
from training.model import build_model, state_bytes, transfer_backbone
from training.postprocess import PostCfg
from training.seed import configure_determinism, seed_everything
from training.store import find_by_sha, publish_bytes

APPROVAL = "e02v2_demo_interim_20261129.json"
APPROVAL_SHA256 = "18262830bc84a008fcc9558e59b894ccf57f978c6b85056db3bc2f81919162da"
SUBSET = "e02_v2_20261129a"
COMPLETE = "cede41994f83364a3e6a0b416eca8825d2fa8b114a02b1379fc586f7571a15e5"
SPLITS = ("train", "val")
ARCH, INPUT, CLASSES = "yolo11s", (640, 640), (302, 303)
ARCHS, SIDES = ("yolo11s", "yolo11m"), (640, 960, 1280)
PLAN, BLOCK, RESERVE = 100, 5, 5 * 60
DEFAULT_TIME_HOURS, DEFAULT_WORKERS = 3.5, 8
DEFAULT_MOSAIC, DEFAULT_MOSAIC_OFF_EPOCHS = 1.0, 10
DEMO_CONFIG_FILES = ("configs/train/base.yaml", "configs/train/e02_v1.yaml")
THRESHOLDS = (0.25, 0.5, 0.7)
BASELINE_ID = "e01-074-20261107-fedavg-seed0"
BASELINE_CHECKPOINT_SHA = "f9f83a1ef5879e745beec6fc12ce173e7327d739e3c74bb8ff536179aff83a13"
BASELINE_STATE_SHA = "73c785f0a6f0438a450f36df90428b5c4ddee08d196184138e067f320dc55fa7"


def require_demo_approval(work, splits=SPLITS):
    if not splits or not set(splits) <= set(SPLITS):
        raise PermissionError("Demo data scope permits train and val exclusively")
    path = work / "approvals" / APPROVAL
    blob = path.read_bytes()
    if sha256_bytes(blob) != APPROVAL_SHA256:
        raise PermissionError("Demo approval checksum differs")
    grant = json.loads(blob)
    if (grant["subset_id"], grant["complete_sha256"], grant["allowed_splits"]) != (
        SUBSET,
        COMPLETE,
        list(SPLITS),
    ):
        raise PermissionError("Demo approval differs from the assigned subset or split scope")
    return path


def _prepare(work, vm, cfg, approval, profile):
    root = stage_splits(work, vm / "subsets", SUBSET, approval, COMPLETE, SPLITS, reuse=True)
    index = load_index(root, cfg.data.scheme, CLASSES)
    train, val = (select(index, split, SILOS) for split in SPLITS)
    if not train or not val:
        raise ValueError("Demo requires nonempty approved training and validation splits")
    fingerprints = {
        row["tar_member"]: row["image_sha256"]
        for row in _read_rows(root / "subset_images.csv")
        if row["split"] == "train"
    }
    cache = RGBCache(
        root, tuple(cfg.model.imgsz), fingerprints, local_cache_dir(vm, True), repair_invalid=True
    )
    dataset = FieldNoiseDataset(train, cfg, cache, profile, calibration_from_sessions([], profile))
    return dataset, val, root


def _predictions(model, items, root, cfg, device, imgsz=None):
    """Predict at the run's input size. The E01 baseline passes its own 640 px input."""
    if not items or any(it.split != "val" for it in items):
        raise PermissionError("Demo scoring accepts only approved validation items")
    return predict(
        model,
        items,
        root=root,
        imgsz=tuple(cfg.model.imgsz) if imgsz is None else imgsz,
        posts=[PostCfg.eval_mode(cfg.eval)],
        device=device,
        batch_size=cfg.budget.batch_size,
    )[0]


def _score(items, predictions, nc, cfg):
    m = coco_map(items, predictions, nc, cfg.eval.max_det_eval)
    operating = {}
    for threshold in THRESHOLDS:
        accepted = {}
        for key, pred in predictions.items():
            keep = pred.scores >= threshold
            accepted[key] = Detections(
                pred.boxes_xyxy[keep], pred.scores[keep], pred.det_index[keep]
            )
        bins = size_recall(items, accepted, cfg.eval.match_iou)
        tp = sum(row["tp"] for row in bins["all"].values())
        fn = sum(row["fn"] for row in bins["all"].values())
        fp = sum(map(len, accepted.values())) - tp
        denominator = 2 * tp + fp + fn
        operating[str(threshold)] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / denominator if denominator else 0.0,
            "size_640": bins,
        }
    selected = max(THRESHOLDS, key=lambda t: (operating[str(t)]["f1"], t))
    return {**m, "operating": operating, "selected_conf": selected, "images": len(items)}


def _baseline(work, items, root, cfg, device):
    directory = work / "checkpoints" / BASELINE_ID
    verified = find_by_sha(directory, "round_0020.pt", BASELINE_CHECKPOINT_SHA)
    path = verified.path if verified else directory / "round_0020.pt"
    if not path.is_file() or sha256_file(path) != BASELINE_CHECKPOINT_SHA:
        return None, "Recorded E01 FedAvg seed-0 checkpoint unavailable or unverified"
    original = read_checkpoint(path)
    state = original["model_state"]
    if model_state_sha256(state) != BASELINE_STATE_SHA:
        return None, "Recorded E01 FedAvg seed-0 state fingerprint differs"
    model = build_model("yolo11n", 1, cfg.loss, total_epochs=100).to(device)
    model.load_state_dict(state, strict=True)
    pred = _predictions(model, items, root, cfg, device, INPUT)
    return _score(items, pred, 1, cfg), None


def demo_limits(time_limit_hours, num_workers):
    seconds = time_limit_hours * 3600
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Time limit must be a positive finite number of hours")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("Number of workers must be a nonnegative integer")
    return seconds


def demo_budget(limit, elapsed, block_wall, val_wall, *, cadence, planned, val_passes):
    """Plan whole blocks after the probe and reserve two final scores plus the E01 score."""
    final_val = 3 * val_wall / val_passes
    # The final block uses the full report in place of its periodic validation.
    available = limit - elapsed - RESERVE - final_val + val_wall
    blocks = math.floor(available / max(block_wall, 1.0))
    if blocks < 2:
        raise ValueError("Time limit cannot fit two more training blocks and final validation")
    return min(planned, cadence * (1 + blocks))


def add_demo_arguments(parser):
    parser.add_argument("--time-limit-hours", type=float, default=DEFAULT_TIME_HOURS)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--mosaic", type=float, default=DEFAULT_MOSAIC, help="use 0 to disable mosaic throughout"
    )
    parser.add_argument("--mosaic-off-epochs", type=int, default=DEFAULT_MOSAIC_OFF_EPOCHS)
    parser.add_argument("--policy-approval-sha256")
    parser.add_argument("--loss-box", type=float, help="box regression loss weight (default: 7.5)")
    parser.add_argument("--scale-min", type=float, help="lower scale bound for E02 image geometry")
    parser.add_argument("--seed", type=int, help="override the demo training seed (default: 0)")


def demo_representative(work, digest):
    if digest is None:
        return None
    plan = pinned_json(work, {"rel": f"approvals/{PILOT_APPROVAL}", "sha256": digest})
    if (plan.get("campaign"), plan.get("phase"), plan.get("subset_complete")) != (
        CAMPAIGN,
        "pilot",
        COMPLETE,
    ):
        raise PermissionError("The representative policy approval identifies another demo dataset")
    return representative_weights(plan)


def demo_mosaic_overrides(mosaic, off_epochs, planned_epochs):
    if not math.isfinite(mosaic) or not 0 <= mosaic <= 1:
        raise ValueError("Mosaic probability must be between 0 and 1")
    if type(off_epochs) is not int or not 0 <= off_epochs <= planned_epochs:
        raise ValueError(f"Mosaic-off epochs must be an integer between 0 and {planned_epochs}")
    return [
        f"e02_augment.mosaic={float(mosaic)}",
        f"e02_augment.mosaic_off_epochs={off_epochs}",
    ]


def demo_box_override(loss_box):
    if loss_box is None:
        return []
    if type(loss_box) not in (int, float) or not math.isfinite(loss_box) or loss_box <= 0:
        raise ValueError("Box loss weight must be positive and finite")
    return [f"loss.box={float(loss_box)}"]


def demo_scale_override(code, scale_min):
    if scale_min is None:
        return []
    if type(scale_min) not in (int, float) or not math.isfinite(scale_min) or scale_min <= 0:
        raise ValueError("Minimum geometry scale must be positive and finite")
    overrides = [f"augment.scale_min={float(scale_min)}"]
    load_config([code / name for name in DEMO_CONFIG_FILES], overrides)
    return overrides


def demo_seed_override(seed):
    if seed is None:
        return []
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Training seed must be an integer from 0 through 2**64 - 1")
    return [f"seed={seed}"]


def replanned_mosaic_until(augment, goal, completed, previous_cutoff):
    cutoff = goal - augment.mosaic_off_epochs
    if cutoff < 0 or (
        augment.mosaic > 0 and min(cutoff, completed) != min(previous_cutoff, completed)
    ):
        raise ValueError(
            "Time limit cannot preserve the requested mosaic-off window; use --mosaic 0 "
            "with the default mosaic-off window to disable mosaic throughout"
        )
    return cutoff


def demo_model(arch, side, precision):
    if arch not in ARCHS or side not in SIDES or precision not in PRECISIONS:
        raise ValueError("Demo model must be an approved architecture, input size and precision")
    return arch, (side, side), precision


def validate_run_tag(run_tag):
    if not isinstance(run_tag, str) or re.fullmatch(r"[a-z0-9]+", run_tag) is None:
        raise ValueError("Run tag must contain only lowercase ASCII letters and digits")


LOCAL_FAMILY = "demo_interim_local"


def validate_demo_tag(family, run_tag):
    if family == LOCAL_FAMILY:
        if run_tag not in {f"local_{silo}" for silo in SILOS}:
            raise ValueError("Local run tag must identify one approved silo")
    else:
        validate_run_tag(run_tag)


def demo_output(work, family, run_tag):
    validate_demo_tag(family, run_tag)
    output = work / "e02v2" / family / run_tag
    if family == LOCAL_FAMILY and any(
        p.is_symlink() for p in (output.parent, output.parent.parent)
    ):
        raise PermissionError("Local run parents must not be symbolic links")
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError("Demo outputs already exist; choose a new run tag")
    return output


def publish_weights(output, prefix, raw, ema):
    names = {kind: f"{prefix}_{kind}.pt" for kind in ("raw", "ema")}
    if any((output / name).exists() for name in names.values()):
        raise FileExistsError(f"Demo checkpoints already exist for {prefix}")
    return {
        kind: publish_bytes(state_bytes(state), output, names[kind], exclusive=True)
        for kind, state in (("raw", raw), ("ema", ema))
    }


def final_weights_report(
    work, output, model, raw, ema, val, root, cfg, device, *, representative=None
):
    files = publish_weights(output, "demo_last", raw, ema)
    scratch_items = [replace(it, boxes=tuple(box for box in it.boxes if box[0] == 0)) for it in val]
    scores = {}
    for kind, state in (("raw", raw), ("ema", ema)):
        model.load_state_dict(state, strict=True)
        detections = _predictions(model, val, root, cfg, device)
        scratch_predictions = {}
        for key, pred in detections.items():
            keep = pred.det_index == 0
            scratch_predictions[key] = Detections(
                pred.boxes_xyxy[keep], pred.scores[keep], pred.det_index[keep]
            )
        scores[kind] = {
            "val": _score(val, detections, len(CLASSES), cfg),
            "scratch": _score(scratch_items, scratch_predictions, 1, cfg),
        }
    raw_map, ema_map = (scores[kind]["val"]["map50"] for kind in ("raw", "ema"))
    selected = representative or (
        "raw" if raw_map is not None and (ema_map is None or raw_map > ema_map) else "ema"
    )
    checkpoints = {
        kind: {
            "path": file.path.name,
            "sha256": file.sha256,
            "format": "plain weights_only state_dict",
            "arch_yaml": f"{cfg.model.arch}.yaml",
            "nc": len(CLASSES),
            "input_wh": tuple(cfg.model.imgsz),
            "aihub_ids_in_output_order": CLASSES,
        }
        for kind, file in files.items()
    }
    e01, missing = _baseline(work, scratch_items, root, cfg, device)
    return {
        "selected_checkpoint": checkpoints[selected]["path"],
        **({"representative_weights": representative} if representative else {}),
        "checkpoints": checkpoints,
        "by_checkpoint": scores,
        "checkpoint": checkpoints[selected],
        "val": scores[selected]["val"],
        "scratch_same_val": {
            "demo": scores[selected]["scratch"],
            "e01_fedavg_seed0": e01,
            "e01_missing_reason": missing,
            "e01_run_id": BASELINE_ID,
        },
    }


def _log_epoch(history, row):
    line = json.dumps(row, ensure_ascii=False)
    history.write(line + "\n")
    history.flush()
    print(line, flush=True)


def _fit(
    model,
    dataset,
    validation,
    root,
    cfg,
    profile,
    device,
    history,
    begin,
    output,
    limit,
    precision="fp32",
):
    ema = RoundEMA(
        {k: v.detach().cpu() for k, v in model.state_dict().items()}, profile["ema_decay"]
    )
    max_epochs = PLAN
    augment = cfg.e02_augment
    dataset.mosaic_until = max_epochs - augment.mosaic_off_epochs
    epoch = 0
    probe_start = time.perf_counter()
    while epoch < max_epochs:
        if epoch % BLOCK == 0:
            optimizer = build_optimizer(model, cfg.optim)
        start = time.perf_counter()
        counter, dropped = Counters(), Counter()
        memory = PeakMemory(device)
        mosaic_on = augment.mosaic > 0 and epoch < dataset.mosaic_until
        train_epochs(
            model,
            loader_for_epoch=partial(epoch_loader, dataset, cfg, device, dropped),
            epochs=[epoch],
            optimizer=optimizer,
            optim_cfg=cfg.optim,
            total_epochs=max_epochs,
            device=device,
            counters=counter,
            memory=memory,
            nan_patience=cfg.runtime.nan_patience,
            precision=precision,
        )
        if counter.optimizer_steps == 0:
            raise RuntimeError("No finite optimizer update in the demo epoch")
        epoch += 1
        if epoch % BLOCK == 0:
            ema.update(model.state_dict(), epoch // BLOCK)
        if epoch % 10 == 0:
            publish_weights(
                output / "snapshots", f"epoch_{epoch:04d}", _cpu_state(model), ema.shadow
            )
        val_map = None
        val_start = time.perf_counter()
        if epoch % BLOCK == 0 and epoch < max_epochs:
            predictions = _predictions(model, validation, root, cfg, device)
            val_map = coco_map(validation, predictions, cfg.model.nc, cfg.eval.max_det_eval)[
                "map50"
            ]
        finish = time.perf_counter()
        elapsed = finish - begin
        if epoch == BLOCK:
            max_epochs = demo_budget(
                limit,
                elapsed,
                finish - probe_start,
                finish - val_start,
                cadence=BLOCK,
                planned=PLAN,
                val_passes=1,
            )
            dataset.mosaic_until = replanned_mosaic_until(
                augment, max_epochs, epoch, dataset.mosaic_until
            )
        row = {
            "epoch": epoch,
            "epoch_goal": max_epochs,
            "mosaic_on": mosaic_on,
            "epoch_wall_seconds": finish - start,
            "elapsed_seconds": elapsed,
            "raw_val_map50": val_map,
            "training": counter.as_dict(),
            "peak_memory": memory.as_dict(),
        }
        if epoch < max_epochs:
            _log_epoch(history, row)
    return ema.shadow, row


def run_demo(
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
    precision="fp32",
    mosaic=DEFAULT_MOSAIC,
    mosaic_off_epochs=DEFAULT_MOSAIC_OFF_EPOCHS,
    policy_approval_sha256=None,
    loss_box=None,
    scale_min=None,
    seed=None,
):
    limit = demo_limits(time_limit_hours, num_workers)
    seed_override = demo_seed_override(seed)
    mosaic_overrides = demo_mosaic_overrides(mosaic, mosaic_off_epochs, PLAN)
    box_override = demo_box_override(loss_box)
    scale_override = demo_scale_override(code, scale_min)
    arch, size, precision = demo_model(arch, side, precision)
    output = demo_output(work, "demo_interim", run_tag)
    approval = require_demo_approval(work)
    representative = demo_representative(work, policy_approval_sha256)
    cache_dir = local_cache_dir(vm, True)
    weight = cache_dir.parent / "weights" / f"{arch}.pt"
    digest, length = require_pin(work, weight, arch)
    device, gpu, gpu_class = _require_gpu()
    check_precision_device(precision, device)
    cfg = load_config(
        [code / name for name in DEMO_CONFIG_FILES],
        [
            f"model.arch={arch}",
            f"model.imgsz=[{size[0]},{size[1]}]",
            f"model.init_file_sha256={json.dumps(digest)}",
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
    dataset, val, root = _prepare(work, vm, cfg, approval, profile)
    seed_everything(cfg.seed if seed is not None else 0)
    model = build_model(arch, len(CLASSES), cfg.loss, total_epochs=PLAN)
    transfer_backbone(model, weight, digest, approved_asset=(arch, length))
    model.to(device)
    old = configure_determinism(cfg.runtime.deterministic)
    old_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        output.mkdir(parents=True, exist_ok=True)
        history_path = output / "epochs.jsonl"
        with history_path.open("x", encoding="utf-8") as history:
            shadow, last = _fit(
                model,
                dataset,
                val,
                root,
                cfg,
                profile,
                device,
                history,
                begin,
                output,
                limit,
                precision=precision,
            )
            validation_start = time.perf_counter()
            scores = final_weights_report(
                work,
                output,
                model,
                _cpu_state(model),
                shadow,
                val,
                root,
                cfg,
                device,
                representative=representative,
            )
            _log_epoch(
                history,
                last
                | {
                    "raw_val_map50": scores["by_checkpoint"]["raw"]["val"]["map50"],
                    "final_validation_seconds": time.perf_counter() - validation_start,
                },
            )
        report = {
            "schema": "nova508.e02v2.demo-interim/v1",
            "code_commit": commit,
            "run_tag": run_tag,
            "gpu": gpu,
            "gpu_class": gpu_class,
            "arch": arch,
            "input_wh": list(size),
            "precision": precision,
            "precision_arg": precision,
            "mosaic": cfg.e02_augment.mosaic,
            "mosaic_off_epochs": cfg.e02_augment.mosaic_off_epochs,
            **({"loss_box": cfg.loss.box} if box_override else {}),
            **({"scale_min": cfg.augment.scale_min} if scale_override else {}),
            **({"seed": cfg.seed} if seed_override else {}),
            "subset_complete": COMPLETE,
            "pretrained_sha256": digest,
            "epochs_planned": PLAN,
            "epochs_done": last["epoch"],
            "time_limit_hours": time_limit_hours,
            "num_workers": num_workers,
            "wall_seconds": time.perf_counter() - begin,
            "train_images": len(dataset),
            "val_images": len(val),
            "operating_point_rule": "val F1 over 0.25, 0.50, 0.70; higher confidence on ties",
            "epoch_log": {"path": history_path.name, "sha256": sha256_file(history_path)},
            **scores,
        }
        return publish_bytes(pretty_json_bytes(report), output, "val_report.json", exclusive=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_tf32
        configure_determinism(old)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run"))
    for key in ("work", "vm", "code"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--run-tag", default="a")
    p.add_argument("--arch", choices=ARCHS, default=ARCH)
    p.add_argument("--imgsz", type=int, choices=SIDES, default=INPUT[0])
    p.add_argument("--precision", choices=PRECISIONS, default="fp32")
    add_demo_arguments(p)
    a = p.parse_args(argv)
    try:
        if a.action == "plan":
            demo_limits(a.time_limit_hours, a.num_workers)
            demo_mosaic_overrides(a.mosaic, a.mosaic_off_epochs, PLAN)
            demo_box_override(a.loss_box)
            demo_scale_override(a.code, a.scale_min)
            demo_seed_override(a.seed)
            demo_model(a.arch, a.imgsz, a.precision)
            demo_output(a.work, "demo_interim", a.run_tag)
            require_demo_approval(a.work)
            demo_representative(a.work, a.policy_approval_sha256)
            reviewed_pin(a.work, a.arch)
            check_precision_device(a.precision, _require_gpu()[0])
        else:
            print(
                run_demo(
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
                ).sha256
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        p.exit(1, redact_mount(str(exc), a.work) + "\n")


if __name__ == "__main__":
    main()

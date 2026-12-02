"""Measure a candidate's batch limit, loader rates and one epoch on H100, A100 or L4."""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from itertools import islice
from pathlib import Path

import torch
import yaml

from training.config import load_config
from training.data import collate, load_index, make_loader, select
from training.device import PeakMemory, resolve_device, synchronize
from training.e02_augment import local_cache_dir
from training.e02_colab import redact_mount
from training.e02_subset import require_training_subset
from training.e02v2_cache import RGBCache, V2DetectionDataset
from training.e02v2_policy import (
    benchmark_mosaic,
    policy_identity,
    training_tuning,
    training_tuning_overrides,
)
from training.e02v2_stage import stage_splits
from training.e02v2_weights import require_pin
from training.engine import Counters, build_optimizer, train_epochs
from training.hashing import pretty_json_bytes, sha256_file
from training.importer import _read_rows
from training.model import build_model, transfer_backbone
from training.paths import load_approval
from training.seed import configure_determinism
from training.store import publish_bytes

CANDIDATES = {
    "11s-960": ("yolo11s", 960),
    "11m-960": ("yolo11m", 960),
    "11m-1280": ("yolo11m", 1280),
}
ALL_CANDIDATES = {"11s-640": ("yolo11s", 640), **CANDIDATES}
CANDIDATE_OPT_IN = "include_11s_640"
OVERLAY_SHA256 = "3d2cb373cc3b6c469d9c11f4b77fcb3e5d92fccb6e82aa8c9ad859d09adaf246"
GPU_TYPES = ("H100", "A100", "L4")
PRECISIONS = ("fp32", "amp_bf16")


def includes_640(plan):
    enabled = plan.get(CANDIDATE_OPT_IN, False)
    if type(enabled) is not bool:
        raise ValueError(f"{CANDIDATE_OPT_IN} must be a boolean")
    return enabled


def approved_candidates(plan):
    return ALL_CANDIDATES if includes_640(plan) else CANDIDATES


def _check_benchmark_approval_path(work, approval):
    if approval.parent != work / "approvals" or not approval.name.startswith("e02v2_"):
        raise ValueError("A new integrated benchmark approval is required")


def benchmark_arch(work, approval, candidate):
    """Resolve the official asset before fetching. The new candidate requires prior approval."""
    if candidate in CANDIDATES:
        return CANDIDATES[candidate][0]
    _check_benchmark_approval_path(work, approval)
    load_approval(approval)
    candidates = approved_candidates(yaml.safe_load(approval.read_bytes()))
    if candidate not in candidates:
        raise PermissionError("Candidate is not enabled by the benchmark approval")
    return candidates[candidate][0]


def check_precision_device(precision, device):
    if precision not in PRECISIONS:
        raise ValueError("Integrated precision must be fp32 or amp_bf16")
    if precision == "amp_bf16" and device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("Approved amp_bf16 requires native BF16 support")


def benchmark_gpu_class(name):
    match = re.search(r"\b(H100|A100|L4)\b", name)
    if match is None:
        raise ValueError("Candidate measurement requires H100, A100 or L4")
    return match[1].lower()


def _publish_report(work, report):
    candidate, gpu_class = report["candidate"], report["gpu_class"]
    amp = report.get("precision") == "amp_bf16"
    run_suffix = "-amp-bf16" if amp else ""
    file_suffix = "_amp_bf16" if amp else ""
    report = {**report, "run_id": f"e02v2-bench-{candidate}-{gpu_class}{run_suffix}"}
    pub = publish_bytes(
        pretty_json_bytes(report),
        work / "e02v2" / "status",
        f"benchmark_{candidate}_{gpu_class}{file_suffix}.json",
    )
    return {**report, "report": pub.path.name, "report_sha256": pub.sha256}


def largest_batch(limit, probe):
    """Find the largest feasible integer batch, up to the dataset length."""
    if limit < 1:
        raise ValueError("Training set contains no images")
    trace = []

    def fits(batch):
        ok = probe(batch)
        trace.append({"batch": batch, "fits": ok})
        return ok

    low, high = 0, 1
    while fits(high):
        low = high
        if low == limit:
            return low, trace
        high = min(2 * low, limit)
    if not low:
        raise RuntimeError("One image does not fit into GPU memory")
    while high - low > 1:
        mid = (high + low) // 2
        if fits(mid):
            low = mid
        else:
            high = mid
    return low, trace


def _loader(dataset, batch, workers, epoch):
    return make_loader(
        dataset,
        batch,
        seed=0,
        stream="pooled",
        epoch=epoch,
        shuffle=True,
        num_workers=workers,
        include_epoch=True,
        pin_memory=True,
        prefetch_factor=1 if workers else None,
        timeout=120 if workers else 0,
    )


def _worker_rates(dataset, batch):
    rates = []
    for workers in (0, 2, 4, 8):
        start = time.perf_counter()
        try:
            samples = sum(b["img"].shape[0] for b in islice(_loader(dataset, batch, workers, 0), 8))
        except (OSError, RuntimeError) as exc:
            rates.append({"workers": workers, "error_type": type(exc).__name__})
            continue
        rates.append(
            {
                "workers": workers,
                "samples": samples,
                "samples_per_second": samples / (time.perf_counter() - start),
            }
        )
    best = max(
        (r for r in rates if "samples_per_second" in r), key=lambda r: r["samples_per_second"]
    )
    return best["workers"], rates


def _train(model, batches, cfg, device, precision):
    memory = PeakMemory(device)
    counters = Counters()
    train_epochs(
        model,
        loader_for_epoch=lambda _epoch: batches,
        epochs=(0,),
        optimizer=build_optimizer(model, cfg.optim),
        optim_cfg=cfg.optim,
        total_epochs=10,
        device=device,
        counters=counters,
        memory=memory,
        precision=precision,
        stop_on_nonfinite_loss=True,
    )
    return counters.as_dict(), memory.as_dict()


def _measure(dataset, cfg, device, new_model, precision):
    dense = sorted(range(len(dataset)), key=lambda idx: -len(dataset.items[idx].boxes))

    def probe(batch):
        try:
            # A second update probes peak including optimizer momentum allocated on step one.
            frames = collate([dataset[(idx, idx, 0)] for idx in dense[:batch]])
            _train(new_model().to(device), [frames, frames], cfg, device, precision)
        except torch.OutOfMemoryError:
            fitted = False
        else:
            fitted = True
        gc.collect()
        torch.cuda.empty_cache()
        return fitted

    batch, trace = largest_batch(len(dataset), probe)
    workers, rates = _worker_rates(dataset, batch)
    model = new_model().to(device)
    warm = next(iter(_loader(dataset, batch, 0, 0)))
    _train(model, [warm], cfg, device, precision)
    del model, warm
    torch.cuda.empty_cache()

    model = new_model().to(device)
    synchronize(device)
    started = time.perf_counter()
    counters, peak = _train(model, _loader(dataset, batch, workers, 0), cfg, device, precision)
    wall = time.perf_counter() - started
    if counters["samples_processed"] != len(dataset) or counters["skipped_nonfinite_steps"]:
        raise ValueError("The measurement did not complete a finite training epoch")
    return {
        "physical_batch": batch,
        "batch_probe": trace,
        "workers": workers,
        "worker_probe": rates,
        "epoch_wall_seconds": wall,
        "samples_per_second": counters["samples_processed"] / wall,
        "counters": counters,
        "peak_memory": peak,
        "precision": precision,
    }


def run_candidate(
    work,
    vm_root,
    code_dir,
    code_commit,
    candidate,
    subset_id,
    approval,
    overlay,
    *,
    precision,
    units_before=None,
    units_after=None,
):
    _check_benchmark_approval_path(work, approval)
    granted = load_approval(approval)
    if granted.subset_id != subset_id or subset_id != Path(subset_id).name:
        raise ValueError("Approval names a different AI Hub subset")
    plan = yaml.safe_load(approval.read_bytes())
    candidates = approved_candidates(plan)
    if candidate not in candidates:
        raise PermissionError("Candidate is not enabled by the benchmark approval")
    arch, size = candidates[candidate]
    device = resolve_device("cuda")
    gpu = torch.cuda.get_device_name(device)
    gpu_class = benchmark_gpu_class(gpu)
    check_precision_device(precision, device)
    cache_dir = local_cache_dir(vm_root, True)
    weight = vm_root / "weights" / f"{arch}.pt"
    digest, nbytes = require_pin(work, weight, arch)
    if sha256_file(overlay) != OVERLAY_SHA256:
        raise ValueError("The benchmark requires the reviewed W1 training exclusion overlay")
    protocol = policy_identity(plan)
    tuning = training_tuning(protocol.get("training_policy", {}))
    mosaic = benchmark_mosaic(plan)
    mosaic_overrides = [f"e02_augment.mosaic={mosaic}"] if protocol else []

    cfg = load_config(
        [
            code_dir / "configs/train/base.yaml",
            code_dir / "configs/train/e02_v1.yaml",
            code_dir / "configs/train/e02_pooled.yaml",
            overlay,
        ],
        [
            f"model.arch={arch}",
            f"model.imgsz=[{size},{size}]",
            f"model.init_file_sha256={json.dumps(digest)}",
            "budget.rounds=2",
            "e02_augment.mosaic_off_epochs=0",
            *mosaic_overrides,
            *training_tuning_overrides(tuning),
        ],
    )
    root = stage_splits(
        work, vm_root / "subsets", subset_id, approval, granted.complete_sha256, ("train",)
    )
    require_training_subset(root, cfg, "approved")
    index = load_index(root, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude)
    items = select(index, "train", cfg.data.silos)
    fingerprints = {
        row["tar_member"]: row["image_sha256"]
        for row in _read_rows(root / "subset_images.csv")
        if row["split"] == "train"
    }
    cache = RGBCache(root, cfg.model.imgsz, fingerprints, cache_dir)
    start = time.perf_counter()
    for item in items:
        cache.read(item)
    cache_s = time.perf_counter() - start
    cache_paths = {cache.entry(item)[0] for item in items}
    cache_bytes = sum(p.stat().st_size for p in cache_paths)

    def fresh():
        return build_model(arch, cfg.model.nc, cfg.loss, total_epochs=10)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        initial = fresh()
        transfer_backbone(initial, weight, digest, approved_asset=(arch, nbytes))
    state = initial.state_dict()

    def new_model():
        model = fresh()
        model.load_state_dict(state)
        return model

    old_determinism = configure_determinism(cfg.runtime.deterministic)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        result = _measure(V2DetectionDataset(items, cfg, cache), cfg, device, new_model, precision)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        configure_determinism(old_determinism)
    report = {
        "schema": "nova508.e02v2.candidate_benchmark/v1",
        "candidate": candidate,
        "code_commit": code_commit,
        "gpu": gpu,
        "gpu_class": gpu_class,
        "weight_sha256": digest,
        "weight_bytes": nbytes,
        "subset_complete": granted.complete_sha256,
        "assembly_input_overlay_sha256": sha256_file(overlay),
        "train_images": len(items),
        "cache_prepare_seconds": cache_s,
        "cache_bytes": cache_bytes,
        "measurement_scope": "AI Hub v2 train only; E02 mosaic geometry with high-resolution cache",
        "units_before": units_before,
        "units_after": units_after,
        "deterministic": cfg.runtime.deterministic,
        "tf32": False,
        **({CANDIDATE_OPT_IN: True} if candidate not in CANDIDATES else {}),
        **({"mosaic": mosaic} if protocol else {}),
        **({"training_tuning": tuning} if tuning else {}),
        **result,
    }
    return _publish_report(work, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "vm-root", "code-dir", "approval", "overlay"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--candidate", required=True, choices=ALL_CANDIDATES)
    parser.add_argument("--subset-id", required=True)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    for field in ("before", "after"):
        parser.add_argument(f"--units-{field}", type=float)
    args = vars(parser.parse_args(argv))
    try:
        print(json.dumps(run_candidate(**args)))
    except (OSError, ValueError, RuntimeError) as exc:
        project = args["work"].parent
        parser.exit(
            1, redact_mount(str(exc), args["work"]).replace(str(project), "<drive-project>") + "\n"
        )


if __name__ == "__main__":
    main()

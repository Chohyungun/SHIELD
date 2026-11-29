"""E02 Colab run guards and the preregistered 20-epoch validation check."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from training.checkpoint import round_metrics_name
from training.hashing import pretty_json_bytes
from training.store import find_complete, publish_bytes

E01_POOLED_SEED0 = "e01-074-20261107-pooled-seed0"
E01_EPOCH20_SHA256 = "e1d8080b114d6f9a55f9854b1b3a89232cada4dbf3b9af8b94a80db8da568cd2"
SILOS = ("s1", "s2", "s3")
TRAIN_GPU = re.compile(r"\b(A100|L4|T4)\b")
ACCOUNT_ADDRESS = re.compile(r"[-+.\w]+@[-.\w]+\.[A-Za-z]{2,}")
PARALLEL_STOP_NAME = "epoch20_stop.json"


def redact_mount(text, work):
    root = Path(work)
    for path in dict.fromkeys((root, root.resolve())):
        text = text.replace(str(path), "nova508_work")
        text = text.replace(json.dumps(str(path))[1:-1], "nova508_work")
    return ACCOUNT_ADDRESS.sub("[account]", text)


def _metric(work, run_id, round_number):
    published = find_complete(work / "runs" / run_id, round_metrics_name(round_number))
    if published is None:
        raise ValueError(f"Missing committed validation metrics for {run_id} round {round_number}")
    obj = json.loads(published.path.read_bytes())
    return obj, published.sha256


def _mean_val(obj, *, e01):
    if obj["epochs_done"] != 20:
        raise ValueError("Expected global epoch 20 validation")
    silos = obj["val"]["per_silo"]
    if set(silos) != set(SILOS):
        raise ValueError("Expected validation metrics for all three silos")
    vals = {s: silos[s]["map50"] if e01 else silos[s]["map50_per_class"][0] for s in SILOS}
    if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in vals.values()):
        raise ValueError("Missing or invalid scratch AP50 at global epoch 20")
    return sum(vals.values()) / len(SILOS), vals


def epoch20_check(work, run_id):
    base, base_sha = _metric(work, E01_POOLED_SEED0, 20)
    if base_sha != E01_EPOCH20_SHA256:
        raise ValueError("E01 epoch-20 validation metrics differ from their pinned SHA-256")
    current, current_sha = _metric(work, run_id, 4)
    old_map, _ = _mean_val(base, e01=True)
    observed, by_silo = _mean_val(current, e01=False)
    return {
        "baseline_metrics_sha256": base_sha,
        "metrics_sha256": current_sha,
        "scratch_ap50_by_silo": by_silo,
        "scratch_ap50_mean": observed,
        "threshold": old_map / 2,
        "passed": observed >= old_map / 2,
    }


def shared_stop_marker(work, campaign, run_id):
    if not re.fullmatch(r"e02-[a-zA-Z0-9][a-zA-Z0-9._-]*", campaign) or not run_id.startswith(
        campaign + "-"
    ):
        raise ValueError("Parallel E02 run IDs must share the approved campaign prefix")
    return Path(work) / "e02_control" / campaign / PARALLEL_STOP_NAME


def publish_parallel_stop(marker, run_id, validation):
    if validation["passed"]:
        raise ValueError("The epoch-20 criterion passed")
    return publish_bytes(
        pretty_json_bytes(
            {
                "run_id": run_id,
                "reason": "epoch20_scratch_ap50_below_threshold",
                "validation": validation,
            }
        ),
        marker.parent,
        marker.name,
        exclusive=True,
    )


def validate_training_session(cfg, env, work, run_id, stop_after_round):
    if not re.fullmatch(r"e02-[a-zA-Z0-9][a-zA-Z0-9._-]*", run_id):
        raise ValueError("E02 run IDs must start with e02-")
    if (
        cfg.runtime.device != "cuda"
        or not env["cuda_available"]
        or len(env["gpu"] or []) != 1
        or not TRAIN_GPU.search(env["gpu"][0].split(",")[0])
    ):
        raise ValueError("E02 training requires a single A100, L4, or T4 GPU")
    if cfg.arm not in ("pooled", "fedavg") or cfg.seed not in (0, 1, 2):
        raise ValueError("E02 requires Pooled or FedAvg and seed 0, 1, or 2")
    if (cfg.budget.local_epochs, cfg.budget.rounds, cfg.budget.batch_size) != (5, 20, 16):
        raise ValueError("E02 training requires 5 epochs per round, 20 rounds, batch size 16")
    if stop_after_round is not None and not 1 <= stop_after_round <= cfg.budget.rounds:
        raise ValueError("E02 stop_after_round must be within the training budget")
    if cfg.arm == "pooled" and cfg.seed == 0 and (stop_after_round is None or stop_after_round > 4):
        check = epoch20_check(work, run_id)
        if not check["passed"]:
            raise ValueError(
                "E02 Pooled seed 0 stopped at the preregistered epoch-20 val threshold"
            )
        return check
    return None

"""Normalize the integrated learning policy before it reaches an arm or seed."""

from __future__ import annotations

import math
from sys import float_info

from training.hashing import canonical_json, sha256_bytes

DEFAULT_POLICY = {"mosaic": 1.0, "mosaic_off_epochs": 10, "ema_decay": 0.9}
TRAIN_ROUNDS, PILOT_ROUNDS, EPOCHS_PER_ROUND = 40, 2, 5
WEIGHT_BASES = ("ema", "raw")
TRAINING_TUNING_PATHS = {"loss_box": "loss.box", "scale_min": "augment.scale_min"}
MAX_E02_SCALE = 1.5  # Fixed upper scale in configs/train/e02_v1.yaml.


def validate_ema_decay(value):
    if type(value) not in (int, float) or not 0 <= value <= 0.9:
        raise ValueError("EMA decay must be in [0, 0.9]")
    return float(value)


def training_policy(plan):
    settings = plan.get("training_policy", {})
    fields = {*DEFAULT_POLICY, "mosaic_off_scope", *TRAINING_TUNING_PATHS}
    if not isinstance(settings, dict) or settings.keys() - fields:
        raise ValueError("Training policy has unknown settings")
    policy = DEFAULT_POLICY | settings
    scope = policy.pop("mosaic_off_scope", "run")
    if scope not in ("run", "stage"):
        raise ValueError("Mosaic-off scope must be run or stage")
    if scope == "stage":
        policy["mosaic_off_scope"] = scope
    p, n = policy["mosaic"], policy["mosaic_off_epochs"]
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("Mosaic probability must be in [0, 1]")
    limit = TRAIN_ROUNDS * EPOCHS_PER_ROUND // (2 if scope == "stage" else 1)
    if type(n) is not int or not 0 <= n <= limit:
        raise ValueError(f"Mosaic-off epochs must be an integer in [0, {limit}]")
    for key, maximum in (("loss_box", float_info.max), ("scale_min", MAX_E02_SCALE)):
        if key in policy:
            value = policy[key]
            if type(value) not in (int, float) or not 0 < value <= maximum:
                raise ValueError(f"Training policy {key} must be positive and at most {maximum:g}")
            policy[key] = float(value)
    return policy | {"mosaic": float(p), "ema_decay": validate_ema_decay(policy["ema_decay"])}


def representative_weights(plan):
    if "representative_weights" not in plan:
        return None
    basis = plan["representative_weights"]
    if basis not in WEIGHT_BASES:
        raise ValueError("Representative weights must be ema or raw")
    return basis


def policy_identity(plan):
    policy = training_policy(plan)
    basis = representative_weights(plan)
    if policy == DEFAULT_POLICY and basis is None:
        return {}
    declared_basis = {"representative_weights": basis} if basis is not None else {}
    return {
        "training_policy": policy,
        **declared_basis,
        "training_policy_sha256": sha256_bytes(canonical_json(policy | declared_basis).encode()),
    }


def training_tuning(policy):
    """Read optional settings from an already normalized common policy."""
    return {key: policy[key] for key in TRAINING_TUNING_PATHS if key in policy}


def training_tuning_overrides(tuning):
    return [f"{TRAINING_TUNING_PATHS[key]}={value}" for key, value in tuning.items()]


def mosaic_off_epochs(plan, phase):
    off = training_policy(plan)["mosaic_off_epochs"]
    return math.ceil(off * PILOT_ROUNDS / TRAIN_ROUNDS) if phase == "pilot" else off


def benchmark_mosaic(plan):
    """Match the mosaic distribution in the first pilot epoch."""
    policy = training_policy(plan)
    scope = policy.get("mosaic_off_scope", "run")
    first_window = PILOT_ROUNDS * EPOCHS_PER_ROUND // (2 if scope == "stage" else 1)
    if mosaic_off_epochs(plan, "pilot") == first_window:
        return 0.0
    return policy["mosaic"]

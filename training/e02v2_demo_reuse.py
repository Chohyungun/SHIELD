"""Inventory FedAvg g snapshots and score a fixed late raw weight average on val."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from pathlib import Path

import torch

from training import e02v2_demo as demo
from training.e02_colab import redact_mount
from training.e02v2_demo_core_misses import IOU, NMS_BASELINE, SCORE_FLOOR, diagnostic_grid
from training.e02v2_demo_diagnosis import (
    _read_local_artifact,
    prepare_validation,
    read_run_report,
    validation_predictions,
    validation_runtime,
)
from training.e02v2_rounds import _cpu_state, aggregate_round
from training.hashing import pretty_json_bytes, sha256_bytes
from training.store import COMPLETE_SUFFIX, SHA_SUFFIX, publish_bytes

RESULT = "late_raw_average_val.json"
SOURCE_ROUNDS = (16, 18, 20)


def _receipt(path):
    if path.is_symlink() or not path.is_file():
        return None
    try:
        marker = json.loads(_read_local_artifact(path.with_name(path.name + COMPLETE_SUFFIX)))
        sidecar = _read_local_artifact(path.with_name(path.name + SHA_SUFFIX))
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict):
        return None
    digest = marker.get("sha256")
    size = path.stat().st_size
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or marker.get("name") != path.name
        or marker.get("size") != size
        or sidecar != f"{digest}  {path.name}\n".encode()
    ):
        return None
    return {"sha256": digest, "size": size}


def _snapshot_inventory(directory):
    if directory.is_symlink():
        raise PermissionError("Snapshot directory must not be a symbolic link")
    return {
        f"round_{number:04d}_{kind}.pt": _receipt(directory / f"round_{number:04d}_{kind}.pt")
        for number in range(2, SOURCE_ROUNDS[-1] + 1, 2)
        for kind in ("raw", "ema")
    }


def _read_snapshot(path, receipt):
    payload = _read_local_artifact(path)
    if len(payload) != receipt["size"] or sha256_bytes(payload) != receipt["sha256"]:
        raise PermissionError(f"Snapshot bytes differ from their receipt: {path.name}")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def run(work, vm, code):
    output, report_bytes, report = read_run_report(work, "demo_interim_fedavg", "g")
    if os.path.lexists(output / RESULT):
        raise FileExistsError(f"Diagnostic output already exists: {RESULT}")
    demo.require_demo_approval(work)
    if (
        report.get("split", "val") != "val"
        or report.get("subset_complete") != demo.COMPLETE
        or report.get("rounds_done") != SOURCE_ROUNDS[-1]
        or report.get("input_wh") != [640, 640]
    ):
        raise PermissionError("Expected the approved 640 FedAvg g 20-round run")
    directory = output / "snapshots"
    inventory = _snapshot_inventory(directory)
    names = [f"round_{number:04d}_raw.pt" for number in SOURCE_ROUNDS[:-1]]
    result = {
        "schema": "nova508.e02v2.demo-late-raw-average/v1",
        "split": "val",
        "family": "demo_interim_fedavg",
        "run_tag": "g",
        "val_report_sha256": sha256_bytes(report_bytes),
        "subset_complete": demo.COMPLETE,
        "status": "inventory_only",
        "snapshot_receipts": inventory,
        "source_rounds": list(SOURCE_ROUNDS),
        "final_raw_sha256": report["checkpoints"]["raw"]["sha256"],
        "missing_inputs": [name for name in names if inventory[name] is None],
    }
    if not result["missing_inputs"]:
        root, val, cfg, device, gpu = prepare_validation(work, vm, code, report, splits=("val",))
        if (cfg.eval.match_iou, cfg.eval.conf_eval, cfg.eval.nms_iou) != (
            IOU,
            SCORE_FLOOR,
            NMS_BASELINE[1],
        ):
            raise ValueError("Late average requires the canonical evaluation settings")

        def predict_average(model, val, root, cfg, device):
            states = [
                _cpu_state(model),
                *(_read_snapshot(directory / name, inventory[name]) for name in names),
            ]
            final = states[0]
            if any(
                state.keys() != final.keys()
                or any(
                    (state[k].shape, state[k].dtype) != (v.shape, v.dtype) for k, v in final.items()
                )
                for state in states[1:]
            ):
                raise ValueError("Late snapshots have a different model state layout")
            model.load_state_dict(aggregate_round(states, [1] * len(states)), strict=True)
            return demo._predictions(model, val, root, cfg, device)

        with validation_runtime(cfg):
            ((_, predictions),) = validation_predictions(
                output, report, val, root, cfg, device, kinds=("raw",), predictor=predict_average
            )
        result.update(
            status="scored",
            gpu=gpu,
            val_images=len(val),
            val_gt_boxes=sum(len(item.boxes) for item in val),
            match_iou=IOU,
            nms_iou=NMS_BASELINE[1],
            score_floor=SCORE_FLOOR,
            averaging="equal weights for floating state; use final raw buffers for integers",
            **diagnostic_grid(val, [predictions]),
        )
    pub = publish_bytes(pretty_json_bytes(result), output, RESULT, exclusive=True)
    return pub.sha256, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vm", "code"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        digest, result = run(args.work, args.vm, args.code)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")
    available = [name for name, pin in result["snapshot_receipts"].items() if pin is not None]
    print("LATE_RAW_FILE", RESULT, digest)
    print(
        "LATE_RAW_INVENTORY",
        json.dumps({"available": available, "missing_for_average": result["missing_inputs"]}),
    )
    if result["status"] == "scored":
        for row in result["rows"]:
            print(
                "LATE_RAW",
                row["confidence"],
                f"tp/fp/fn {row['tp']}/{row['fp']}/{row['fn']}",
                "f1",
                row["f1"],
                "photo_equal",
                row["photo"]["action_match_rate"],
                "normal_fp",
                row["photo"]["counts"].get("normal_detections", 0),
            )
    print("LATE_RAW_DONE demo_interim_fedavg g", result["status"])


if __name__ == "__main__":
    main()

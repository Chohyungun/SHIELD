"""Sweep confidence thresholds for the two frozen demo checkpoints on approved val."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from training import e02v2_demo as demo
from training.e02_colab import redact_mount
from training.e02v2_arrivals import SILOS
from training.e02v2_demo_diagnosis import (
    FAMILIES,
    prepare_validation,
    read_run_report,
    validation_predictions,
    validation_runtime,
)
from training.e02v2_eval import DIAGNOSIS_NAMES, photo_level, size_recall
from training.evaluate import Detections
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file

REPORT = "confidence_sweep_val.json"
THRESHOLDS = tuple(step / 20 for step in range(1, 11))
DIAGNOSTIC_IOU = 0.3
TARGET_RECALL = 0.90


def local_sweep_summary(rows):
    def scored(row):
        boxes = row["primary"]["boxes"]
        tp, fp, fn = (boxes[k] for k in ("tp", "fp", "fn"))
        return {
            "confidence": row["confidence"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": _ratio(2 * tp, 2 * tp + fp + fn) or 0.0,
        }

    scores = [scored(row) for row in rows]
    return {
        "fixed_025": next(row for row in scores if row["confidence"] == 0.25),
        "grid_max": max(scores, key=lambda row: (row["f1"], row["confidence"])),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _boxes(bins, predicted):
    tp = sum(b["tp"] for b in bins.values())
    gt = sum(b["gt"] for b in bins.values())
    return {
        "tp": tp,
        "fp": predicted - tp,
        "fn": gt - tp,
        "precision": _ratio(tp, predicted),
        "recall": _ratio(tp, gt),
    }


def _at_iou(val, accepted, predicted, classes, iou, defect_photos):
    sizes = size_recall(val, accepted, iou, include_photo_hits=True)
    return {
        "iou": iou,
        "boxes": _boxes(sizes["all"], sum(predicted.values())),
        "by_category": {
            DIAGNOSIS_NAMES[c]: _boxes(sizes["by_class"].get(str(c), {}), predicted[c])
            for c in classes
        },
        "size_640": sizes["all"],
        "defect_photo_any_match_rate": _ratio(sizes["defect_photo_hits"], defect_photos),
    }


def sweep(val, predictions, classes, match_iou):
    rows = []
    for conf in THRESHOLDS:
        accepted = {}
        predicted = Counter()
        for key, det in predictions.items():
            keep = det.scores >= conf
            classes_kept = det.det_index[keep]
            accepted[key] = Detections(det.boxes_xyxy[keep], det.scores[keep], classes_kept)
            predicted.update(classes_kept.tolist())
        photo = photo_level(val, accepted, conf, classes)
        defect_photos = photo["counts"].get("defect_photos", 0)
        nothing_detected = photo["counts"].get("defect_nothing_detected", 0)
        photo["defect_photo_any_detection_rate"] = _ratio(
            defect_photos - nothing_detected, defect_photos
        )
        rows.append(
            {
                "confidence": conf,
                "primary": _at_iou(val, accepted, predicted, classes, match_iou, defect_photos),
                "diagnostic_iou_0_30": _at_iou(
                    val, accepted, predicted, classes, DIAGNOSTIC_IOU, defect_photos
                ),
                "photo": photo,
            }
        )
    meeting_target = [
        row
        for row in rows
        if (recall := row["primary"]["boxes"]["recall"]) is not None and recall >= TARGET_RECALL
    ]
    return {
        "highest_confidence_at_target": meeting_target[-1]["confidence"]
        if meeting_target
        else None,
        "rows": rows,
    }


def run(work, vm, code, family, run_tag):
    output, report_bytes, report = read_run_report(work, family, run_tag)
    destination = output / REPORT
    if os.path.lexists(destination):
        raise FileExistsError(f"Sweep already has an output file: {destination.name}")
    root, val, cfg, device, gpu = prepare_validation(work, vm, code, report, splits=("val",))
    classes = tuple(range(len(demo.CLASSES)))
    local = family == demo.LOCAL_FAMILY
    local_results = {}
    with validation_runtime(cfg):
        weights = {}
        kinds = {"kinds": ("raw",)} if local else {}
        for name, predictions in validation_predictions(
            output, report, val, root, cfg, device, **kinds
        ):
            weights[name] = {
                "checkpoint_sha256": report["checkpoints"][name]["sha256"],
                **sweep(val, predictions, classes, cfg.eval.match_iou),
            }
            if local:
                for silo in SILOS:
                    items = [item for item in val if item.bucket == silo]
                    preds = {item.image_key: predictions[item.image_key] for item in items}
                    rows = sweep(items, preds, classes, cfg.eval.match_iou)["rows"]
                    local_results[silo] = {"val_images": len(items), **local_sweep_summary(rows)}
    result = {
        "schema": "nova508.e02v2.demo-confidence-sweep/v1",
        "family": family,
        "run_tag": run_tag,
        "training_code_commit": report["code_commit"],
        "val_report_sha256": sha256_bytes(report_bytes),
        "subset_complete": demo.COMPLETE,
        "arch": cfg.model.arch,
        "input_wh": list(cfg.model.imgsz),
        "gpu": gpu,
        "split": "val",
        "val_images": len(val),
        "target_box_recall": TARGET_RECALL,
        "primary_iou": cfg.eval.match_iou,
        "definitions": {
            "diagnostic_iou_0_30": "IoU 0.30 is a localization diagnostic only, never a headline result or threshold selection basis.",
            "highest_confidence_at_target": "Highest grid confidence with overall box recall >= 0.90 at primary IoU, or null if none.",
            "action_match_rate": "Exact detected and labeled category sets. Does not depend on IoU.",
            "defect_photo_any_detection_rate": "Share of defect photos with any detection, irrespective of class or IoU.",
            "defect_photo_any_match_rate": "Share of defect photos with at least one same-class matched box at this IoU.",
        },
        "weights": weights,
        **(
            {
                "raw_summary": local_sweep_summary(weights["raw"]["rows"]),
                "raw_by_val_silo": local_results,
            }
            if local
            else {}
        ),
    }
    payload = pretty_json_bytes(result)
    with destination.open("xb") as file:
        file.write(payload)
    digest = sha256_bytes(payload)
    if sha256_file(destination) != digest:
        raise OSError("Validation sweep checksum differs after writing")
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vm", "code"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--family", choices=(*FAMILIES, demo.LOCAL_FAMILY), required=True)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args(argv)
    try:
        print(run(args.work, args.vm, args.code, args.family, args.run_tag))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")


if __name__ == "__main__":
    main()

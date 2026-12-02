"""Decompose unmatched validation boxes for a completed demo's selected checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from training import e02v2_demo as demo
from training.e02_colab import redact_mount
from training.e02v2_demo_diagnosis import (
    CHECKPOINT_NAMES,
    FAMILIES,
    prepare_validation,
    read_run_report,
    validation_predictions,
    validation_runtime,
)
from training.e02v2_eval import DIAGNOSIS_NAMES
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.preprocess import letterbox_params
from training.scoring import greedy_match, iou_matrix
from training.size_bins import BINS, size_bin

REPORT = "miss_decomposition_val.json"
CONFIDENCES = (0.25, 0.10)
IOU = 0.50
NEAR_IOU = 0.30
SCORE_FLOOR = 0.001
CAUSES = ("duplicate_gt", "wrong_class", "localization", "low_score", "no_detection")
FP_CAUSES = ("overlap_assigned", "overlap_unassigned_wrong_class", "localization", "background")
SLICES = {
    "by_category": tuple(DIAGNOSIS_NAMES.values()),
    "by_size_640": BINS,
    "by_aspect_ratio": ("lt_5", "5_to_lt_10", "ge_10"),
    "by_photo_gt_count": ("1", "2", "ge_3"),
    "by_photo_has_other_match": ("yes", "no"),
}


def _miss_cause(ious, same, below):
    same_best = ious[same].max(initial=0)
    if same_best >= IOU:
        return "duplicate_gt"
    if ious[~same].max(initial=0) >= IOU:
        return "wrong_class"
    if same_best >= NEAR_IOU:
        return "localization"
    if below:
        return "low_score"
    return "no_detection"


def _fp_cause(ious, hit_gt):
    if ious[hit_gt].max(initial=0) >= IOU:
        return "overlap_assigned"
    best = ious.max(initial=0)
    if best >= IOU:
        return "overlap_unassigned_wrong_class"
    if best >= NEAR_IOU:
        return "localization"
    return "background"


def decompose(items, predictions, confidence):
    causes, fp_causes = dict.fromkeys(CAUSES, 0), dict.fromkeys(FP_CAUSES, 0)
    tables = {
        axis: {label: dict.fromkeys(CAUSES, 0) for label in labels}
        for axis, labels in SLICES.items()
    }
    missed = []
    tp = 0
    for item in items:
        det = predictions[item.image_key]
        gt_class = np.array([int(box[0]) for box in item.boxes], dtype=np.int64)
        gt_xyxy = [(x, y, x + w, y + h) for _, x, y, w, h in item.boxes]
        ious = iou_matrix(det.boxes_xyxy, gt_xyxy)
        same = det.det_index[:, None] == gt_class[None, :]
        above = det.scores >= confidence
        below = (det.scores >= SCORE_FLOOR) & ~above
        accepted_ious, accepted_same = ious[above], same[above]
        assigned = greedy_match(accepted_ious, det.scores[above], accepted_same, IOU)
        hit_gt = np.zeros(len(gt_class), dtype=bool)
        hit_gt[assigned[assigned >= 0]] = True
        tp += int(hit_gt.sum())
        for overlap in accepted_ious[assigned == -1]:
            fp_causes[_fp_cause(overlap, hit_gt)] += 1

        lb = letterbox_params(item.width, item.height, 640, 640)
        for index in np.flatnonzero(~hit_gt):
            category, x, y, w, h = item.boxes[index]
            cause = _miss_cause(
                accepted_ious[:, index],
                accepted_same[:, index],
                bool(((ious[below, index] >= IOU) & same[below, index]).any()),
            )
            ratio = max(w, h) / min(w, h)
            slices = (
                DIAGNOSIS_NAMES[category],
                size_bin(w * lb.sx * h * lb.sy),
                "lt_5" if ratio < 5 else ("5_to_lt_10" if ratio < 10 else "ge_10"),
                str(len(gt_class)) if len(gt_class) < 3 else "ge_3",
                "yes" if hit_gt.any() else "no",
            )
            causes[cause] += 1
            for axis, label in zip(SLICES, slices, strict=True):
                tables[axis][label][cause] += 1
            missed.append(
                {
                    "image_key": item.image_key,
                    "gt_index": int(index),
                    "bbox_xywh": [x, y, w, h],
                    "cause": cause,
                    "category": slices[0],
                    "size_640": slices[1],
                    "aspect_ratio": ratio,
                    "photo_gt_count": len(gt_class),
                    "photo_has_other_match": bool(hit_gt.any()),
                }
            )
    return {
        "tp": tp,
        "fp": sum(fp_causes.values()),
        "fn": len(missed),
        "causes": causes,
        "fp_causes": fp_causes,
        **tables,
        "missed_gt": missed,
    }


def run(work, vm, code, family, run_tag):
    output, report_bytes, report = read_run_report(work, family, run_tag)
    selected = next(
        (k for k, name in CHECKPOINT_NAMES.items() if name == report["selected_checkpoint"]), None
    )
    if selected is None:
        raise PermissionError("Selected checkpoint differs from approved demo files")
    path = output / REPORT
    if os.path.lexists(path):
        raise FileExistsError(f"Miss decomposition already has an output: {REPORT}")
    root, val, cfg, device, gpu = prepare_validation(work, vm, code, report, splits=("val",))
    if (cfg.eval.match_iou, cfg.eval.conf_eval) != (IOU, SCORE_FLOOR):
        raise ValueError("Miss decomposition requires the same IoU and score floor as N6")
    with validation_runtime(cfg):
        ((_, predictions),) = validation_predictions(
            output, report, val, root, cfg, device, kinds=(selected,)
        )
    scores = {
        f"{confidence:.2f}": decompose(val, predictions, confidence) for confidence in CONFIDENCES
    }
    result = {
        "schema": "nova508.e02v2.demo-misses/v1",
        "family": family,
        "run_tag": run_tag,
        "split": "val",
        "val_images": len(val),
        "val_gt_boxes": sum(len(item.boxes) for item in val),
        "gpu": gpu,
        "training_code_commit": report["code_commit"],
        "subset_complete": demo.COMPLETE,
        "val_report_sha256": sha256_bytes(report_bytes),
        "selected_weights": selected,
        "checkpoint_sha256": report["checkpoints"][selected]["sha256"],
        "match_iou": IOU,
        "near_iou": NEAR_IOU,
        "score_floor": SCORE_FLOOR,
        "definitions": {
            "cause_order": list(CAUSES),
            "cause_evidence": "Uses N6 post-NMS predictions. Duplicate, class and localization use detections at or above the row's confidence. Low score uses the remaining detections at or above 0.001.",
            "fp_causes": "Class-agnostic overlap of unassigned predictions: >=0.50 with an already assigned GT, >=0.50 only with an unassigned GT (necessarily a class mismatch), then 0.30–<0.50, then <0.30 or no GT.",
        },
        "by_confidence": scores,
    }
    data = pretty_json_bytes(result)
    with path.open("xb") as file:
        file.write(data)
    digest = sha256_bytes(data)
    if sha256_file(path) != digest:
        raise OSError("Miss decomposition checksum differs after writing")
    return digest, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vm", "code"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args(argv)
    try:
        digest, result = run(args.work, args.vm, args.code, args.family, args.run_tag)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")
    print(
        "MISS_FILE",
        REPORT,
        digest,
        result["selected_weights"],
        result["val_images"],
        result["val_gt_boxes"],
    )
    for confidence, row in result["by_confidence"].items():
        print("MISS", confidence, f"tp/fp/fn {row['tp']}/{row['fp']}/{row['fn']}")
        print("MISS_CAUSES", confidence, json.dumps(row["causes"]))
        photo_counts = {
            label: sum(counts.values()) for label, counts in row["by_photo_has_other_match"].items()
        }
        print("MISS_OTHER_MATCH", confidence, json.dumps(photo_counts))
        print("MISS_FP", confidence, json.dumps(row["fp_causes"]))
    print("MISS_DONE", args.family, args.run_tag)


if __name__ == "__main__":
    main()

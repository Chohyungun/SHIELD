"""Val-only geometry for missed boxes and a multi-IoU NMS diagnostic of raw weights."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from training import e02v2_demo as demo
from training.e02_colab import redact_mount
from training.e02v2_demo_diagnosis import (
    FAMILIES,
    prepare_validation,
    read_run_report,
    validation_predictions,
    validation_runtime,
)
from training.e02v2_demo_misses import CAUSES, CONFIDENCES, IOU, SCORE_FLOOR, decompose
from training.e02v2_demo_sweep import THRESHOLDS
from training.e02v2_eval import DIAGNOSIS_NAMES, photo_level
from training.evaluate import Detections, predict
from training.hashing import pretty_json_bytes, sha256_bytes
from training.postprocess import AgnosticNmsDiagnostic, PostCfg
from training.preprocess import letterbox_params
from training.scoring import greedy_match, iou_matrix
from training.store import publish_bytes

OUTPUTS = {
    "relations": ("miss_relations_val.json", "REL"),
    "nms-grid": ("nms_iou_grid_val.json", "NMS_GRID"),
    "nms-low-grid": ("nms_low_iou_grid_val.json", "NMS_LOW_GRID"),
    "input-960": ("same_weights_input960_val.json", "INPUT_960"),
}
NMS_IOUS = (0.70, 0.80, 0.90)
NMS_BASELINE = ("class_aware", 0.70)
NMS_SETTINGS = tuple(("class_aware", iou) for iou in NMS_IOUS)
NMS_LOW_SETTINGS = (
    NMS_BASELINE,
    ("class_aware", 0.40),
    ("class_aware", 0.50),
    ("class_aware", 0.60),
    ("class_agnostic", 0.50),
    ("class_agnostic", 0.60),
    ("class_agnostic", 0.70),
)
COVERAGE = 0.80
INPUT_960 = (960, 960)
CLASS_CUTS = (0.15, 0.20, 0.25, 0.30, 0.35)


def _require_val(items):
    if not items or any(item.split != "val" for item in items):
        raise PermissionError("Core-miss diagnostics accept only approved validation items")


def _ground_truth(item):
    boxes = np.asarray([(x, y, x + w, y + h) for _, x, y, w, h in item.boxes]).reshape(-1, 4)
    classes = np.asarray([c for c, *_ in item.boxes], dtype=np.int64)
    return boxes, classes


def _coverage(box, others):
    intersection = np.maximum(
        0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    )
    area = (box[2:] - box[:2]).prod()
    return float(intersection.prod(axis=1).max(initial=0) / area)


def _photo_relations(item, det, confidence, rows):
    boxes, classes = _ground_truth(item)
    det_ious = iou_matrix(det.boxes_xyxy, boxes)
    same = det.det_index[:, None] == classes[None, :]
    above = det.scores >= confidence
    assigned = greedy_match(det_ious[above], det.scores[above], same[above], IOU)
    other_detections = det.boxes_xyxy[above][assigned >= 0]
    candidates = np.flatnonzero(det.scores >= SCORE_FLOOR)
    letterbox = letterbox_params(item.width, item.height, 640, 640)
    gt_ious = iou_matrix(boxes, boxes)
    np.fill_diagonal(gt_ious, 0)
    for row in rows:
        index = row["gt_index"]
        nearest = max(
            candidates, key=lambda j: (det_ious[j, index], det.scores[j], -j), default=None
        )
        others = np.arange(len(boxes)) != index
        width, height = boxes[index, 2:] - boxes[index, :2]
        yield row | {
            "max_other_same_class_gt_iou": float(
                gt_ious[index, classes == classes[index]].max(initial=0)
            ),
            "max_other_gt_iou": float(gt_ious[index].max(initial=0)),
            "max_other_gt_coverage": _coverage(boxes[index], boxes[others]),
            "max_assigned_detection_coverage": _coverage(boxes[index], other_detections),
            "nearest_detection": None
            if nearest is None
            else {
                "iou": float(det_ious[nearest, index]),
                "score": float(det.scores[nearest]),
                "category": DIAGNOSIS_NAMES[int(det.det_index[nearest])],
            },
            "short_side_640_px": float(min(width * letterbox.sx, height * letterbox.sy)),
        }


def miss_relations(items, predictions):
    _require_val(items)
    results = {}
    for confidence in CONFIDENCES:
        decomposed = decompose(items, predictions, confidence)
        by_image = defaultdict(list)
        for row in decomposed["missed_gt"]:
            by_image[row["image_key"]].append(row)
        totals = {
            cause: {"fn": 0, "other_gt": 0, "assigned_detection": 0, "either": 0}
            for cause in CAUSES
        }
        relations = []
        for item in items:
            if item.image_key not in by_image:
                continue
            for row in _photo_relations(
                item, predictions[item.image_key], confidence, by_image[item.image_key]
            ):
                totals_row = totals[row["cause"]]
                covered_gt = row["max_other_gt_coverage"] >= COVERAGE
                covered_det = row["max_assigned_detection_coverage"] >= COVERAGE
                totals_row["fn"] += 1
                totals_row["other_gt"] += covered_gt
                totals_row["assigned_detection"] += covered_det
                totals_row["either"] += covered_gt or covered_det
                relations.append(row)
        results[f"{confidence:.2f}"] = {
            **{key: decomposed[key] for key in ("tp", "fp", "fn", "causes")},
            "coverage_ge_0_80_by_cause": totals,
            "missed_gt": relations,
        }
    return results


def nms_predictions(model, items, root, cfg, device):
    return _predict_nms(model, items, root, cfg, device, NMS_SETTINGS)


def nms_low_predictions(model, items, root, cfg, device):
    return _predict_nms(model, items, root, cfg, device, NMS_LOW_SETTINGS)


def input_960_predictions(model, items, root, cfg, device):
    return _predict_nms(model, items, root, cfg, device, (NMS_BASELINE,), imgsz=INPUT_960)


def _predict_nms(model, items, root, cfg, device, settings, *, imgsz=None):
    _require_val(items)
    base = PostCfg.eval_mode(cfg.eval)
    posts = [
        (AgnosticNmsDiagnostic if mode == "class_agnostic" else PostCfg)(
            base.mode, base.conf, iou, base.max_det
        )
        for mode, iou in settings
    ]
    # Each PostCfg consumes the same decoded tensor, before any suppression or output cap.
    return predict(
        model,
        items,
        root=root,
        imgsz=tuple(cfg.model.imgsz) if imgsz is None else imgsz,
        device=device,
        batch_size=cfg.budget.batch_size,
        posts=posts,
    )


def _overlapping_labels(items):
    keys = set()
    for item in items:
        boxes, classes = _ground_truth(item)
        ious = iou_matrix(boxes, boxes)
        np.fill_diagonal(ious, 0)
        overlaps = (ious >= IOU) & (classes[:, None] == classes[None, :])
        keys.update((item.image_key, int(idx)) for idx in np.flatnonzero(overlaps.any(axis=1)))
    return keys


def nms_grid(items, predictions_by_iou):
    overlapping, rows = _nms_rows(items, predictions_by_iou, NMS_SETTINGS)
    return {"same_class_overlapping_gt_count": overlapping, "rows": [row for _, row in rows]}


def nms_low_grid(items, predictions_by_setting):
    result = diagnostic_grid(items, predictions_by_setting, NMS_LOW_SETTINGS)
    result["rows"].sort(
        key=lambda row: (row["nms_mode"] != "class_aware", row["nms_iou"], row["confidence"])
    )
    baseline = next(
        row
        for row in result["rows"]
        if (row["nms_mode"], row["nms_iou"], row["confidence"]) == (*NMS_BASELINE, 0.25)
    )
    result["reference_025"] = {key: baseline[key] for key in ("tp", "fp", "fn", "f1")}
    result["noninferior_to_reference_025"] = _noninferior_rows(
        result["rows"], baseline, ("nms_mode", "nms_iou", "confidence")
    )
    result["class_thresholds_at_nms_070"] = class_cut_grid(items, predictions_by_setting[0])
    return result


def _f1(row):
    total = 2 * row["tp"] + row["fp"] + row["fn"]
    return 2 * row["tp"] / total if total else None


def diagnostic_grid(items, predictions, settings=(NMS_BASELINE,)):
    overlapping, rows = _nms_rows(items, predictions, settings)
    return {
        "same_class_overlapping_gt_count": overlapping,
        "rows": [row | {"nms_mode": mode, "f1": _f1(row)} for mode, row in rows],
    }


def _noninferior_rows(rows, baseline, keys):
    return [
        {key: row[key] for key in (*keys, "tp", "fp", "fn", "f1")}
        | {"strict_improvement": row["tp"] > baseline["tp"] or row["fp"] < baseline["fp"]}
        for row in rows
        if row["tp"] >= baseline["tp"] and row["fp"] <= baseline["fp"]
    ]


def class_cut_grid(items, predictions):
    """Look at a compact pairwise cutoff grid on the existing canonical NMS output."""
    _require_val(items)
    rows = []
    for scratch in CLASS_CUTS:
        for flaking in CLASS_CUTS:
            cuts = np.array([scratch, flaking])
            kept = {}
            for key, det in predictions.items():
                keep = det.scores >= cuts[det.det_index]
                kept[key] = Detections(det.boxes_xyxy[keep], det.scores[keep], det.det_index[keep])
            result = decompose(items, kept, 0.0)
            row = {key: result[key] for key in ("tp", "fp", "fn")}
            rows.append(
                row
                | {
                    "scratch": scratch,
                    "flaking": flaking,
                    "f1": _f1(row),
                    "photo": photo_level(items, kept, 0.0, tuple(DIAGNOSIS_NAMES)),
                }
            )
    baseline = next(row for row in rows if row["scratch"] == row["flaking"] == 0.25)
    return {
        "rows": rows,
        "noninferior_to_reference_025": _noninferior_rows(rows, baseline, ("scratch", "flaking")),
    }


def _nms_rows(items, predictions_by_setting, settings):
    _require_val(items)
    if settings[0] != NMS_BASELINE:
        raise ValueError("NMS comparison must start at class-aware IoU 0.70")
    classes = tuple(DIAGNOSIS_NAMES)
    overlapping = _overlapping_labels(items)
    baseline = {}
    grid = []
    for (mode, nms_iou), predictions in zip(settings, predictions_by_setting, strict=True):
        for confidence in THRESHOLDS:
            result = decompose(items, predictions, confidence)
            misses = {
                (row["image_key"], row["gt_index"]): row["cause"] for row in result["missed_gt"]
            }
            duplicates = {key for key, cause in misses.items() if cause == "duplicate_gt"}
            missed_keys = set(misses)
            base_misses, base_duplicates = baseline.setdefault(
                confidence, (missed_keys, duplicates)
            )
            grid.append(
                (
                    mode,
                    {
                        "nms_iou": nms_iou,
                        "confidence": confidence,
                        **{key: result[key] for key in ("tp", "fp", "fn")},
                        "duplicate_gt_misses": len(duplicates),
                        "same_class_overlapping_gt_misses": len(overlapping & missed_keys),
                        "assigned_gt_overlap_fp": result["fp_causes"]["overlap_assigned"],
                        "recovered_baseline_duplicate_gt": len(base_duplicates - missed_keys),
                        "new_misses_vs_nms_070": len(missed_keys - base_misses),
                        "photo": photo_level(items, predictions, confidence, classes),
                    },
                )
            )
    return len(overlapping), grid


def run(work, vm, code, family, run_tag, action):
    name, _ = OUTPUTS[action]
    output, report_bytes, report = read_run_report(work, family, run_tag)
    if os.path.lexists(output / name):
        raise FileExistsError(f"Diagnostic output already exists: {name}")
    if report.get("split", "val") != "val":
        raise PermissionError("Diagnostic training report must refer to validation")
    root, val, cfg, device, gpu = prepare_validation(work, vm, code, report, splits=("val",))
    _require_val(val)
    if (cfg.eval.match_iou, cfg.eval.conf_eval) != (IOU, SCORE_FLOOR):
        raise ValueError("Core-miss diagnostics require N11 match IoU and evaluation score floor")
    if action == "input-960" and tuple(cfg.model.imgsz) != (640, 640):
        raise ValueError("Same-weight input comparison requires an original 640 training run")
    with validation_runtime(cfg):
        ((_, predictions),) = validation_predictions(
            output,
            report,
            val,
            root,
            cfg,
            device,
            kinds=("raw",),
            predictor={
                "nms-grid": nms_predictions,
                "nms-low-grid": nms_low_predictions,
                "input-960": input_960_predictions,
            }.get(action),
        )
    diagnostics = {
        "schema": f"nova508.e02v2.demo-{action}/v1",
        "family": family,
        "run_tag": run_tag,
        "split": "val",
        "weights": "raw",
        "checkpoint_sha256": report["checkpoints"]["raw"]["sha256"],
        "training_code_commit": report["code_commit"],
        "arch": cfg.model.arch,
        "input_wh": list(cfg.model.imgsz),
        "subset_complete": demo.COMPLETE,
        "val_report_sha256": sha256_bytes(report_bytes),
        "val_images": len(val),
        "val_gt_boxes": sum(len(item.boxes) for item in val),
        "gpu": gpu,
        "match_iou": IOU,
        "score_floor": SCORE_FLOOR,
    }
    if action == "relations":
        diagnostics.update(
            nms_iou=cfg.eval.nms_iou,
            coverage_threshold=COVERAGE,
            definitions={
                "coverage": "Largest intersection with one other box divided by the missed ground-truth area.",
                "nearest_detection": "Highest IoU among post-NMS boxes above the score floor, then higher score, then existing order.",
            },
            by_confidence=miss_relations(val, predictions),
        )
    else:
        diagnostics.update(
            confidences=list(THRESHOLDS),
            max_detections=cfg.eval.max_det_eval,
            definitions={
                "nms": "Each setting consumes the same decoded pre-NMS tensor; later score filters keep its capped NMS output.",
                "same_class_overlapping_gt_misses": "Missed ground truths with another same-class label at IoU >= 0.50.",
                "duplicate_gt_misses": "N11 duplicate_gt cause at this confidence.",
                "assigned_gt_overlap_fp": "N11 overlap_assigned: unmatched detections overlapping an already matched ground truth at IoU >= 0.50, any class.",
                "recovered_baseline_duplicate_gt": "N11 duplicate_gt misses under NMS 0.70 that are matched in this row.",
            },
        )
        if action == "nms-grid":
            diagnostics.update(nms_ious=list(NMS_IOUS), **nms_grid(val, predictions))
        else:
            settings = NMS_LOW_SETTINGS if action == "nms-low-grid" else (NMS_BASELINE,)
            diagnostics.update(
                nms_settings=[{"mode": mode, "iou": iou} for mode, iou in settings],
                baseline_nms={"mode": NMS_BASELINE[0], "iou": NMS_BASELINE[1]},
                **(
                    nms_low_grid(val, predictions)
                    if action == "nms-low-grid"
                    else diagnostic_grid(val, predictions)
                ),
            )
            if action == "input-960":
                diagnostics["trained_input_wh"] = diagnostics["input_wh"]
                diagnostics["input_wh"] = list(INPUT_960)
            diagnostics["definitions"].update(
                new_misses_vs_nms_070="Missed here and matched by class-aware NMS 0.70 at the same confidence.",
                f1="2*TP/(2*TP+FP+FN); null if there are no labels or accepted detections.",
            )
    pub = publish_bytes(pretty_json_bytes(diagnostics), output, name, exclusive=True)
    return pub.sha256, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=OUTPUTS)
    for key in ("work", "vm", "code"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args(argv)
    try:
        digest, result = run(args.work, args.vm, args.code, args.family, args.run_tag, args.action)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")
    name, marker = OUTPUTS[args.action]
    print(f"{marker}_FILE", name, digest, result["val_images"], result["val_gt_boxes"])
    if args.action == "relations":
        for threshold, row in result["by_confidence"].items():
            print("REL", threshold, json.dumps(row["coverage_ge_0_80_by_cause"], sort_keys=True))
    else:
        for row in result["rows"]:
            photo = row["photo"]
            if args.action != "nms-grid":
                print(
                    marker,
                    row["nms_mode"],
                    row["nms_iou"],
                    row["confidence"],
                    f"tp/fp/fn {row['tp']}/{row['fp']}/{row['fn']}",
                    "f1",
                    row["f1"],
                    "dup_fp",
                    row["assigned_gt_overlap_fp"],
                    "dup_gt",
                    row["duplicate_gt_misses"],
                    "new_fn",
                    row["new_misses_vs_nms_070"],
                    "photo_equal",
                    photo["action_match_rate"],
                    "defect_photo_equal",
                    photo["defect_photo_match_rate"],
                    "normal_fp",
                    photo["counts"].get("normal_detections", 0),
                )
                continue
            print(
                "NMS_GRID",
                row["nms_iou"],
                row["confidence"],
                f"tp/fp/fn {row['tp']}/{row['fp']}/{row['fn']}",
                "dup_gt",
                row["duplicate_gt_misses"],
                "overlap_fn",
                row["same_class_overlapping_gt_misses"],
                "dup_fp",
                row["assigned_gt_overlap_fp"],
                "recovered",
                row["recovered_baseline_duplicate_gt"],
                "photo_equal",
                photo["action_match_rate"],
                "normal_fp",
                photo["counts"].get("normal_detections", 0),
            )
        if args.action == "nms-low-grid":
            print(f"{marker}_REFERENCE", json.dumps(result["reference_025"], separators=(",", ":")))
            print(
                f"{marker}_NONINFERIOR",
                json.dumps(result["noninferior_to_reference_025"], separators=(",", ":")),
            )
            print(
                f"{marker}_CLASS_CUTS",
                json.dumps(
                    result["class_thresholds_at_nms_070"]["noninferior_to_reference_025"],
                    separators=(",", ":"),
                ),
            )
    print(f"{marker}_DONE", args.family, args.run_tag)


if __name__ == "__main__":
    main()

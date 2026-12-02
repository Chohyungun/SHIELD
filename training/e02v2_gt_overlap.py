"""Audit same-image ground-truth box overlap from sealed demo train and val metadata."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

from training import e02v2_demo as demo
from training.e02_colab import redact_mount
from training.e02v2_stage import _read_sealed
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import subset_manifest
from training.paths import check_data_source
from training.scoring import iou_matrix

REPORT = "gt_overlap_train_val.json"
SPLITS = ("train", "val")
CATEGORIES = {302: "scratch", 303: "flaking"}
OVERLAP = (0.5, 0.7, 0.85)
NMS_IOU = 0.70
IMAGE_KEY = re.compile(rb'(?<!\\)"image_key"\s*:\s*("(?:[^"\\]|\\.)*")')


def _read_labels(source, listed):
    rows = csv.DictReader(
        io.StringIO(_read_sealed(source, listed, "subset_images.csv").decode("utf-8"))
    )
    selected = {}
    for row in rows:
        if (
            row["split"] in SPLITS
            and row["scheme"] == "noniid"
            and row["task_det"] == "1"
            and not row.get("quarantine")
        ):
            key = row["image_key"]
            if key in selected:
                raise ValueError("Duplicate image key in train/val metadata")
            selected[key] = (row, [])

    # The sealed JSONL spans splits. Identify the key before decoding any annotation body.
    annotations = _read_sealed(source, listed, "annotations.jsonl")
    for line in annotations.splitlines():
        if not line.strip():
            continue
        match = IMAGE_KEY.search(line)
        if match is None:
            raise ValueError("Missing image key in sealed annotation index")
        key = json.loads(match.group(1))
        if key not in selected:
            continue
        row, boxes = selected[key]
        ann = json.loads(line)
        category = ann["aihub_id"]
        x, y, w, h = map(float, ann["bbox_xywh"])
        if (
            ann["image_key"] != key
            or category not in CATEGORIES
            or not all(math.isfinite(v) for v in (x, y, w, h))
            or min(x, y) < 0
            or min(w, h) <= 0
            or x + w > int(row["width"]) + 1e-6
            or y + h > int(row["height"]) + 1e-6
        ):
            raise ValueError("Invalid train/val ground-truth box")
        boxes.append((category, x, y, w, h))

    result = {split: [] for split in SPLITS}
    for row, boxes in selected.values():
        labelled = {str(box[0]) for box in boxes} or {"101"}
        if labelled != set(row["category_ids"].split("+")):
            raise ValueError("Train/val image categories differ from their sealed boxes")
        result[row["split"]].append(sorted(boxes))
    if not all(result.values()):
        raise ValueError("Both train and val labels are required")
    return result


def _counts():
    return {
        "photos": 0,
        "boxes": 0,
        "same_category_iou": {f"{t:.2f}": {"pairs": 0, "photos": 0} for t in OVERLAP},
        "cross_category_pairs_iou_ge_0_50": 0,
        "nms_retained": 0,
        "aspect_ratio_ge_5": 0,
        "aspect_ratio_ge_10": 0,
    }


def summarize(images):
    overall = _counts()
    overall["photos"] = len(images)
    by_category = {name: _counts() for name in CATEGORIES.values()}
    for boxes in images:
        if not boxes:
            continue
        values = np.asarray(boxes, dtype=np.float64)
        classes = values[:, 0].astype(np.int64)
        xy, wh = values[:, 1:3], values[:, 3:5]
        xyxy = np.concatenate((xy, xy + wh), axis=1)
        first, second = np.triu_indices(len(boxes), k=1)
        pair_iou = iou_matrix(xyxy, xyxy)[first, second]
        same_class = classes[first] == classes[second]
        ratios = wh.max(axis=1) / wh.min(axis=1)
        retained = batched_nms(
            torch.from_numpy(xyxy.astype(np.float32)),
            torch.arange(len(boxes), 0, -1, dtype=torch.float32),
            torch.from_numpy(classes),
            NMS_IOU,
        ).numpy()
        groups = [(overall, np.ones(len(boxes), dtype=bool))]
        groups += [(by_category[name], classes == code) for code, name in CATEGORIES.items()]
        for counts, mask in groups:
            if counts is not overall:
                counts["photos"] += int(mask.any())
            counts["boxes"] += int(mask.sum())
            counts["nms_retained"] += int(mask[retained].sum())
            counts["aspect_ratio_ge_5"] += int((mask & (ratios >= 5)).sum())
            counts["aspect_ratio_ge_10"] += int((mask & (ratios >= 10)).sum())
            counts["cross_category_pairs_iou_ge_0_50"] += int(
                ((mask[first] | mask[second]) & ~same_class & (pair_iou >= 0.5)).sum()
            )
            for threshold in OVERLAP:
                pairs = int((mask[first] & same_class & (pair_iou >= threshold)).sum())
                entry = counts["same_category_iou"][f"{threshold:.2f}"]
                entry["pairs"] += pairs
                entry["photos"] += int(pairs > 0)
    for counts in (overall, *by_category.values()):
        n = counts["boxes"]
        counts["nms_retained_fraction"] = counts["nms_retained"] / n if n else None
    return {"overall": overall, **by_category}


def run(work):
    approval = demo.require_demo_approval(work, splits=SPLITS)
    source = work / "subsets" / demo.SUBSET
    check_data_source(source, approval)
    if (source / "COMPLETE").read_text(encoding="utf-8").strip() != demo.COMPLETE:
        raise PermissionError("GT overlap audit requires the approved subset COMPLETE")
    listed = subset_manifest(source)
    splits = {name: summarize(rows) for name, rows in _read_labels(source, listed).items()}
    result = {
        "schema": "nova508.e02v2.gt-overlap-audit/v1",
        "subset_id": demo.SUBSET,
        "subset_complete": demo.COMPLETE,
        "approval_sha256": demo.APPROVAL_SHA256,
        "metadata_sha256": {
            name: listed[name] for name in ("subset_images.csv", "annotations.jsonl")
        },
        "nms_iou": NMS_IOU,
        "definitions": {
            "photos": "Overall includes normal photos. A category counts photos carrying that label.",
            "cross_category_pairs_iou_ge_0_50": "Overall counts each pair once. Category rows count pairs incident to that category.",
            "nms_retained_fraction": "Class-aware NMS on exact GT coordinates with fixed lexicographic priority and no detection cap. A survival proxy for exact GT predictions; perturbed valid detections can have a different retention rate.",
        },
        "splits": splits,
    }
    output = work / "e02v2/status"
    output.mkdir(parents=True, exist_ok=True)
    path = output / REPORT
    data = pretty_json_bytes(result)
    with path.open("xb") as file:
        file.write(data)
    digest = sha256_bytes(data)
    if sha256_file(path) != digest:
        raise OSError("GT overlap audit checksum differs after writing")
    return digest, splits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        digest, splits = run(args.work)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")
    for split, groups in splits.items():
        for name, c in groups.items():
            pairs = "/".join(str(v["pairs"]) for v in c["same_category_iou"].values())
            photos = "/".join(str(v["photos"]) for v in c["same_category_iou"].values())
            print(
                f"AUDIT {split} {name} photos {c['photos']} boxes {c['boxes']} "
                f"same_pairs_50/70/85 {pairs} same_photos_50/70/85 {photos} "
                f"cross50 {c['cross_category_pairs_iou_ge_0_50']} "
                f"nms70 {c['nms_retained']}/{c['boxes']} "
                f"aspect5/10 {c['aspect_ratio_ge_5']}/{c['aspect_ratio_ge_10']}"
            )
    print("AUDIT_DONE", REPORT, digest)


if __name__ == "__main__":
    main()

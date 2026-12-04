"""Field validation grid and exact-timestamp video inference with the frozen winner."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

from training.data import Item
from training.e02v2_demo_diagnosis import box_level
from training.e02v2_eval import _starts, photo_level
from training.evaluate import Detections, coco_map
from training.postprocess import to_original_boxes
from training.preprocess import apply_letterbox, letterbox_params

NAMES = {0: "scratch_302", 1: "flaking_303"}
SIDE = 1280
TILE = 1280
OVERLAP = 0.25
IOUS = (0.50, 0.60, 0.70)
CONFIDENCES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
MIN_SCORE = 0.001
MATCH_IOU = 0.50
MAX_DET = 300


def windows(width, height, view):
    if view == "whole":
        return [(0, 0, width, height)]
    if view != "tiles":
        raise ValueError("Unknown inference view")
    return [
        (x, y, min(x + TILE, width), min(y + TILE, height))
        for y in _starts(height, TILE, OVERLAP)
        for x in _starts(width, TILE, OVERLAP)
    ]


class Detector:
    def __init__(self, checkpoint, device, batch):
        from ultralytics import YOLO

        model = YOLO(str(checkpoint))
        if model.task != "detect" or model.names != NAMES:
            raise PermissionError(
                "Field checkpoint must be the two-class detector in frozen class order"
            )
        self.model = model.model.to(device).eval()
        self.device = device
        self.batch = batch
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model.to(dtype=self.dtype)

    @torch.inference_mode()
    def proposals(self, image, view, augment, threshold):
        height, width = image.shape[:2]
        tiles = windows(width, height, view)
        boxes, scores, classes = [], [], []
        for start in range(0, len(tiles), self.batch):
            offsets, prepared = [], []
            for x, y, x2, y2 in tiles[start : start + self.batch]:
                patch = image[y:y2, x:x2]
                lb = letterbox_params(x2 - x, y2 - y, SIDE, SIDE)
                prepared.append(apply_letterbox(patch, lb)[:, :, ::-1])
                offsets.append((x, y, lb))
            tensor = torch.from_numpy(np.stack(prepared).transpose(0, 3, 1, 2))
            raw = self.model(tensor.to(device=self.device, dtype=self.dtype) / 255, augment=augment)
            values = (raw[0] if isinstance(raw, (list, tuple)) else raw).float().cpu().numpy()
            if (
                values.ndim != 3
                or values.shape[1] != 4 + len(NAMES)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Unexpected or nonfinite YOLO11 detection output")
            for anchors, (x, y, lb) in zip(values.transpose(0, 2, 1), offsets, strict=True):
                cls = anchors[:, 4:].argmax(axis=1)
                confidence = anchors[np.arange(len(anchors)), 4 + cls]
                accept = confidence >= threshold
                xywh = anchors[accept, :4]
                xyxy = np.column_stack(
                    (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2)
                )
                original, nonempty = to_original_boxes(xyxy, lb)
                boxes.append(original[nonempty] + np.array([x, y, x, y]))
                scores.append(confidence[accept][nonempty])
                classes.append(cls[accept][nonempty])
        return Detections(np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes))


def suppress(raw, iou, agnostic):
    if not len(raw):
        return raw
    xyxy = torch.as_tensor(raw.boxes_xyxy, dtype=torch.float32)
    scores = torch.as_tensor(raw.scores, dtype=torch.float32)
    labels = torch.as_tensor(np.zeros_like(raw.det_index) if agnostic else raw.det_index)
    keep = batched_nms(xyxy, scores, labels, iou).numpy()[:MAX_DET]
    return Detections(raw.boxes_xyxy[keep], raw.scores[keep], raw.det_index[keep])


def _filtered(dets, confidence):
    keep = dets.scores >= confidence
    return Detections(dets.boxes_xyxy[keep], dets.scores[keep], dets.det_index[keep])


def selected_detections(detector, image, policy):
    confidence = policy["confidence"]
    raw = detector.proposals(image, policy["view"], policy["tta"], confidence)
    return suppress(raw, policy["nms_iou"], policy["agnostic_nms"])


def _items(root):
    document = json.loads((root / "validation.json").read_bytes())
    answer = {}
    for name in ("aihub", "field"):
        cohort = []
        for row in document[name]:
            rel = Path(row["rel"])
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not (root / rel).resolve().is_relative_to(root)
            ):
                raise ValueError("Validation image must live inside the dataset folder")
            width, height = row["width"], row["height"]
            boxes = tuple(
                (cls, (x - w / 2) * width, (y - h / 2) * height, w * width, h * height)
                for cls, x, y, w, h in row["boxes"]
            )
            cohort.append(
                Item(
                    row["key"],
                    rel.as_posix(),
                    width,
                    height,
                    name,
                    "val",
                    row["key"],
                    not boxes,
                    boxes,
                )
            )
        if not cohort:
            raise ValueError(f"No validation images in {name}")
        answer[name] = cohort
    keys = [item.image_key for cohort in answer.values() for item in cohort]
    if len(set(keys)) != len(keys):
        raise ValueError("Validation image keys must be distinct across the two cohorts")
    return answer


def read_image(root, item):
    image = cv2.imread(str(root / item.rel_path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (item.height, item.width):
        raise ValueError(f"Validation image cannot be decoded in the label frame: {item.image_key}")
    return image


def field_grid(detector, root, items, *, basis):
    configurations = [
        {
            "view": view,
            "tta": tta,
            "nms_iou": iou,
            "agnostic_nms": agnostic,
            "confidence": confidence,
        }
        for view, tta, iou, agnostic, confidence in product(
            ("whole", "tiles"), (False, True), IOUS, (False, True), CONFIDENCES
        )
    ]
    metrics = {tuple(row.values()): [0, 0, 0] for row in configurations}
    for item in items:
        image = read_image(root, item)
        for view, tta in product(("whole", "tiles"), (False, True)):
            raw = detector.proposals(image, view, tta, min(CONFIDENCES))
            for iou, agnostic in product(IOUS, (False, True)):
                reduced = suppress(raw, iou, agnostic)
                for confidence in CONFIDENCES:
                    predictions = {item.image_key: reduced}
                    summary = box_level([item], predictions, confidence, MATCH_IOU)
                    total = metrics[(view, tta, iou, agnostic, confidence)]
                    for i, field in enumerate(("tp", "fp", "fn")):
                        total[i] += summary[field]
    table = []
    for row in configurations:
        tp, fp, fn = metrics[tuple(row.values())]
        denom = 2 * tp + fp + fn
        table.append(row | {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / denom if denom else 0.0})
    winner = min(
        table,
        key=lambda r: (
            -r["f1"],
            r["fp"],
            r["view"] != "whole",
            r["tta"],
            r["agnostic_nms"],
            -r["confidence"],
            -r["nms_iou"],
        ),
    )
    return {
        "basis": basis,
        "match_iou": MATCH_IOU,
        "images": len(items),
        "truth_by_class": {
            name: sum(box[0] == i for item in items for box in item.boxes)
            for i, name in NAMES.items()
        },
        "grid": table,
        "selected": winner,
    }


def _aihub_metrics(detector, root, items):
    predictions = {}
    for item in items:
        image = read_image(root, item)
        raw = detector.proposals(image, "whole", False, MIN_SCORE)
        predictions[item.image_key] = suppress(raw, 0.70, False)
    report = coco_map(items, predictions, len(NAMES), MAX_DET)
    return {
        "images": len(items),
        "view": "whole",
        "tta": False,
        "nms_iou": 0.70,
        "min_conf_for_ap": MIN_SCORE,
        "map50": report["map50"],
        "map50_95": report["map50_95"],
        "per_class": [
            {
                "class_index": i,
                "name": NAMES[i],
                "ap50": report["map50_per_class"][i],
                "ap50_95": report["map50_95_per_class"][i],
            }
            for i in NAMES
        ],
    }


def validation(detector, root, *, basis):
    sets = _items(root)
    field = field_grid(detector, root, sets["field"], basis=basis)
    aihub = _aihub_metrics(detector, root, sets["aihub"])
    policy = field["selected"]
    pred = {
        item.image_key: selected_detections(detector, read_image(root, item), policy)
        for item in sets["field"]
    }
    field["selected_photo_metrics"] = photo_level(
        sets["field"], pred, policy["confidence"], tuple(NAMES)
    )
    return {"aihub_val": aihub, "field_val": field}


def frame_record(index, pts_us, dimensions, detections):
    width, height = dimensions
    rows = [
        [float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(score), int(cls)]
        for (x1, y1, x2, y2), score, cls in zip(
            detections.boxes_xyxy,
            detections.scores,
            detections.det_index,
            strict=True,
        )
    ]
    return {"frame": index, "pts_us": pts_us, "src": {"w": width, "h": height}, "dets": rows}


def infer_video(
    detector, video: Path, policy, output: Path, *, expected_frames=None, expected_dimensions=None
):
    import av

    count, first, last = 0, None, None
    with av.open(str(video)) as container, output.open("x", encoding="utf-8") as file:
        if len(container.streams.video) != 1:
            raise ValueError("Each holdout file must have exactly one video stream")
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                raise ValueError(f"Holdout frame {index} has missing PTS or corrupt data")
            pts_us = round(frame.pts * frame.time_base * 1_000_000)
            if last is not None and pts_us < last:
                raise ValueError(f"Holdout frame {index} presentation timestamps were reordered")
            if first is None:
                first = pts_us
            last = pts_us
            image = frame.to_ndarray(format="bgr24")
            height, width = image.shape[:2]
            if expected_dimensions is not None and (width, height) != expected_dimensions:
                raise ValueError(
                    f"Holdout frame {index} dimensions differ from the published source"
                )
            prediction = selected_detections(detector, image, policy)
            print(
                json.dumps(
                    frame_record(index, pts_us, (width, height), prediction),
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                file=file,
            )
            count += 1
        if not count:
            raise ValueError("The holdout video has no decodable frames")
        if expected_frames is not None and expected_frames != count:
            raise ValueError(
                f"Decoded {count} frames, but the published source pins {expected_frames}"
            )
        if stream.frames and stream.frames != count:
            raise ValueError(f"Decoded {count} frames, but the container declares {stream.frames}")
        return {
            "decoded_frames": count,
            "container_declared_frames": stream.frames or None,
            "first_pts_us": first,
            "last_pts_us": last,
        }

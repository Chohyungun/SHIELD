"""승인된 val50의 폰 검출을 기준 검출 및 라벨과 대조해 운영점 정밀도와 재현율을 계산한다."""
from __future__ import annotations

import argparse
import math

from mobile.tools.e01_phone_common import filename, read_json, write_json

CONF, IOU = 0.25, 0.5


def iou(a, b):
    x = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = x * y
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def detections(rows, *, labels=False):
    result = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != (5 if labels else 6)
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in row)
                or row[2] <= 0 or row[3] <= 0 or row[-1] != 0):
            raise ValueError("invalid finite E01 xywh/class detection")
        item = row[:4] + [1.0, row[-1]] if labels else row
        if not 0 <= item[4] <= 1:
            raise ValueError("invalid detection score")
        if labels or item[4] >= CONF:
            result.append(item)
    return result


def correspond(phone, reference):
    candidates = sorted((-iou(a, b), i, j) for i, a in enumerate(phone)
                        for j, b in enumerate(reference) if a[5] == b[5] and iou(a, b) >= IOU)
    used_a, used_b, pairs = set(), set(), []
    for negative, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append({"phone_index": i, "reference_index": j, "iou": -negative,
                          "score_delta": phone[i][4] - reference[j][4]})
    return pairs


def label_counts(predictions, labels):
    used, tp = set(), 0
    for pred in sorted(predictions, key=lambda d: -d[4]):
        matches = [(iou(pred, gt), j) for j, gt in enumerate(labels)
                   if j not in used and pred[5] == gt[5] and iou(pred, gt) >= IOU]
        if matches:
            _, best = max(matches, key=lambda item: (item[0], -item[1]))
            used.add(best)
            tp += 1
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(labels) - tp}


def rates(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def _validated_inputs(phone, inputs, reference, labels):
    if (phone.get("schema") != "nova508.e01.phone_detections/v1" or phone.get("kind") != "real"
            or inputs.get("schema") != "nova508.e01.phone_inputs/v1" or inputs.get("kind") != "real"
            or phone["selection_sha256"] != inputs["selection_sha256"]):
        raise ValueError("agreement requires bound real phone input records")
    images = {filename(row["file"]): row for row in inputs["images"]}
    if len(inputs["images"]) != 50 or len(images) != 50:
        raise ValueError("exactly the same 50 images required")
    for doc, schema in ((reference, "nova508.e01.phone_reference/v1"),
                        (labels, "nova508.e01.phone_labels/v1")):
        if doc is None:
            continue
        if (doc.get("schema") != schema or doc.get("frame") != "exif_applied"
                or doc.get("selection_sha256") != inputs["selection_sha256"]
                or set(doc["images"]) != set(images)):
            raise ValueError("reference/label selection or coordinate frame mismatch")
        if doc is reference and (doc.get("model_sha256") != phone["model_sha256"]
                                 or doc.get("confidence") != CONF):
            raise ValueError("reference model/operating point mismatch")
        for name, image in images.items():
            if doc["images"][name]["sha256"] != image["sha256"]:
                raise ValueError("reference/label image SHA mismatch")
    grouped, indexes = {}, set()
    for f in phone["frames"]:
        name = f["src"]["ref"]
        if name not in images or type(f["i"]) is not int or f["i"] < 0 or f["i"] in indexes:
            raise ValueError("unknown image or duplicate frame index")
        indexes.add(f["i"])
        if (type(f["n_det"]) is not int or f["n_det"] < len(f["dets"]) or len(f["dets"]) > 50
                or any(type(f["src"][k]) is not int or f["src"][k] <= 0 for k in ("w", "h"))):
            raise ValueError("invalid phone detection count/geometry")
        detections(f["dets"])
        grouped.setdefault(name, []).append(f)
    return images, grouped


def compare(phone, inputs, reference=None, labels=None):
    images, grouped = _validated_inputs(phone, inputs, reference, labels)
    totals = {"images_included": 0, "phone_detections": 0, "reference_detections": 0,
              "matched": 0}
    op = {"phone": {"tp": 0, "fp": 0, "fn": 0}, "reference": {"tp": 0, "fp": 0, "fn": 0}}
    per_image, capped, missing, deltas = [], [], [], []
    for name in sorted(images):
        frames = sorted(grouped.get(name, []), key=lambda f: f["i"])
        if not frames:
            missing.append(name)
            per_image.append({"file": name, "status": "missing_phone_frame"})
            continue
        f = frames[0]  # 한 회차의 첫 관측. warmup 검출도 포함하며 시간 통계와 분리한다.
        truncated = any(row["n_det"] != len(row["dets"]) for row in frames)
        predictions = detections(f["dets"])
        row = {"file": name, "phone_n_det": f["n_det"], "phone_stored": len(f["dets"]),
               "phone_operating_count": len(predictions), "observations": len(frames),
               "chosen_frame": f["i"], "truncated": truncated}
        for doc in (reference, labels):
            if doc is not None and [doc["images"][name][k] for k in ("width", "height")] != [
                    f["src"]["w"], f["src"]["h"]]:
                raise ValueError("EXIF-applied dimensions differ")
        ref = detections(reference["images"][name]["dets"]) if reference is not None else None
        if ref is not None:
            r = reference["images"][name]
            if type(r["n_det"]) is not int or r["n_det"] != len(r["dets"]):
                raise ValueError("reference detections must be complete")
            row.update(reference_n_det=r["n_det"], reference_operating_count=len(ref))
        if truncated:
            capped.append(name)
            row["status"] = "excluded_log_cap"
            row["capped_observations"] = [{"frame": r["i"], "n_det": r["n_det"],
                                            "stored": len(r["dets"])} for r in frames
                                           if r["n_det"] != len(r["dets"])]
            per_image.append(row)
            continue
        row["status"] = "included"
        totals["images_included"] += 1
        totals["phone_detections"] += len(predictions)
        if ref is not None:
            pairs = correspond(predictions, ref)
            row["pairs"] = pairs
            totals["reference_detections"] += len(ref)
            totals["matched"] += len(pairs)
            deltas.extend(p["score_delta"] for p in pairs)
        if labels is not None:
            ground_truth = detections(labels["images"][name]["boxes"], labels=True)
            row["operating_point"] = {}
            for key, pred in (("phone", predictions), ("reference", ref)):
                if pred is not None:
                    counts = label_counts(pred, ground_truth)
                    row["operating_point"][key] = rates(counts)
                    for metric, value in counts.items():
                        op[key][metric] += value
        per_image.append(row)
    if reference is None:
        totals["reference_detections"] = totals["matched"] = None
    # The original conversion publication reports val aggregates. Per-image references come from the phone comparison export.
    return {"schema": "nova508.e01.phone_agreement/v1", "confidence": CONF, "match_iou": IOU,
            "status": "incomplete_phone_coverage" if missing else "complete",
            "reference_status": "provided" if reference is not None else "없음",
            "labels_status": "provided" if labels is not None else "없음",
            "reference_note": ("The E01 conversion publication contains aggregate validation results. "
                               "Supply per-image detections from the E01 phone reference export with --reference."),
            "selection_sha256": inputs["selection_sha256"], "model_sha256": phone["model_sha256"],
            "policy": "first frame per image including warmup; any capped observation excludes that image",
            "matching": "class-aware highest-IoU greedy one-to-one; label matching uses descending score",
            "images": per_image, "excluded_capped": capped, "missing_images": missing,
            "totals_uncapped": totals,
            "score_delta": {"n": len(deltas), "signed_mean": sum(deltas) / len(deltas) if deltas else None,
                            "absolute_max": max(map(abs, deltas)) if deltas else None},
            "operating_point_uncapped": ({key: rates(counts) for key, counts in op.items()
                                           if key == "phone" or reference is not None}
                                          if labels is not None else None),
            "map_computed": False}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phone", required=True, help="one session detections.json")
    ap.add_argument("--inputs", required=True, help="phone job input_manifest.json")
    ap.add_argument("--reference")
    ap.add_argument("--labels")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    result = compare(read_json(args.phone), read_json(args.inputs),
                     read_json(args.reference) if args.reference else None,
                     read_json(args.labels) if args.labels else None)
    write_json(args.out, result)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

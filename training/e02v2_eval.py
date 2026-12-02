"""Integrated validation selection, sealed scoring and three-silo benefit analysis."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import replace
from datetime import datetime
from functools import partial
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

from training.checkpoint import model_state_sha256, now_utc
from training.data import decode_rgb
from training.device import PeakMemory
from training.e02v2_arrivals import KST, SILOS
from training.e02v2_benchmark import CANDIDATES, PRECISIONS
from training.e02v2_noise import degrade_image
from training.e02v2_policy import representative_weights
from training.e02v2_rounds import epoch_loader
from training.engine import Counters, build_optimizer, train_epochs
from training.evaluate import (
    Detections,
    DuplicateFinalEval,
    append_access_row,
    coco_map,
    predict,
    score_detection_set,
)
from training.hashing import pretty_json_bytes, sha256_file
from training.postprocess import PostCfg, postprocess_raw, to_original_boxes
from training.preprocess import apply_letterbox, letterbox_params
from training.scoring import greedy_match, iou_matrix
from training.seed import derive_seed, seed_everything
from training.size_bins import BINS, MIN_N, size_bin
from training.store import publish_bytes

DEADLINE = datetime(2026, 12, 4, 12, tzinfo=KST)
MODEL_ORDER = tuple(CANDIDATES)
PHONE_SCHEMA = "nova508.e02v2.phone-gate/v1"
PHONE_LIMIT_MS = 200
DEFAULT_SELECTION_RULE = "recall_v1"
MACRO_F1_RULE = "macro_f1_fixed_025"
MACRO_F1_POINT = {"conf": 0.25, "iou": 0.50, "nms_iou": 0.70, "nms_mode": "class_aware"}
SELECTION_RULES = (DEFAULT_SELECTION_RULE, "four_metric_mean", "diagnosis_first", MACRO_F1_RULE)
SELECTION_TIE = 0.01 - 1e-12
TILE_OVERLAP = 0.25
FINAL_SETS = {"aihub-s1", "aihub-s2", "aihub-s3", "field-ship", "field-classroom", "r0"}


def size_recall(items, predictions, threshold=0.5, *, include_photo_hits=False):
    bins = {name: {"gt": 0, "tp": 0} for name in BINS}
    by_class = {}
    photo_hits = 0
    for item in items:
        classes, gt = [], []
        for cls, x, y, w, h in item.boxes:
            classes.append(cls)
            gt.append([x, y, x + w, y + h])
        pred = predictions[item.image_key]
        matched = greedy_match(
            iou_matrix(pred.boxes_xyxy, gt),
            pred.scores,
            pred.det_index[:, None] == np.asarray(classes)[None, :],
            threshold,
        )
        hits = set(matched[matched >= 0])
        if include_photo_hits:
            photo_hits += bool(hits)
        lb = letterbox_params(item.width, item.height, 640, 640)
        for idx, (cls, _, _, w, h) in enumerate(item.boxes):
            name = size_bin(w * lb.sx * h * lb.sy)
            bucket = by_class.setdefault(str(cls), {n: {"gt": 0, "tp": 0} for n in BINS})
            for entry in (bins[name], bucket[name]):
                entry["gt"] += 1
                entry["tp"] += int(idx in hits)
    for counts in (bins, *by_class.values()):
        for row in counts.values():
            row.update(
                fn=row["gt"] - row["tp"],
                recall=row["tp"] / row["gt"] if row["gt"] else None,
                limited=0 < row["gt"] < MIN_N,
            )
    result = {"all": bins, "by_class": by_class}
    if include_photo_hits:
        result["defect_photo_hits"] = photo_hits
    return result


def _starts(length, tile, overlap):
    stride = max(1, round(tile * (1 - overlap)))
    end = max(0, length - tile)
    return [*range(0, end, stride), end]


def tile_views(image, imgsz, overlap=TILE_OVERLAP):
    w, h = imgsz
    H, W = image.shape[:2]
    if not 0 <= overlap < 1:
        raise ValueError("Tile overlap must be in [0, 1)")
    return [
        (image[y : y + h, x : x + w], x, y)
        for y, x in product(_starts(H, h, overlap), _starts(W, w, overlap))
    ]


def merge_tiles(predictions, post):
    if not predictions:
        return Detections.empty()
    boxes = np.concatenate([p.boxes_xyxy for p in predictions])
    scores = np.concatenate([p.scores for p in predictions])
    classes = np.concatenate([p.det_index for p in predictions])
    idx = batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(classes),
        post.iou,
    )[: post.max_det].numpy()
    return Detections(boxes[idx], scores[idx], classes[idx])


@torch.no_grad()
def predict_protocol(
    model, items, root, imgsz, eval_cfg, device, batch_size, *, policy, noise=None
):
    if policy not in ("whole", "tiles"):
        raise ValueError("Use a validation-selected whole or tiles protocol")
    posts = (PostCfg.eval_mode(eval_cfg), PostCfg.deploy_mode(eval_cfg))
    if policy == "whole" and noise is None:
        return predict(
            model, items, root=root, imgsz=imgsz, device=device, batch_size=batch_size, posts=posts
        )
    predictions = ({}, {})
    was_training = model.training
    model.eval()
    try:
        for item in items:
            rgb = decode_rgb(root / item.rel_path, item.width, item.height)
            if noise is not None:
                profile, calib, seed = noise
                sample_seed = derive_seed(seed, item.image_key)
            views = tile_views(rgb, imgsz) if policy == "tiles" else [(rgb, 0, 0)]
            for_mode = ([], [])
            for start in range(0, len(views), batch_size):
                crops = views[start : start + batch_size]
                lbs = [letterbox_params(im.shape[1], im.shape[0], *imgsz) for im, _, _ in crops]
                canvases = [
                    apply_letterbox(crop[0], lb) for crop, lb in zip(crops, lbs, strict=True)
                ]
                if noise is not None:
                    # Use the training canvas scale and keep the same damage selection across views.
                    canvases = [
                        degrade_image(canvas, profile, calib, sample_seed) for canvas in canvases
                    ]
                images = np.stack(canvases)
                batch = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
                raw = model(batch.to(device).float() / 255.0)
                raw = raw[0] if isinstance(raw, (tuple, list)) else raw
                for post, out in zip(posts, for_mode, strict=True):
                    for (_, x, y), lb, (b, s, c) in zip(
                        crops, lbs, postprocess_raw(raw, post), strict=True
                    ):
                        coords, keep = to_original_boxes(b, lb)
                        out.append(Detections(coords[keep] + [x, y, x, y], s[keep], c[keep]))
            for i, (post, views_for_mode) in enumerate(zip(posts, for_mode, strict=True)):
                predictions[i][item.image_key] = (
                    merge_tiles(views_for_mode, post) if policy == "tiles" else views_for_mode[0]
                )
    finally:
        model.train(was_training)
    return predictions


DIAGNOSIS_NAMES = {0: "scratch", 1: "flaking"}


def photo_level(items, predictions, conf, classes):
    """Compare, per photo, the detected category set with the labelled category set."""
    n = Counter()
    per = {c: Counter() for c in classes}
    for it in items:
        labelled = {int(box[0]) for box in it.boxes}
        if not labelled <= set(classes):
            raise ValueError("A label is outside the compared categories")
        pred = predictions[it.image_key]
        keep = pred.scores >= conf
        detected = {int(i) for i in pred.det_index[keep].tolist()}
        n["photos"] += 1
        n["match"] += detected == labelled
        if labelled:
            n["defect_photos"] += 1
            n["defect_match"] += detected == labelled
            n["defect_missed"] += bool(labelled - detected)
            n["defect_extra"] += bool(detected - labelled)
            n["defect_nothing_detected"] += not detected
        else:
            n["normal_photos"] += 1
            n["normal_alarm"] += bool(detected)
            n["normal_detections"] += int(keep.sum())
        for c in classes:
            per[c]["labelled_photos"] += c in labelled
            per[c]["detected_photos"] += c in detected
            per[c]["both"] += c in labelled and c in detected
    return {
        "conf": conf,
        "counts": dict(n),
        "action_match_rate": _ratio(n["match"], n["photos"]),
        "defect_photo_match_rate": _ratio(n["defect_match"], n["defect_photos"]),
        "defect_photo_missed_rate": _ratio(n["defect_missed"], n["defect_photos"]),
        "defect_photo_extra_rate": _ratio(n["defect_extra"], n["defect_photos"]),
        "normal_photo_alarm_rate": _ratio(n["normal_alarm"], n["normal_photos"]),
        "detections_per_normal_photo": _ratio(n["normal_detections"], n["normal_photos"]),
        "per_category": {
            DIAGNOSIS_NAMES.get(c, str(c)): {
                **per[c],
                "photo_recall": _ratio(per[c]["both"], per[c]["labelled_photos"]),
                "photo_precision": _ratio(per[c]["both"], per[c]["detected_photos"]),
            }
            for c in classes
        },
    }


def scored_views(items, pred, cfg):
    evaluation, operating = pred
    metrics = score_detection_set(
        items,
        evaluation,
        operating,
        cfg.model.nc,
        cfg.eval.match_iou,
        cfg.eval.max_det_eval,
    )
    metrics["groups"] = len({i.group_id for i in items})
    sizes = metrics["size_640"] = size_recall(items, operating, cfg.eval.match_iou)
    classes = range(cfg.model.nc)
    detections = Counter(int(cls) for pred in operating.values() for cls in pred.det_index)
    metrics["precision_per_class"] = [
        _ratio(
            sum(row["tp"] for row in sizes["by_class"].get(str(cls), {}).values()), detections[cls]
        )
        for cls in classes
    ]
    metrics["photo"] = photo_level(items, operating, cfg.eval.conf_deploy, classes)
    return metrics


def diagnostic_rows(metrics):
    for index, precision in enumerate(metrics["precision_per_class"]):
        yield f"precision/{DIAGNOSIS_NAMES.get(index, index)}", precision
    for name, value in metrics["photo"].items():
        if name == "counts":
            for count, number in value.items():
                yield f"photo/counts/{count}", number
        elif name == "per_category":
            for cls, values in value.items():
                for metric, number in values.items():
                    yield f"photo/{cls}/{metric}", number
        else:
            yield f"photo/{name}", value


def score_validation(
    model,
    train_cfg,
    cases,
    device,
    noise,
    *,
    policies=("whole", "tiles"),
    selection_rule=DEFAULT_SELECTION_RULE,
):
    """Evaluate declared val cohorts, including the normal/negative cohort for selection."""
    if not cases or any(item.split != "val" for _, items in cases.values() for item in items):
        raise ValueError("Selection can use only validation data")
    macro = selection_rule == MACRO_F1_RULE
    if macro:
        conf = train_cfg.eval
        if (conf.conf_deploy, conf.match_iou, conf.nms_iou, train_cfg.model.nc) != (
            MACRO_F1_POINT["conf"],
            MACRO_F1_POINT["iou"],
            MACRO_F1_POINT["nms_iou"],
            len(DIAGNOSIS_NAMES),
        ):
            raise ValueError("Macro F1 requires score 0.25, IoU 0.50 and class-aware NMS 0.70")
    out = {}
    for policy in policies:
        totals = Counter()
        box_counts = (
            {name: Counter(tp=0, fp=0, fn=0) for name in DIAGNOSIS_NAMES.values()} if macro else {}
        )
        cohorts, clean_predictions = {}, {}
        pooled_items = []
        defect_photos = defect_photo_match = 0
        for cohort, (root, items) in cases.items():
            cohorts[cohort] = {}
            options = (
                root,
                train_cfg.model.imgsz,
                train_cfg.eval,
                device,
                train_cfg.budget.batch_size,
            )
            clean = predict_protocol(model, items, *options, policy=policy)
            noisy = predict_protocol(model, items, *options, policy=policy, noise=noise)
            for item in items:
                key = f"{cohort}:{item.image_key}"
                pooled_items.append(replace(item, image_key=key))
                clean_predictions[key] = clean[0][item.image_key]
            for key, predictions in (("clean", clean), ("noisy", noisy)):
                result = scored_views(items, predictions, train_cfg)
                cohorts[cohort][key] = {
                    metric: result[metric] for metric in ("photo", "precision_per_class")
                }
                if key == "clean":
                    photo = result["photo"]["counts"]
                    defect_photos += photo.get("defect_photos", 0)
                    defect_photo_match += photo.get("defect_match", 0)
                    if macro:
                        _add_clean_box_counts(box_counts, result["size_640"], predictions[1])
                small = result["size_640"]["all"]["small"]
                totals[f"{key}_small_gt"] += small["gt"]
                totals[f"{key}_small_tp"] += small["tp"]
                totals[f"{key}_gt"] += sum(result["gt_per_class"])
                totals[f"{key}_tp"] += sum(
                    round(v * n)
                    for v, n in zip(result["recall_per_class"], result["gt_per_class"], strict=True)
                    if v is not None
                )
                totals[f"{key}_n_normal"] += result["n_normal"]
                totals[f"{key}_normal_fp"] += sum(
                    len(predictions[1][it.image_key]) for it in items if it.is_normal
                )
        pooled = coco_map(
            pooled_items, clean_predictions, train_cfg.model.nc, train_cfg.eval.max_det_eval
        )
        out[policy] = {
            "small_recall": _ratio(totals["clean_small_tp"], totals["clean_small_gt"]),
            "noise_recall": _ratio(totals["noisy_tp"], totals["noisy_gt"]),
            "fp_per_normal": _ratio(totals["clean_normal_fp"], totals["clean_n_normal"]),
            "counts": dict(totals),
            "cohorts": cohorts,
            "selection_metrics": {
                "map50": pooled["map50"]
                if all(ap is not None for ap in pooled["map50_per_class"])
                else None,
                "defect_photo_match": defect_photo_match,
                "defect_photos": defect_photos,
                "defect_photo_match_rate": _ratio(defect_photo_match, defect_photos),
            },
        }
        if macro:
            out[policy]["selection_metrics"][MACRO_F1_RULE] = _macro_f1_report(box_counts)
    return out


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _add_clean_box_counts(totals, sizes, accepted):
    detected = Counter(int(index) for det in accepted.values() for index in det.det_index)
    for index, name in DIAGNOSIS_NAMES.items():
        bins = sizes["by_class"].get(str(index), {}).values()
        tp, gt = sum(row["tp"] for row in bins), sum(row["gt"] for row in bins)
        totals[name].update(tp=tp, fp=detected[index] - tp, fn=gt - tp)


def _box_f1(tp, fp, fn):
    return _ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None


def _box_scores(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        **counts,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _box_f1(tp, fp, fn),
    }


def _macro_f1_report(counts):
    categories = {name: _box_scores(row) for name, row in counts.items()}
    f1s = [row["f1"] for row in categories.values()]
    overall = _box_scores(
        {key: sum(row[key] for row in counts.values()) for key in ("tp", "fp", "fn")}
    )
    return {
        "operating_point": MACRO_F1_POINT.copy(),
        "by_category": categories,
        "overall": overall,
        "macro_f1": sum(f1s) / len(f1s) if None not in f1s else None,
    }


def _macro_f1_score(metrics):
    panel = metrics.get(MACRO_F1_RULE)
    if not isinstance(panel, dict) or panel.get("operating_point") != MACRO_F1_POINT:
        return None
    categories = panel.get("by_category")
    if not isinstance(categories, dict) or categories.keys() != set(DIAGNOSIS_NAMES.values()):
        return None
    f1s = []
    for row in categories.values():
        if not isinstance(row, dict):
            return None
        tp, fp, fn = (row.get(key) for key in ("tp", "fp", "fn"))
        if any(type(value) is not int or value < 0 for value in (tp, fp, fn)) or not tp + fn:
            return None
        f1s.append(_box_f1(tp, fp, fn))
    return sum(f1s) / len(f1s)


def approved_selection_rule(plan):
    rule = plan.get("selection_rule", DEFAULT_SELECTION_RULE)
    if rule not in SELECTION_RULES:
        raise ValueError(f"Selection rule must be one of {', '.join(SELECTION_RULES)}")
    return rule


def _recall_score(row):
    small, noisy, fp = (row[k] for k in ("small_recall", "noise_recall", "fp_per_normal"))
    if (
        all(v is not None and math.isfinite(v) and 0 <= v <= 1 for v in (small, noisy))
        and fp is not None
        and 0 <= fp <= 0.10
    ):
        return (small + noisy) / 2
    return None


def _validation_score(row, rule):
    recall = _recall_score(row)
    if recall is None or rule == DEFAULT_SELECTION_RULE:
        return recall
    metrics = row.get("selection_metrics")
    if not isinstance(metrics, dict):
        return None
    if rule == MACRO_F1_RULE:
        return _macro_f1_score(metrics)
    ap = metrics.get("map50")
    matched, total = metrics.get("defect_photo_match"), metrics.get("defect_photos")
    if (
        type(ap) not in (int, float)
        or not 0 <= ap <= 1
        or type(matched) is not int
        or type(total) is not int
        or total <= 0
        or not 0 <= matched <= total
    ):
        return None
    diagnosis = matched / total
    if rule == "four_metric_mean":
        return (2 * recall + ap + diagnosis) / 4
    return [diagnosis, ap, recall]


def _rank(scores, order, rule):
    if rule != "diagnosis_first":
        best = max(scores.values())
        return next(key for key in order if key in scores and best - scores[key] < SELECTION_TIE)
    for component in range(3):
        best = max(score[component] for score in scores.values())
        scores = {
            key: score for key, score in scores.items() if best - score[component] < SELECTION_TIE
        }
    return next(key for key in order if key in scores)


def check_phone_gate(gate, *, candidates=CANDIDATES):
    """Validate the published S22+ GPU FP16 timing. Returns each candidate's p50 and tile count."""
    head = (gate.get("schema"), gate.get("limit_ms"), gate.get("delegate"), gate.get("precision"))
    size, rows = gate.get("reference_image_size"), gate.get("candidates")
    if (
        head != (PHONE_SCHEMA, PHONE_LIMIT_MS, "gpu", "fp16")
        or not isinstance(size, list)
        or len(size) != 2
        or any(type(v) is not int or v < 1 for v in size)
        or not isinstance(rows, dict)
        or rows.keys() != candidates.keys()
    ):
        raise PermissionError("Phone measurement differs from the fixed S22+ GPU FP16 contract")
    height, width = size
    out = {}
    for arc, (_, side) in candidates.items():
        row = rows[arc]
        if not isinstance(row, dict):
            raise PermissionError(f"Phone measurement for {arc} must be an object")
        times = row.get("session_p50_ms")
        if (
            not isinstance(times, list)
            or len(times) != 3
            or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)
            or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("artifact_sha256")))
        ):
            raise PermissionError(
                f"Phone measurement for {arc} needs three sessions and a model hash"
            )
        tiles = len(_starts(height, side, TILE_OVERLAP)) * len(_starts(width, side, TILE_OVERLAP))
        median = sorted(times)[1]
        if (
            row.get("p50_ms") != median
            or type(row.get("tile_count")) is not int
            or row["tile_count"] != tiles
        ):
            raise PermissionError(f"Phone measurement for {arc} has another median or tile count")
        out[arc] = {"p50_ms": median, "tile_count": tiles}
    return out


def choose_candidate(
    results, phone, *, selection_rule=DEFAULT_SELECTION_RULE, candidates=CANDIDATES
):
    """Require both val denominators, the normal FP limit, and a feasible finish for eight runs.

    Among those, candidates within the phone limit compete by the val rule. If none is within
    the limit, the fastest one on the phone is taken and the condition is reported as unmet.
    """
    rule = approved_selection_rule({"selection_rule": selection_rule})
    order = tuple(candidates)
    eligible = {}
    for arc in order:
        row = results.get(arc)
        if row is None:
            continue
        score = _validation_score(row, rule)
        finish = datetime.fromisoformat(row["seed0_finish"])
        if finish.tzinfo is None:
            raise ValueError("Candidate finish estimate needs an explicit time zone")
        if score is not None and finish < DEADLINE:
            eligible[arc] = score
    if not eligible:
        raise ValueError("No candidate meets the validation and schedule constraints")
    fast = {arc: s for arc, s in eligible.items() if phone[arc]["p50_ms"] <= PHONE_LIMIT_MS}
    if fast:
        winner = _rank(fast, order, rule)
    else:
        winner = min((k for k in order if k in eligible), key=lambda k: phone[k]["p50_ms"])
    return {
        "candidate": winner,
        "scores": eligible,
        "deadline": DEADLINE.isoformat(),
        "phone_condition": "met" if fast else "unmet",
        "phone_p50_ms": {arc: phone[arc]["p50_ms"] for arc in order},
        "phone_limit_ms": PHONE_LIMIT_MS,
    }


def choose_view(val, phone, *, selection_rule=DEFAULT_SELECTION_RULE):
    """Tiles need the val gain and a per-image phone time (p50 x tile count) within the limit."""
    view = view_by_validation(val, selection_rule=selection_rule)
    if view == "tiles" and phone["p50_ms"] * phone["tile_count"] > PHONE_LIMIT_MS:
        if _validation_score(val["whole"], selection_rule) is None:
            raise ValueError("Tiles exceed the phone limit and whole-image inference fails val")
        return "whole"
    return view


def view_selection_scores(val, rule):
    return {
        policy: score
        for policy in ("whole", "tiles")
        if (score := _validation_score(val[policy], rule)) is not None
    }


def view_by_validation(val, *, selection_rule=DEFAULT_SELECTION_RULE):
    rule = approved_selection_rule({"selection_rule": selection_rule})
    eligible = view_selection_scores(val, rule)
    if not eligible:
        raise ValueError("Neither inference method meets the val operating-point constraint")
    return _rank(eligible, ("whole", "tiles"), rule)


def score_test_cases(model, cfg, cases, device, *, policy, noise, split="test"):
    """Score the frozen cohorts. A rehearsal passes split="val" and can hold no test or R0 item."""
    if split not in ("test", "val"):
        raise ValueError("Cohorts are scored on test, or on val for a rehearsal")
    aihub = {f"aihub-{s}" for s in SILOS}
    allowed_cases = FINAL_SETS if split == "test" else aihub
    if not aihub <= set(cases) <= allowed_cases:
        raise ValueError("Unknown or missing integrated evaluation cohort")
    out = {}
    for name, (root, items) in cases.items():
        allowed = {"r0", "test"} if name == "r0" and split == "test" else {split}
        if not items or any(item.split not in allowed for item in items):
            raise ValueError("The frozen test set contains a different split or is empty")
        opts = (root, cfg.model.imgsz, cfg.eval, device, cfg.budget.batch_size)
        clean = scored_views(items, predict_protocol(model, items, *opts, policy=policy), cfg)
        noisy = scored_views(
            items, predict_protocol(model, items, *opts, policy=policy, noise=noise), cfg
        )
        out[name] = {
            "clean": clean,
            "noisy": noisy,
            "noisy_minus_clean": {
                "recall_per_class": [
                    _delta(n, c)
                    for n, c in zip(
                        noisy["recall_per_class"], clean["recall_per_class"], strict=True
                    )
                ],
                "fp_per_normal": _delta(noisy["fp_per_normal_image"], clean["fp_per_normal_image"]),
            },
        }
    return out


def _raw_checkpoint_state(checkpoint):
    raw = checkpoint["model_state"]
    if model_state_sha256(raw) != checkpoint["model_state_sha256"]:
        raise ValueError("Checkpoint state differs from the frozen raw state")
    return raw


def checkpoint_weights(checkpoint, basis):
    if basis == "raw":
        return _raw_checkpoint_state(checkpoint)
    if basis != "ema" or checkpoint["ema_state"]["round"] != checkpoint["round"]:
        raise ValueError("Checkpoint lacks the requested round weights")
    return checkpoint["ema_state"]["shadow"]


def personalize_model(model, checkpoint, silo, train_sets, cfg, device):
    """Train a one-epoch branch from the frozen full-FedAvg round state."""
    r = checkpoint["round"]
    if r not in (20, 40) or silo not in SILOS or checkpoint["inputs"].get("arm") != "fedavg":
        raise ValueError("Personalization requires a full FedAvg checkpoint at round 20 or 40")
    precision = checkpoint["inputs"].get("precision")
    if precision not in PRECISIONS:
        raise PermissionError("Personalization requires the precision sealed in the checkpoint")
    representative = representative_weights(checkpoint["inputs"])
    parent = checkpoint_weights(checkpoint, representative or "raw")
    dataset = train_sets.for_arm(f"local-{silo}", r)[silo]
    model.load_state_dict(parent, strict=True)
    model.to(device)
    e = r * cfg.budget.local_epochs
    seed_everything(derive_seed(cfg.seed, silo, r, "personalization"))
    counters, dropped = Counters(), Counter()
    memory = PeakMemory(device)
    train_epochs(
        model,
        loader_for_epoch=partial(epoch_loader, dataset, cfg, device, dropped),
        epochs=[e],
        optimizer=build_optimizer(model, cfg.optim),
        optim_cfg=cfg.optim,
        total_epochs=cfg.budget.rounds * cfg.budget.local_epochs,
        device=device,
        counters=counters,
        memory=memory,
        nan_patience=cfg.runtime.nan_patience,
        precision=precision,
    )
    return counters.as_dict() | {
        "source_round": r,
        "source_model_state_sha256": model_state_sha256(parent),
        **({"source_basis": representative} if representative else {}),
        "silo": silo,
        "active_images": len(dataset),
        "field_dropped_boxes": dict(dropped),
        "peak_memory": memory.as_dict(),
    }


def _existing_score_bytes(output, name, model_id, identities, identity):
    """Validate the score file the interrupted session already wrote for this model."""
    path = Path(output) / name
    if not path.exists():
        return None
    data = path.read_bytes()
    try:
        saved = json.loads(data)
    except ValueError:
        saved = None
    if (
        not isinstance(saved, dict)
        or (saved.get("model_id"), saved.get("identities")) != (model_id, identities)
        or any(saved.get(k) != v for k, v in identity.items())
        or not isinstance(saved.get("metrics"), dict)
    ):
        raise PermissionError("A score file exists for this model but differs from its approval")
    return data


def score_once(
    ledger,
    output,
    approval,
    model_id,
    checkpoint,
    state,
    identities,
    score,
    *,
    resume_claim=None,
    before_write=None,
):
    """Claim an integrated final-test model. That evaluation excludes common holdout."""
    return _score_once(
        ledger,
        output,
        approval,
        model_id,
        checkpoint,
        state,
        identities,
        score,
        resume_claim=resume_claim,
        before_write=before_write,
    )


def _score_once(
    ledger,
    output,
    approval,
    model_id,
    checkpoint,
    state,
    identities,
    score,
    *,
    resume_claim=None,
    before_write=None,
    on_claim=None,
    allow_holdout=False,
):
    """Claim before calling any test loader. A failed claim or interrupted run cannot auto-reopen.

    A reopened model whose score file was already written is completed from that file without
    another inference, so no model ever has two test scores to choose from.
    """
    if not re.fullmatch(r"e02v2-[a-z0-9-]+", model_id):
        raise ValueError("Invalid integrated evaluation model key")
    identity = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_state_sha256": model_state_sha256(state),
    }
    if (
        approval.get("identities") != identities
        or approval.get("models", {}).get(model_id) != identity
    ):
        raise PermissionError(
            "Frozen evaluation approval does not match code, assets, protocol or model"
        )
    if not allow_holdout and identities.get("holdout") is not False:
        raise PermissionError("Integrated evaluation excludes holdout")
    name = f"{model_id}.json"
    if resume_claim is None and (Path(output) / name).exists():
        raise DuplicateFinalEval("An existing score requires an approved interrupted claim")
    if resume_claim is not None:
        existing = _existing_score_bytes(output, name, model_id, identities, identity)
        if existing is not None:

            def interrupted(rows):
                mine = [(row, digest) for row, digest in rows if row.get("model_id") == model_id]
                if (
                    not (1 <= len(mine) <= 2)
                    or (mine[-1][0].get("event"), mine[-1][1]) != ("claim", resume_claim)
                    or any(row.get(k) != v for row, _ in mine for k, v in identity.items())
                ):
                    raise DuplicateFinalEval(
                        "This evaluation model was already claimed or its resume is invalid"
                    )

            published = publish_bytes(existing, output, name, exclusive=True)
            if before_write is not None:
                before_write()
            append_access_row(
                ledger,
                {
                    "event": "complete",
                    "time_utc": now_utc(),
                    "model_id": model_id,
                    "claim_sha256": resume_claim,
                    "result_sha256": published.sha256,
                    "adopted": True,
                },
                check=interrupted,
            )
            return published
    claim = {"event": "claim", "time_utc": now_utc(), "model_id": model_id, **identity}
    if resume_claim is not None:
        claim["reopened_from"] = resume_claim

    def unique(rows):
        previous = []
        for row, digest in rows:
            if row.get("event") == "complete" and row["model_id"] == model_id:
                raise DuplicateFinalEval("This evaluation model already has a score")
            if row.get("event") != "claim":
                continue
            if row["model_id"] == model_id:
                previous.append((row, digest))
            elif row["model_state_sha256"] == identity["model_state_sha256"]:
                raise DuplicateFinalEval("This evaluation model was already claimed")
        if not previous and resume_claim is None:
            return
        if (
            len(previous) == 1
            and resume_claim == previous[0][1]
            and all(previous[0][0].get(k) == v for k, v in identity.items())
        ):
            return
        raise DuplicateFinalEval(
            "This evaluation model was already claimed or its resume is invalid"
        )

    if before_write is not None:
        before_write()
    claim_sha = append_access_row(ledger, claim, check=unique)
    if on_claim is not None:
        on_claim(claim, claim_sha)
    result = {"model_id": model_id, "identities": identities, **identity, "metrics": score(state)}
    out = publish_bytes(pretty_json_bytes(result), output, name, exclusive=True)
    append_access_row(
        ledger,
        {
            "event": "complete",
            "time_utc": now_utc(),
            "model_id": model_id,
            "claim_sha256": claim_sha,
            "result_sha256": out.sha256,
        },
    )
    return out


def _delta(a, b):
    return None if a is None or b is None else a - b


def _participation_delta(first, second):
    return {
        "ap50": _delta(first["map50"], second["map50"]),
        "recall": _delta(first["recall_macro"], second["recall_macro"]),
    }


def participation(global_scores, local_scores):
    return {
        silo: {"global_minus_local": _participation_delta(global_scores[silo], local)}
        for silo, local in local_scores.items()
    }


def score_raw_personalization(
    global_checkpoint, local_checkpoints, personalized_checkpoints, score, *, representative=None
):
    """Compare a raw one-epoch branch with the selected FedAvg and Local states."""
    silos = set(local_checkpoints)
    if not silos or not silos <= set(SILOS) or silos != set(personalized_checkpoints):
        raise ValueError("Personalized scores must cover the same participating silos")
    if global_checkpoint.get("inputs", {}).get("arm") != "fedavg":
        raise ValueError("Raw personalization requires the full FedAvg checkpoint")
    round_number = global_checkpoint["round"]
    if round_number not in (20, 40) or any(
        checkpoint["round"] != round_number
        for checkpoint in (*local_checkpoints.values(), *personalized_checkpoints.values())
    ):
        raise ValueError("Raw personalization comparison requires one common round 20 or 40")
    basis = representative or "raw"
    global_state = checkpoint_weights(global_checkpoint, basis)
    parent_sha = model_state_sha256(global_state)
    for silo in silos:
        if local_checkpoints[silo].get("inputs", {}).get("arm") != f"local-{silo}":
            raise ValueError(
                f"Raw personalization requires the corresponding Local checkpoint for {silo}"
            )
        branch = personalized_checkpoints[silo].get("inputs", {})
        if (
            branch.get("arm"),
            branch.get("source_model_state_sha256"),
            branch.get("source_basis"),
        ) != (
            f"personalized-{silo}",
            parent_sha,
            representative,
        ):
            raise ValueError(
                f"Personalized checkpoint source differs from the {basis} FedAvg parent for {silo}"
            )
    local_states = {s: checkpoint_weights(ck, basis) for s, ck in local_checkpoints.items()}
    personalized_states = {
        s: _raw_checkpoint_state(ck) for s, ck in personalized_checkpoints.items()
    }
    global_scores = score(global_checkpoint, global_state)
    per_silo = {}
    for silo in sorted(silos):
        local = score(local_checkpoints[silo], local_states[silo])[silo]
        personal = score(personalized_checkpoints[silo], personalized_states[silo])[silo]
        per_silo[silo] = {
            "personalized_minus_global": _participation_delta(personal, global_scores[silo]),
            "personalized_minus_local": _participation_delta(personal, local),
        }
    return {
        "label": f"{basis} 기준",
        "weight_basis": basis,
        "round": round_number,
        "per_silo": per_silo,
    }


def participation_curve(global_history, local_histories, *, basis=None):
    def indices(row):
        val = row["val"] if basis is None else row["extra"]["val_by_weights"][basis]
        return val["per_silo"]

    global_by_round = {row["round"]: indices(row) for row in global_history}
    report = {}
    for silo, history in local_histories.items():
        report[silo] = [
            {
                "round": row["round"],
                **participation(global_by_round[row["round"]], {silo: indices(row)[silo]})[silo],
            }
            for row in history
            if row["round"] in global_by_round
        ]
    return report


def shapley_utility(test):
    scratch = [test[f"aihub-{s}"]["clean"]["recall_per_class"][0] for s in SILOS]
    if any(x is None or not 0 <= x <= 1 for x in scratch):
        raise ValueError("Scratch recall is required in all three test silos")
    return math.fsum(scratch) / 3


def shapley(utilities):
    """Coalition keys are sorted tuples, with () carrying the common initialization utility."""
    coalitions = {c for n in range(4) for c in combinations(SILOS, n)}
    if set(utilities) != coalitions or any(not 0 <= u <= 1 for u in utilities.values()):
        raise ValueError("Exact Shapley requires all eight finite utilities")
    shares, removal = {}, {}
    for silo in SILOS:
        others = tuple(s for s in SILOS if s != silo)
        shares[silo] = math.fsum(
            (utilities[tuple(sorted((*coalition, silo)))] - utilities[coalition]) * weight
            for length, weight in enumerate((1 / 3, 1 / 6, 1 / 3))
            for coalition in combinations(others, length)
        )
        removal[silo] = utilities[SILOS] - utilities[others]
    change = utilities[SILOS] - utilities[()]
    error = math.fsum(shares.values()) - change
    if not math.isclose(error, 0.0, abs_tol=1e-12):
        raise ArithmeticError("Shapley values violate the efficiency identity")
    return {
        "phi": shares,
        "remove_one": removal,
        "full_minus_initial": change,
        "efficiency_error": error,
    }

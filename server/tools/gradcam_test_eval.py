"""Score report Grad-CAM where a detection matches a label in the approved silo test set.

The plan fixes the expected match counts and checkpoint hashes before evaluation.
This command uses the GCT prefix in its evaluation logs and error messages.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from server.report.gradcam import CATEGORIES, METHOD, Cam, GradCam

SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
TAG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
CSV_FIELDS = (
    "image_id", "category_id", "prediction_xyxy", "ground_truth_xyxy",
    "status", "hit", "box_energy_ratio", "box_area_ratio",
)
PLUMBING_WINDOW = 50
PLUMBING_LIMIT = 5


@dataclass(frozen=True)
class ModelPlan:
    expected_tp: int
    checkpoint_sha256: str


@dataclass(frozen=True)
class EvaluationPlan:
    test_commit: str
    test_manifest_sha256: str
    models: dict[str, ModelPlan]
    minimum_pointing: float


def read_plan(path: Path, expected_sha256: str) -> EvaluationPlan:
    from export.e01_common import strict_json

    raw = path.read_bytes()
    if SHA256.fullmatch(expected_sha256) is None or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PermissionError("evaluation plan SHA-256 differs")
    data = strict_json(raw)
    if not isinstance(data, dict) or set(data) != {"test_commit", "test_manifest_sha256", "models", "minimum_pointing"}:
        raise ValueError("invalid evaluation plan fields")
    if (not isinstance(data["test_commit"], str) or COMMIT.fullmatch(data["test_commit"]) is None
            or not isinstance(data["test_manifest_sha256"], str)
            or SHA256.fullmatch(data["test_manifest_sha256"]) is None):
        raise ValueError("invalid test receipt pins")
    threshold = data["minimum_pointing"]
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("minimum_pointing must be between zero and one")
    rows = data["models"]
    if not isinstance(rows, dict) or not rows:
        raise ValueError("the plan must select at least one model")
    models = {}
    for tag, row in rows.items():
        if TAG.fullmatch(tag) is None or not isinstance(row, dict) or set(row) != {"expected_tp", "checkpoint_sha256"}:
            raise ValueError("invalid model plan")
        count, digest = row["expected_tp"], row["checkpoint_sha256"]
        if type(count) is not int or count < 1 or not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
            raise ValueError("invalid model count or checkpoint SHA-256")
        models[tag] = ModelPlan(count, digest)
    return EvaluationPlan(data["test_commit"], data["test_manifest_sha256"], models, float(threshold))


@dataclass(frozen=True)
class HeatmapSample:
    item: object
    category: int
    prediction: np.ndarray
    ground_truth: np.ndarray
    png: bytes | None
    status: str
    reason: str | None


def tp_matches(item, prediction, confidence, match_iou):
    """Return the matched prediction and annotation indices with original-pixel boxes."""
    from training.scoring import greedy_match, iou_matrix

    accepted = np.flatnonzero(prediction.scores >= confidence)
    ground_truth = np.asarray([(x, y, x + w, y + h) for _, x, y, w, h in item.boxes],
                              dtype=float).reshape(-1, 4)
    classes = np.asarray([box[0] for box in item.boxes])
    pred_boxes = prediction.boxes_xyxy[accepted]
    matches = greedy_match(iou_matrix(pred_boxes, ground_truth), prediction.scores[accepted],
                           prediction.det_index[accepted, None] == classes[None, :], match_iou)
    return [(int(index), ground_truth[int(target)]) for index, target in zip(
        accepted, matches, strict=True) if target >= 0]


def measure_heatmap(heatmap, gt, width, height):
    """Score the report's uint8 heatmap, using inclusive integer pixel coordinates."""
    x1, y1, x2, y2 = np.clip(gt, 0, [width, height, width, height])
    area = float((x2 - x1) * (y2 - y1) / (width * height))
    if (heatmap is None or heatmap.shape != (height, width)
            or not np.isfinite(heatmap).all() or np.any(heatmap < 0)):
        return "failed", False, 0.0, area
    total = heatmap.sum(dtype=np.float64)
    if total == 0:
        return "zero", False, 0.0, area
    y, x = divmod(int(np.argmax(heatmap)), width)
    hit = bool(x1 <= x <= x2 and y1 <= y <= y2)
    inside = heatmap[
        int(np.ceil(y1)):int(np.floor(y2)) + 1,
        int(np.ceil(x1)):int(np.floor(x2)) + 1,
    ].sum(dtype=np.float64)
    return "ok", hit, float(inside / total), area


def summarize(rows):
    count = len(rows)
    hits = sum(row["hit"] for row in rows)
    return {
        "tp": count, "hits": hits, "pointing": hits / count if count else None,
        "zero_heatmaps": sum(row["status"] == "zero" for row in rows),
        "failed_heatmaps": sum(row["status"] == "failed" for row in rows),
        "energy": mean(row["box_energy_ratio"] for row in rows) if count else None,
        "area": mean(row["box_area_ratio"] for row in rows) if count else None,
        "energy_gt_area_fraction": (
            sum(row["box_energy_ratio"] > row["box_area_ratio"] for row in rows) / count
            if count else None
        ),
    }


def _heatmap_status(result, width, height):
    if result is None or not result.png:
        reason = result.reason if result is not None else None
        return ("zero" if reason == "empty_heatmap" else "failed"), reason or "missing_heatmap"
    try:
        with Image.open(io.BytesIO(result.png)) as image:
            if image.size != (width, height):
                return "failed", "heatmap_shape_mismatch"
            if image.mode != "L":
                return "failed", "heatmap_mode_mismatch"
            if image.getbbox() is None:
                return "zero", "empty_heatmap"
    except (OSError, ValueError) as exc:
        return "failed", type(exc).__name__
    return "ok", None


def _image_samples(cam, root, item, prediction, matched):
    if not matched:
        return
    size = np.array((item.width, item.height) * 2)
    targets = [
        {"class": CATEGORIES[int(prediction.det_index[i])],
         "xyxy_norm": (prediction.boxes_xyxy[i] / size).tolist()} for i, _ in matched
    ]
    try:
        maps = cam.compute(root / item.rel_path, targets)
    except (RuntimeError, ValueError, OSError) as exc:
        maps = [Cam(reason=type(exc).__name__)] * len(matched)
    if len(maps) != len(matched):
        maps = [Cam(reason="result_count_mismatch")] * len(matched)
    for (index, gt), target, result in zip(matched, targets, maps, strict=True):
        status, reason = _heatmap_status(result, item.width, item.height)
        yield HeatmapSample(item, target["class"], prediction.boxes_xyxy[index], gt,
                            result.png if status == "ok" else None, status, reason)


def _check_plumbing(tag, samples):
    first = list(islice(samples, PLUMBING_WINDOW))
    counts = Counter(sample.status for sample in first)
    failed, zero = counts["failed"], counts["zero"]
    if failed + zero > PLUMBING_LIMIT:
        reasons = Counter(sample.reason for sample in first if sample.reason is not None)
        print(f"GCT_PLUMBING_ABORT {tag} failed={failed} zero={zero} reasons={reasons}", flush=True)
        raise RuntimeError(f"GCT_PLUMBING_ABORT {tag}")
    return first


def _score_samples(samples):
    rows, reasons = [], Counter()
    for sample in samples:
        heatmap = None
        if sample.png is not None:
            with Image.open(io.BytesIO(sample.png)) as image:
                heatmap = np.asarray(image)
        _, hit, energy, area = measure_heatmap(
            heatmap, sample.ground_truth, sample.item.width, sample.item.height)
        if sample.reason is not None:
            reasons[sample.reason] += 1
        rows.append({
            "image_id": sample.item.image_key, "category_id": sample.category,
            "prediction_xyxy": json.dumps(sample.prediction.tolist()),
            "ground_truth_xyxy": json.dumps(sample.ground_truth.tolist()), "status": sample.status,
            "hit": hit, "box_energy_ratio": energy, "box_area_ratio": area,
        })
    return rows, reasons


def _seed_samples(cam, root, items, predictions, matches):
    for item in items:
        yield from _image_samples(cam, root, item, predictions[item.image_key], matches[item.image_key])


def _verify_test_rows(listed, rows, test_runner):
    groups = Counter((row["split"], row["bucket"]) for row in rows)
    count = test_runner.EXPECTED["test"]
    if (listed.get("subset_images.csv") != test_runner.TABLE_SHA
            or set(groups) != {("test", silo) for silo in test_runner.SILOS}
            or len(rows) != count or len({row["image_key"] for row in rows}) != count
            or any(str(row["task_det"]) != "1" or row.get("quarantine") for row in rows)):
        raise PermissionError("GCT test index differs from the approved test receipt")


def _read_test_receipt(work, test_runner, plan):
    from training.e02v2_demo_diagnosis import _read_local_artifact

    folder = work / test_runner.FOLDER
    path = folder / "COMPLETE.json"
    data = _read_local_artifact(path)
    if test_runner._receipt(path, data) != plan.test_manifest_sha256:
        raise PermissionError("GCT test receipt COMPLETE pin differs")
    complete = json.loads(data)
    approval_sha = complete["identities"]["approval_sha256"]
    approval_path, approval = test_runner._read_approval(work, plan.test_commit, approval_sha)
    identities = test_runner._approval_scope(plan.test_commit) | {"approval_sha256": approval_sha}
    if complete["schema"] != test_runner.SCHEMA or complete["identities"] != identities:
        raise PermissionError("GCT test receipt scope differs")
    return folder, complete, approval_path, approval


def _load_models(work, network, test_runner, completed, folder, approval, plan):
    import torch
    from training.e02v2_demo_diagnosis import _read_local_artifact

    from training.checkpoint import model_state_sha256

    models = {}
    for model in test_runner.MODELS:
        if model.group != "fedavg" or model.tag not in plan.models:
            continue
        path, pins, _ = test_runner._report_pins(work, model)
        approved_pin = approval["models"][model.key]
        if pins != approved_pin or pins["raw_sha256"] != plan.models[model.tag].checkpoint_sha256:
            raise PermissionError(f"GCT checkpoint approval differs for {model.tag}")
        data = _read_local_artifact(path)
        digest = test_runner._receipt(path, data)
        if digest != approved_pin["raw_sha256"]:
            raise PermissionError(f"GCT raw checkpoint differs for {model.tag}")
        weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        network.load_state_dict(weights, strict=True)
        identity = {"checkpoint_sha256": digest, "model_state_sha256": model_state_sha256(weights)}
        metrics = test_runner._completed_score(folder / "scores", model.key, completed["identities"],
                                       identity, completed["scores"][model.key])
        if metrics["test"]["tp"] != plan.models[model.tag].expected_tp:
            raise RuntimeError(f"GCT_TP_MISMATCH {model.tag} in the approved test receipt")
        models[model.tag] = (model.key, path, weights, identity)
    if models.keys() != plan.models.keys():
        raise PermissionError("GCT model inventory differs")
    return models


def _prediction_matches(test_runner, items, predictions, tag, expected_tp):
    conf, iou = test_runner.OPERATING["conf"], test_runner.OPERATING["match_iou"]
    pairs = {item.image_key: tp_matches(item, predictions[item.image_key], conf, iou)
             for item in items}
    count = sum(map(len, pairs.values()))
    baseline = test_runner.box_level(items, predictions, conf, iou)["tp"]
    if count != baseline or count != expected_tp:
        raise RuntimeError(f"GCT_TP_MISMATCH {tag} recovered={count} scorer={baseline} "
                           f"expected={expected_tp}")
    return pairs


def _publish_rows(output, tag, rows, failure_reasons, code_commit, identity, model_id, plan):
    from training.hashing import pretty_json_bytes
    from training.store import publish_bytes

    stats = summarize(rows)
    stats.update({
        "by_category": {str(category): summarize([row for row in rows
                                                   if row["category_id"] == category])
                        for category in CATEGORIES},
        "model": tag, "test_model_id": model_id, **identity, "method": METHOD,
        "failure_reasons": dict(failure_reasons),
        "code_commit": code_commit, "test_code_commit": plan.test_commit,
        "test_manifest_sha256": plan.test_manifest_sha256,
    })
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    csv_file = publish_bytes(buffer.getvalue().encode(), output, f"{tag}.csv", exclusive=True)
    stats["detections_csv_sha256"] = csv_file.sha256
    result = publish_bytes(pretty_json_bytes(stats), output, f"{tag}.json", exclusive=True)
    return stats, result.sha256


def run(work, vm, code, code_commit, output, plan, plan_sha256):
    import torch
    from training.e02v2_stage import _stage_splits

    from training import e02v2_demo_test_once as test_runner
    from training.checkpoint import now_utc
    from training.hashing import sha256_file

    if output.exists() or output.is_symlink():
        raise FileExistsError("GCT output already exists")
    folder, test_complete, approval_path, approval = _read_test_receipt(work, test_runner, plan)
    demo = test_runner.demo
    cfg = test_runner.load_config(
        [code / path for path in demo.DEMO_CONFIG_FILES],
        ["model.arch=yolo11s", "model.imgsz=[640,640]", "data.max_normal_fraction=1.0"],
    )
    test_runner._validate_operating(cfg)
    device, gpu, _ = test_runner._require_gpu("l4")
    network = test_runner.build_model("yolo11s", len(demo.CLASSES), cfg.loss, total_epochs=100)
    models = _load_models(work, network, test_runner, test_complete, folder, approval, plan)
    network = network.eval().requires_grad_(False).to(device)
    output.mkdir()  # Exclusive claim. A partial run also prevents another test opening.
    ledger = output / "access.jsonl"
    claims = {
        tag: test_runner.append_access_row(ledger, {"event": "claim", "time_utc": now_utc(),
                                            "model_id": key, **identity})
        for tag, (key, _, _, identity) in models.items()
    }
    print(f"GCT_STARTED {code_commit} {gpu}", flush=True)
    with TemporaryDirectory(dir=vm, prefix="gct-test-") as scratch, test_runner.validation_runtime(cfg):
        root = _stage_splits(work, Path(scratch), demo.SUBSET, approval_path, demo.COMPLETE,
                             ("test",), verify_rows=lambda listed, rows: _verify_test_rows(
                                 listed, rows, test_runner))
        index = test_runner.load_index(root, cfg.data.scheme, demo.CLASSES)
        items = test_runner.select(index, "test", test_runner.SILOS, allow_eval_assets=True)
        if len(items) != test_runner.EXPECTED["test"] or any(item.split != "test" for item in items):
            raise PermissionError("GCT silo test census differs")

        detections = {}
        # All model counts must pass the test receipt check before any Grad-CAM computation starts.
        with torch.inference_mode():
            for tag, (_, _, weights, _) in models.items():
                network.load_state_dict(weights, strict=True)
                (predictions,) = test_runner.predict(
                    network, items, root=root, imgsz=tuple(cfg.model.imgsz),
                    posts=[test_runner.PostCfg.eval_mode(cfg.eval)], device=device,
                    batch_size=cfg.budget.batch_size,
                )
                detections[tag] = (predictions, _prediction_matches(
                    test_runner, items, predictions, tag, plan.models[tag].expected_tp))

        # Probe all seeds before calculating or publishing any localization score.
        guarded = {}
        for tag, (_, path, weights, identity) in models.items():
            predictions, matches = detections[tag]
            network.load_state_dict(weights, strict=True)
            cam = GradCam(path, "cuda", checkpoint_sha256=identity["checkpoint_sha256"])
            cam.models["cuda"] = network
            samples = _seed_samples(cam, root, items, predictions, matches)
            guarded[tag] = (_check_plumbing(tag, samples), samples)

        stats, pins = {}, {}
        for tag, (key, _, weights, identity) in models.items():
            first, remaining = guarded.pop(tag)
            network.load_state_dict(weights, strict=True)
            rows, reasons = _score_samples(chain(first, remaining))
            if len(rows) != plan.models[tag].expected_tp:
                raise RuntimeError(f"GCT_TP_MISMATCH {tag} output={len(rows)}")
            metrics, digest = _publish_rows(output, tag, rows, reasons, code_commit, identity, key, plan)
            stats[tag], pins[tag] = metrics, digest
            test_runner.append_access_row(ledger, {"event": "complete", "time_utc": now_utc(),
                                           "model_id": key, "claim_sha256": claims[tag],
                                           "result_sha256": digest})
            print(f"GCT_MODEL_DONE {tag} tp={metrics['tp']} pointing={metrics['pointing']:.6f} "
                  f"energy={metrics['energy']:.6f} area={metrics['area']:.6f}", flush=True)

    means = {}
    for key in ("pointing", "energy", "area", "energy_gt_area_fraction"):
        values = [metrics[key] for metrics in stats.values()]
        means[key] = {"mean": mean(values), "min": min(values), "max": max(values)}
    complete = test_runner.publish_bytes(test_runner.pretty_json_bytes({
        "schema": "nova508.gradcam-test/v1", "method": METHOD,
        "code_commit": code_commit, "test_code_commit": plan.test_commit,
        "test_manifest_sha256": plan.test_manifest_sha256, "test_approval_sha256": test_complete["identities"]["approval_sha256"],
        "cohort": "silo_test", "images": len(items), "scores": pins,
        "detections_csv": {tag: row["detections_csv_sha256"] for tag, row in stats.items()},
        "access_sha256": sha256_file(ledger), "model_summary": means, "evaluation_plan_sha256": plan_sha256,
        "pointing_pass": means["pointing"]["mean"] >= plan.minimum_pointing,
        "energy_pass": means["energy"]["mean"] > means["area"]["mean"],
    }), output, "COMPLETE.json", exclusive=True)
    print(f"GCT_DONE {complete.sha256}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "vm", "code", "output", "plan"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if COMMIT.fullmatch(args.code_commit) is None:
        parser.error("--code-commit must be a full source commit")
    plan = read_plan(args.plan, args.plan_sha256)
    run(args.work, args.vm, args.code, args.code_commit, args.output, plan, args.plan_sha256)


if __name__ == "__main__":
    main()

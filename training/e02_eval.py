"""Score G4-approved models on R0 or the E01 test and holdout under a distinct result root."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import torch

from training.data import load_index, select
from training.device import resolve_device
from training.e02_subset import SCHEMA as SUBSET_SCHEMA
from training.evaluate import DuplicateFinalEval, coco_map, greedy_recall, predict, scorer_info
from training.final_eval import _index, _model, verify_run
from training.hashing import pretty_json_bytes, sha256_file
from training.importer import IMPORT_MARKER, REQUIRED, subset_manifest
from training.paths import check_data_source
from training.postprocess import PostCfg
from training.scoring import scorer_sha256
from training.store import publish_bytes

GATE_SCHEMA = "nova508.e02.eval_gate/v1"
RESULT_SCHEMA = "nova508.e02.eval_result/v1"
SUITES = ("r0", "legacy")
E01_R0_POLICIES = ("scratch_present", "scratch_only")


def _review_items(items, experiment, e01_policy):
    if not items or any(item.split != "r0" or item.is_normal or not item.boxes for item in items):
        raise ValueError("R0 must contain only verified defect images")
    if experiment == "E02":
        return list(items)
    if e01_policy not in E01_R0_POLICIES:
        raise ValueError("G4 must pin E01's R0 scratch-photo selection rule")
    chosen = []
    for item in items:
        boxes = tuple(b for b in item.boxes if b[0] == 0)
        if boxes and (e01_policy == "scratch_present" or len(boxes) == len(item.boxes)):
            chosen.append(replace(item, boxes=boxes))
    if not chosen:
        raise ValueError("No R0 photos with scratch ground truth")
    return chosen


def r0_metrics(items, predictions, operating, aihub_ids, max_det_eval):
    n = len(aihub_ids)
    ap = coco_map(items, predictions, n, max_det_eval)["map50_per_class"]
    matched, gt, matched_photos, gt_photos = ([0] * n for _ in range(4))
    for item in items:
        hits, labels = greedy_recall([item], operating, n, 0.5)
        for cls, (hit, label) in enumerate(zip(hits, labels, strict=True)):
            matched[cls] += hit
            gt[cls] += label
            matched_photos[cls] += hit > 0
            gt_photos[cls] += label > 0

    def ratio(num, den):
        return num / den if den else None

    return {
        "n_images": len(items),
        "n_groups": len({item.group_id for item in items}),
        "by_class": {
            str(cat): {
                "ap50": ap[i],
                "operating_box_recall": ratio(matched[i], gt[i]),
                "operating_image_detection_rate": ratio(matched_photos[i], gt_photos[i]),
                "n_gt_boxes": gt[i],
                "n_matched_boxes": matched[i],
                "n_gt_images": gt_photos[i],
                "n_detected_images": matched_photos[i],
            }
            for i, cat in enumerate(aihub_ids)
        },
    }


def _legacy_metrics(items, predictions, operating, max_det_eval):
    if any(box[0] != 0 for item in items for box in item.boxes):
        raise ValueError("E01 test and holdout have only scratch ground truth")
    n_flaking = sum(int((operating[item.image_key].det_index == 1).sum()) for item in items)
    return {
        "n_images": len(items),
        "scratch_ap50": coco_map(items, predictions, 2, max_det_eval)["map50_per_class"][0],
        "n_flaking_detections": n_flaking,
        "flaking_detections_per_image": n_flaking / len(items) if items else None,
    }


def _gate(path, suite, run_id, data, exclusions):
    gate = json.loads(path.read_bytes())
    if (
        gate.get("schema") != GATE_SCHEMA
        or gate.get("suite") != suite
        or gate.get("eval_code_sha256") != sha256_file(Path(__file__))
        or gate.get("shared_scorer_sha256") != scorer_sha256()
        or gate.get("data_complete_sha256") != (data / "COMPLETE").read_text().strip()
    ):
        raise ValueError("G4 identity does not match the suite, scoring code, or data")
    ck = gate.get("checkpoint_sha256s", {}).get(run_id)
    if not isinstance(ck, str) or not re.fullmatch(r"[0-9a-f]{64}", ck):
        raise ValueError("Model checkpoint is missing from G4")
    if suite == "legacy" and (
        exclusions is None or sha256_file(exclusions) != gate.get("test_reviewed_x_sha256")
    ):
        raise ValueError("G4 must pin the E01 test review-X metadata")
    return gate, ck


def _require_import(data, kind, approved_complete):
    if kind == "synthetic":
        return
    marker = data / IMPORT_MARKER
    if (
        not marker.is_file()
        or json.loads(marker.read_bytes()).get("source_complete") != approved_complete
    ):
        raise ValueError("Stage and import the G4-approved dataset on the Colab VM")
    listed = subset_manifest(data)
    for name in REQUIRED:
        if sha256_file(data / name) != listed[name]:
            raise ValueError("Imported evaluation metadata differs from the approved subset")


def _legacy_sets(run, data, approval, test_reviewed_x):
    _, index = _index(run, data, approval)
    if index.class_map.det_aihub_ids != (302, 303):
        raise ValueError("Legacy evaluation requires an E02 model")
    silos = run.cfg.data.silos
    test = select(index, "test", silos, allow_eval_assets=True)
    holdout = select(index, "holdout", silos, allow_eval_assets=True)
    keys = json.loads(test_reviewed_x.read_bytes())["image_keys"]
    cut = set(keys)
    if len(keys) != 2 or len(cut) != 2 or not cut <= {item.image_key for item in test}:
        raise ValueError("Expected two reviewed-X keys scoped to E01 test")
    sets = {
        "test": test,
        "test_by_silo": {s: [item for item in test if item.bucket == s] for s in silos},
        "test_without_reviewed_x": [item for item in test if item.image_key not in cut],
        "holdout": holdout,
    }
    return test + holdout, sets


def score(
    *,
    work: Path,
    run_id: str,
    data: Path,
    approval: Path | None,
    gate_path: Path,
    suite: str,
    device: torch.device,
    test_reviewed_x: Path | None = None,
):
    if suite not in SUITES or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", run_id):
        raise ValueError("Invalid E02 evaluation suite or run ID")
    output = work / "e02_eval" / suite / run_id
    if output.exists():
        raise DuplicateFinalEval(f"{run_id}/{suite} already has an evaluation claim or result")
    kind = check_data_source(data, approval)
    gate, ck = _gate(gate_path, suite, run_id, data, test_reviewed_x)
    _require_import(data, kind, gate["data_complete_sha256"])
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    if kind != "synthetic" and (gpu is None or not re.search(r"\bT4\b", gpu)):
        raise ValueError("Real E02 evaluation requires a T4 GPU")
    run = verify_run(work, run_id, expected_checkpoint_sha256=ck)
    cfg = run.cfg
    expected_nc = {"E01": 1, "E02": 2}.get(cfg.experiment)
    if expected_nc != cfg.model.nc or (suite == "legacy" and cfg.experiment != "E02"):
        raise ValueError("The model is outside the suite's experiment and class contract")
    if (cfg.eval.conf_deploy, cfg.eval.match_iou) != (0.25, 0.5):
        raise ValueError("The model evaluation settings differ from the E02 operating point")

    if suite == "r0":
        meta = json.loads((data / "meta.json").read_bytes())
        if (meta.get("schema"), meta.get("purpose")) != (SUBSET_SCHEMA, "r0"):
            raise ValueError("R0 evaluation requires the separate R0 subset")
        index = load_index(data, cfg.data.scheme)
        if index.class_map.det_aihub_ids != (302, 303):
            raise ValueError("Unexpected R0 class map")
        items = _review_items(index.items, cfg.experiment, gate.get("e01_r0_policy"))
    else:
        items, sets = _legacy_sets(run, data, approval, test_reviewed_x)
    if not items:
        raise ValueError("The E02 evaluation set is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise DuplicateFinalEval(f"{run_id}/{suite} already has an evaluation claim") from exc
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    identity = {
        "run_id": run_id,
        "suite": suite,
        "experiment": cfg.experiment,
        "checkpoint_sha256": ck,
        "model_state_sha256": run.model_state_sha256,
        "training_result_sha256": run.result_sha256,
        "data_complete_sha256": gate["data_complete_sha256"],
        "gate_sha256": sha256_file(gate_path),
        "opened_utc": stamp,
        "gpu": gpu,
    }
    publish_bytes(pretty_json_bytes(identity), output, "opened.json", exclusive=True)
    start = time.perf_counter()
    model = _model(run, device)
    predictions, operating = predict(
        model,
        items,
        root=data,
        imgsz=cfg.model.imgsz,
        device=device,
        batch_size=cfg.budget.batch_size,
        posts=[PostCfg.eval_mode(cfg.eval), PostCfg.deploy_mode(cfg.eval)],
    )
    cap = cfg.eval.max_det_eval
    if suite == "r0":
        scores = r0_metrics(items, predictions, operating, (302, 303)[:expected_nc], cap)
    else:
        scores = {
            name: _legacy_metrics(sets[name], predictions, operating, cap)
            for name in ("test", "test_without_reviewed_x", "holdout")
        }
        scores["test_by_silo"] = {
            silo: _legacy_metrics(rows, predictions, operating, cap)
            for silo, rows in sets["test_by_silo"].items()
        }
    result = {
        **identity,
        "schema": RESULT_SCHEMA,
        "interpretation": "redesigned_evaluation" if suite == "legacy" else "reviewed_defects_r0",
        "e01_r0_policy": gate.get("e01_r0_policy") if cfg.experiment == "E01" else None,
        "scores": scores,
        "elapsed_s": time.perf_counter() - start,
        "scorer": scorer_info(cfg.eval),
    }
    published = publish_bytes(pretty_json_bytes(result), output, "result.json", exclusive=True)
    return {"run_id": run_id, "suite": suite, "result_sha256": published.sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--run-id", required=True)
    for name in ("work", "data", "approval", "gate"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--test-reviewed-x", type=Path)
    args = parser.parse_args()
    try:
        result = score(
            work=args.work,
            run_id=args.run_id,
            data=args.data,
            approval=args.approval,
            gate_path=args.gate,
            suite=args.suite,
            test_reviewed_x=args.test_reviewed_x,
            device=resolve_device("cuda"),
        )
    except OSError as exc:
        name = Path(exc.filename).name if exc.filename else type(exc).__name__
        parser.exit(1, f"E02 evaluation refused or interrupted: {name}\n")
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"E02 evaluation refused or interrupted: {exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

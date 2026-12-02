"""Score the interim demo weights on approved val: detection table and photo-level diagnosis.

The app looks up the cause and the recommended action by the defect category it detected in a
photo. So a photo's diagnosis is right when the set of detected categories equals the set of
labelled categories. Runs after training in the same Colab VM. Reads val only.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, os.getcwd())

import argparse
import errno
import io
import json
import stat
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch

from training import e02v2_demo as demo
from training.checkpoint import model_state_sha256, read_checkpoint
from training.config import load_config
from training.data import load_index, select
from training.e02_colab import redact_mount
from training.e02v2_arrivals import SILOS
from training.e02v2_colab import _require_gpu
from training.e02v2_eval import DIAGNOSIS_NAMES as NAMES
from training.e02v2_eval import photo_level, size_recall
from training.e02v2_stage import stage_splits
from training.evaluate import Detections, coco_map
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.model import build_model
from training.seed import configure_determinism
from training.store import find_by_sha, publish_bytes

SCHEMA = "nova508.e02v2.demo-diagnosis/v1"
FAMILIES = ("demo_interim", "demo_interim_fedavg")
CHECKPOINT_NAMES = {"raw": "demo_last_raw.pt", "ema": "demo_last_ema.pt"}


def _ratio(a, b):
    return a / b if b else None


def _one_class(items, predictions, index):
    """The single-category view used for box-level precision and recall."""
    kept = [
        replace(it, boxes=tuple((0, *box[1:]) for box in it.boxes if box[0] == index))
        for it in items
    ]
    out = {}
    for key, pred in predictions.items():
        keep = pred.det_index == index
        out[key] = Detections(pred.boxes_xyxy[keep], pred.scores[keep], pred.det_index[keep] * 0)
    return kept, out


def box_level(items, predictions, conf, iou):
    accepted = {}
    for key, pred in predictions.items():
        keep = pred.scores >= conf
        accepted[key] = Detections(pred.boxes_xyxy[keep], pred.scores[keep], pred.det_index[keep])
    bins = size_recall(items, accepted, iou)["all"]
    tp = sum(row["tp"] for row in bins.values())
    fn = sum(row["fn"] for row in bins.values())
    fp = sum(map(len, accepted.values())) - tp
    return {
        "conf": conf,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "small_recall_640": bins["small"]["recall"] if "small" in bins else None,
    }


def table(items, predictions, classes, cfg, selected_conf):
    """Everything compared for one model: AP, box precision and recall, photo-level diagnosis."""
    thresholds = sorted({*demo.THRESHOLDS, selected_conf})
    m = coco_map(items, predictions, len(classes), cfg.eval.max_det_eval)
    by_category = {}
    for c in classes:
        one_items, one_preds = _one_class(items, predictions, c)
        by_category[NAMES.get(c, str(c))] = {
            "ap50": m["map50_per_class"][c],
            "boxes": {
                str(t): box_level(one_items, one_preds, t, cfg.eval.match_iou) for t in thresholds
            },
        }
    return {
        "selected_conf": selected_conf,
        "map50": m["map50"],
        "map50_95": m["map50_95"],
        "by_category": by_category,
        "photo": {str(t): photo_level(items, predictions, t, classes) for t in thresholds},
    }


def _baseline_predictions(work, items, root, cfg, device):
    directory = work / "checkpoints" / demo.BASELINE_ID
    verified = find_by_sha(directory, "round_0020.pt", demo.BASELINE_CHECKPOINT_SHA)
    path = verified.path if verified else directory / "round_0020.pt"
    if not path.is_file() or sha256_file(path) != demo.BASELINE_CHECKPOINT_SHA:
        return None
    state = read_checkpoint(path)["model_state"]
    if model_state_sha256(state) != demo.BASELINE_STATE_SHA:
        return None
    model = build_model("yolo11n", 1, cfg.loss, total_epochs=100).to(device)
    model.load_state_dict(state, strict=True)
    return demo._predictions(model, items, root, cfg, device, demo.INPUT)


def _read_local_artifact(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError("Diagnosis artifact must not be a symbolic link") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PermissionError("Diagnosis artifact must be a regular file")
        with os.fdopen(fd, "rb", closefd=False) as file:
            return file.read()
    finally:
        os.close(fd)


def read_run_report(work, family, run_tag):
    if family not in (*FAMILIES, demo.LOCAL_FAMILY):
        raise ValueError("Unknown demo family")
    demo.validate_demo_tag(family, run_tag)
    root = work / "e02v2"
    output = root / family / run_tag
    if any(p.is_symlink() for p in (root, output.parent, output)):
        raise PermissionError("Diagnosis run directory must not be a symbolic link")
    report_bytes = _read_local_artifact(output / "val_report.json")
    report = json.loads(report_bytes)
    if family == demo.LOCAL_FAMILY:
        marker = json.loads(_read_local_artifact(output / "val_report.json.complete.json"))
        if marker != {
            "name": "val_report.json",
            "size": len(report_bytes),
            "sha256": sha256_bytes(report_bytes),
        } or (report.get("silos"), report.get("rounds_done")) != (
            [run_tag.removeprefix("local_")],
            20,
        ):
            raise PermissionError(
                "Local validation report is incomplete or belongs to another silo"
            )
    pins = report.get("checkpoints")
    if (
        not isinstance(pins, dict)
        or pins.keys() != CHECKPOINT_NAMES.keys()
        or any(
            not isinstance(pins[kind], dict) or pins[kind].get("path") != name
            for kind, name in CHECKPOINT_NAMES.items()
        )
    ):
        raise PermissionError("Diagnosis checkpoint names do not match the approved run files")
    return output, report_bytes, report


def prepare_validation(work, vm, code, report, *, splits=demo.SPLITS):
    approval = demo.require_demo_approval(work)
    device, gpu, _ = _require_gpu()
    arch = report.get("arch", demo.ARCH)
    width, height = report.get("input_wh", demo.INPUT)
    cfg = load_config(
        [code / "configs/train/base.yaml", code / "configs/train/e02_v1.yaml"],
        [
            f"model.arch={arch}",
            f"model.imgsz=[{width},{height}]",
            f"model.init_file_sha256={json.dumps(report['pretrained_sha256'])}",
            f"runtime.num_workers={report['num_workers']}",
            "data.max_normal_fraction=1.0",
        ],
    )
    root = stage_splits(
        work, vm / "subsets", demo.SUBSET, approval, demo.COMPLETE, splits, reuse=True
    )
    val = select(load_index(root, cfg.data.scheme, demo.CLASSES), "val", SILOS)
    if len(val) != report["val_images"]:
        raise ValueError("Validation set differs from the one in the training report")
    return root, val, cfg, device, gpu


@contextmanager
def validation_runtime(cfg):
    old = configure_determinism(cfg.runtime.deterministic)
    old_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_tf32
        configure_determinism(old)


def validation_predictions(
    output, report, val, root, cfg, device, *, kinds=tuple(CHECKPOINT_NAMES), predictor=None
):
    predictor = demo._predictions if predictor is None else predictor
    model = build_model(cfg.model.arch, len(demo.CLASSES), cfg.loss, total_epochs=demo.PLAN).to(
        device
    )
    for kind in kinds:
        name = CHECKPOINT_NAMES[kind]
        pin = report["checkpoints"][kind]
        payload = _read_local_artifact(output / name)
        if sha256_bytes(payload) != pin["sha256"]:
            raise PermissionError("Demo weights differ from the training report")
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        yield kind, predictor(model, val, root, cfg, device)


def run(work, vm, code, family, run_tag):
    output, report_bytes, report = read_run_report(work, family, run_tag)
    root, val, cfg, device, gpu = prepare_validation(work, vm, code, report)
    classes = tuple(range(len(demo.CLASSES)))
    models, kept = {}, {}
    with validation_runtime(cfg):
        for kind, predictions in validation_predictions(output, report, val, root, cfg, device):
            kept[kind] = predictions
            reported = report["by_checkpoint"][kind]["val"]
            models[kind] = table(val, predictions, classes, cfg, reported["selected_conf"]) | {
                "checkpoint_sha256": report["checkpoints"][kind]["sha256"],
                "map50_in_training_report": reported["map50"],
            }
        scratch_items = _one_class(val, {}, 0)[0]
        for kind, predictions in kept.items():
            models[kind]["scratch_only_labels"] = table(
                scratch_items,
                _one_class(val, predictions, 0)[1],
                (0,),
                cfg,
                report["by_checkpoint"][kind]["scratch"]["selected_conf"],
            )
        baseline = _baseline_predictions(work, val, root, cfg, device)
        if baseline is not None:
            conf = (report["scratch_same_val"]["e01_fedavg_seed0"] or {}).get("selected_conf", 0.25)
            models["e01_fedavg_seed0"] = {
                "note": "Current phone model. It detects scratch only, so flaking is never shown.",
                "all_categories": table(val, baseline, classes, cfg, conf),
                "scratch_only_labels": table(scratch_items, baseline, (0,), cfg, conf),
            }
    result = {
        "schema": SCHEMA,
        "family": family,
        "run_tag": run_tag,
        "code_commit": report["code_commit"],
        "val_report_sha256": sha256_bytes(report_bytes),
        "selected_checkpoint": report["selected_checkpoint"],
        "arch": cfg.model.arch,
        "input_wh": list(cfg.model.imgsz),
        "gpu": gpu,
        "split": "val",
        "val_images": len(val),
        "definition": (
            "photo: detected category set equals labelled category set at the confidence "
            "threshold; boxes: IoU-matched precision and recall per category"
        ),
        "models": models,
    }
    return publish_bytes(pretty_json_bytes(result), output, "diagnosis_val.json", exclusive=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vm", "code"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--run-tag", required=True)
    a = p.parse_args()
    try:
        print(run(a.work, a.vm, a.code, a.family, a.run_tag).sha256)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        p.exit(1, redact_mount(str(exc), a.work) + "\n")


if __name__ == "__main__":
    main()

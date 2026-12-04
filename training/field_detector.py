"""Run the separate YOLO11x field-adaptation preparation, training, validation and video stages locally."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml

from training.device import resolve_device
from training.e02_augment import local_cache_dir
from training.e02v2_stage import stage_splits
from training.field_detector_data import (
    CLASS_IDS,
    aihub_rows,
    field_manifest,
    field_rows,
    label_audit,
    write_dataset,
    write_yolo,
)
from training.field_detector_inference import NAMES, SIDE, Detector, infer_video, validation
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file

EPOCHS = 30
ULTRALYTICS = "8.4.184"
BATCHES = {"A100": 8, "L4": 4, "T4": 2}
PUBLIC_INIT_SHA256 = "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"
AUGMENT = {
    "mosaic": 1.0,
    "close_mosaic": 15,
    "mixup": 0.10,
    "scale": 0.50,
    "translate": 0.12,
    "degrees": 12.0,
    "shear": 4.0,
    "perspective": 0.0006,
    "hsv_h": 0.03,
    "hsv_s": 0.75,
    "hsv_v": 0.50,
    "fliplr": 0.50,
    "flipud": 0.08,
}
PIXEL_AUGMENT = {
    "MotionBlur": {"blur_limit": (3, 5), "p": 0.07},
    "GaussNoise": {"std_range": (0.015, 0.05), "p": 0.20},
    "ImageCompression": {"quality_range": (45, 90), "p": 0.28},
    "CLAHE": {"clip_limit": (1.0, 2.0), "p": 0.18},
    "RandomBrightnessContrast": {"brightness_limit": 0.24, "contrast_limit": 0.28, "p": 0.45},
    "Downscale": {"scale_range": (0.82, 0.95), "p": 0.04},
}


def verified(path, sha):
    path = path.resolve(strict=True)
    if not path.is_file() or sha256_file(path) != sha:
        raise PermissionError(f"SHA-256 does not match {path.name}")
    return path


def prepare(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.subset_id):
        raise ValueError("Supply a bare subset identifier")
    archive = verified(args.field_zip, args.field_zip_sha256)
    scratch = local_cache_dir(args.scratch, True).parent
    scratch.mkdir(parents=True, exist_ok=True)
    approval = args.approval.resolve(strict=True)
    base_root = stage_splits(
        args.work.resolve(),
        scratch,
        args.subset_id,
        approval,
        args.subset_complete_sha256,
        ("train", "val"),
        reuse=True,
    )
    ai_hub = aihub_rows(base_root.resolve())
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("Choose a new field preparation output folder")
    with zipfile.ZipFile(archive) as zipped, TemporaryDirectory(dir=out.parent) as scratch_path:
        stage = Path(scratch_path)
        entries, _ = field_manifest(zipped, CLASS_IDS)
        field = field_rows(zipped, entries, stage / "field")
        audit = label_audit(ai_hub + field)
        if audit["issues"]:
            raise ValueError(
                f"Found {len(audit['issues'])} malformed or coincident field/AI Hub boxes"
            )
        target = stage / "dataset"
        counts = write_yolo(ai_hub + field, target, workers=args.workers)
        write_dataset(target, final_root=out)
        report = {
            "schema": "shield.field-dataset/v1",
            "subset_complete_sha256": args.subset_complete_sha256,
            "field_zip_sha256": args.field_zip_sha256,
            "validation_index_sha256": sha256_file(target / "validation.json"),
            "counts": counts,
            "labels_audit": audit,
        }
        write_json(target / "prepared.json", report)
        target.rename(out)
    print(json.dumps({"dataset": str(out / "dataset.yaml"), "counts": counts}, ensure_ascii=False))


def train_data(dataset):
    config = yaml.safe_load(dataset.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) - {"train", "val", "path", "names", "nc"}:
        raise ValueError("Use a local train/val YOLO YAML with no test or download entry")
    names = config.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != NAMES or config.get("nc", 2) != 2:
        raise ValueError("YOLO classes must be scratch_302 and flaking_303, in that order")
    root = Path(config.get("path", "."))
    root = (dataset.parent / root).resolve(strict=True)
    for split in ("train", "val"):
        paths = config.get(split)
        if isinstance(paths, str):
            paths = [paths]
        if not paths or not isinstance(paths, list):
            raise ValueError(f"Supply local {split} image directories")
        for value in paths:
            resolved = (root / value).resolve(strict=True)
            if not resolved.is_dir() or not resolved.is_relative_to(root):
                raise ValueError(f"Each {split} path must be a directory inside the dataset root")
    return {**config, "path": str(root), "names": names}


def write_json(path, report):
    with path.open("xb") as stream:
        stream.write(pretty_json_bytes(report))


def training_options(device, batch, workers):
    import albumentations as A

    return {
        "epochs": EPOCHS,
        "imgsz": SIDE,
        "batch": batch,
        "workers": workers,
        "device": str(device),
        "amp": True,
        "cache": False,
        "patience": 0,
        "save": True,
        "save_period": 3,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "cos_lr": True,
        "seed": 0,
        "val": True,
        "plots": False,
        "deterministic": True,
        **AUGMENT,
        "augmentations": [getattr(A, name)(**kw) for name, kw in PIXEL_AUGMENT.items()],
    }


def resume_epoch(model):
    meta = model.ckpt
    expected = {
        "imgsz": SIDE,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "epochs": EPOCHS,
        "seed": 0,
        "amp": True,
        "cos_lr": True,
        "close_mosaic": 15,
        "deterministic": True,
    }
    completed = meta.get("epoch", -1) + 1
    if (
        model.task != "detect"
        or model.names != NAMES
        or meta.get("version") != ULTRALYTICS
        or not 0 < completed < EPOCHS
        or not meta.get("optimizer")
        or not meta.get("ema")
        or any(meta["train_args"].get(key) != value for key, value in expected.items())
    ):
        raise ValueError(
            "Resume requires an unstripped field-recipe checkpoint with EMA and optimizer"
        )
    return completed


@torch.inference_mode()
def same_model_amp_check(model):
    parameter = next(model.parameters())
    sample = torch.linspace(0, 1, 320 * 320, device=parameter.device).reshape(1, 1, 320, 320)
    sample = sample.repeat(1, 3, 1, 1)
    was_training = model.training
    model.eval()
    try:
        full = model(sample)[0]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            reduced = model(sample)[0].float()
        stable = (
            torch.isfinite(full).all()
            and torch.isfinite(reduced).all()
            and torch.allclose(full[:, :4], reduced[:, :4], rtol=0.02, atol=2)
            and torch.allclose(full[:, 4:], reduced[:, 4:], rtol=0.02, atol=0.025)
        )
        if not stable:
            raise RuntimeError("Field YOLO11x AMP output failed the finite/coordinate probe")
        return True
    finally:
        model.train(was_training)


def train(args, checkpoint, device):
    from ultralytics import YOLO, settings
    from ultralytics.engine import trainer as ultra_trainer

    if device.type != "cuda":
        raise ValueError("The 30-epoch field recipe requires NVIDIA CUDA")
    gpu = torch.cuda.get_device_name(device)
    batch = args.batch or next((batch for name, batch in BATCHES.items() if name in gpu), None)
    if batch is None:
        raise ValueError("Supply --batch for a CUDA device without a recorded batch size")
    if not args.resume and args.weights_sha256 != PUBLIC_INIT_SHA256:
        raise PermissionError(
            "Fresh field training requires the official pinned YOLO11x initializer"
        )
    if args.resume and not (args.results_csv and args.previous_best and args.previous_best_sha256):
        raise ValueError(
            "Resume requires --results-csv, --previous-best and --previous-best-sha256"
        )
    dataset = train_data(args.dataset.resolve(strict=True))
    settings.update(
        dict.fromkeys(
            ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb"),
            False,
        )
    )
    model = YOLO(str(checkpoint))
    first_epoch = 1
    if args.resume:
        completed = resume_epoch(model)
        first_epoch = completed + 1
        with args.results_csv.open(newline="", encoding="utf-8-sig") as stream:
            epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
        if epochs != list(range(1, first_epoch)):
            raise ValueError("Previous results.csv must contain exactly the completed epoch rows")
        best = verified(args.previous_best, args.previous_best_sha256)
    out = args.output.resolve()
    out.mkdir(parents=True)
    if args.resume:
        shutil.copyfile(args.results_csv, out / "results.csv")
        (out / "weights").mkdir()
        shutil.copyfile(best, out / "weights/best.pt")
    frozen = out / "dataset.yaml"
    frozen.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    options = training_options(device, batch, args.workers)
    with patch.object(ultra_trainer, "check_amp", same_model_amp_check):
        model.train(data=str(frozen), save_dir=str(out), resume=args.resume, **options)
    with (out / "results.csv").open(newline="", encoding="utf-8-sig") as stream:
        epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
    if epochs != list(range(1, EPOCHS + 1)):
        raise RuntimeError("Only a partial field training run was written")
    write_json(
        out / "train_report.json",
        {
            "schema": "shield.field-train/v1",
            "device": str(device),
            "gpu": gpu,
            "first_epoch": first_epoch,
            "epochs": EPOCHS,
            "requested_batch": batch,
            "actual_batch": model.trainer.batch_size,
            "dataset_sha256": sha256_file(frozen),
            "initializer_sha256": args.weights_sha256,
            "best_sha256": sha256_file(out / "weights/best.pt"),
        },
    )


def select(args, detector):
    root = args.dataset_root.resolve(strict=True)
    index = root / "validation.json"
    identity = sha256_file(index)
    report = validation(detector, root, basis=args.field_val_basis)
    if sha256_file(index) != identity:
        raise RuntimeError("Validation index changed while scoring")
    write_json(
        args.output,
        {
            "schema": "shield.field-validation/v1",
            "scope": "validation-only",
            "best_sha256": args.weights_sha256,
            "validation_index_sha256": identity,
            **report,
        },
    )


def video(args, detector):
    source = verified(args.video, args.video_sha256)
    policy_bytes = args.validation_report.read_bytes()
    policy_doc = json.loads(policy_bytes)
    if policy_doc.get("best_sha256") != args.weights_sha256:
        raise PermissionError("The validation policy is bound to a different checkpoint")
    policy = policy_doc["field_val"]["selected"]
    if args.output.exists():
        raise FileExistsError("Choose a new predictions path")
    with TemporaryDirectory(dir=args.output.parent) as staging:
        predictions = Path(staging) / "predictions.jsonl"
        stats = infer_video(detector, source, policy, predictions)
        totals = Counter()
        detection_frames = 0
        with predictions.open(encoding="utf-8") as stream:
            for line in stream:
                boxes = json.loads(line)["dets"]
                detection_frames += bool(boxes)
                totals.update(NAMES[box[5]] for box in boxes)
        # Link is exclusive on the same filesystem; a partial run never claims the final name.
        os.link(predictions, args.output)
    return {
        "scope": "video-inference-only",
        **stats,
        "detection_frames": detection_frames,
        "box_observations_by_class": dict(totals),
        "video_sha256": args.video_sha256,
        "checkpoint_sha256": args.weights_sha256,
        "predictions_sha256": sha256_file(args.output),
        "validation_report_sha256": sha256_bytes(policy_bytes),
        "policy": policy,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    prep = phases.add_parser(
        "prepare", help="stage approved train/val and audited field ZIP labels"
    )
    for name in ("work", "scratch", "approval", "field-zip", "output"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    for name in ("subset-id", "subset-complete-sha256", "field-zip-sha256"):
        prep.add_argument(f"--{name}", required=True)
    prep.add_argument("--workers", type=int, default=1)
    fit = phases.add_parser("train", help="train or resume the 30-epoch CUDA recipe")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--workers", type=int, default=6)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--results-csv", type=Path)
    fit.add_argument("--previous-best", type=Path)
    fit.add_argument("--previous-best-sha256")
    val = phases.add_parser(
        "select", help="score AI Hub validation and select field postprocessing"
    )
    val.add_argument("--dataset-root", type=Path, required=True)
    val.add_argument(
        "--field-val-basis", required=True, help="describe the actual validation cohort"
    )
    clip = phases.add_parser("video", help="infer one local video with a frozen validation policy")
    clip.add_argument("--video", type=Path, required=True)
    clip.add_argument("--video-sha256", required=True)
    clip.add_argument("--validation-report", type=Path, required=True)
    for command in (fit, val, clip):
        command.add_argument(
            "--weights", type=Path, required=True, help="trusted local Ultralytics PT"
        )
        command.add_argument("--weights-sha256", required=True)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--batch", type=int)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.phase == "prepare":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            prepare(args)
            return
        if args.batch is not None and args.batch < 1:
            raise ValueError("--batch must be positive")
        if importlib.metadata.version("ultralytics") != ULTRALYTICS:
            raise ValueError(f"Ultralytics {ULTRALYTICS} is required")
        checkpoint = verified(args.weights, args.weights_sha256)
        device = resolve_device(args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.phase == "train":
            train(args, checkpoint, device)
        else:
            detector = Detector(checkpoint, device, args.batch or 1)
            if args.phase == "select":
                select(args, detector)
            else:
                print(json.dumps(video(args, detector), ensure_ascii=False))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Field detector failed: {exc}\n")


if __name__ == "__main__":
    main()

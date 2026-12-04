"""Prepare audited YOLO input for the separate field-adaptation detector."""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import stat
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

from training.data import load_class_map
from training.e02v2_arrivals import SILOS
from training.field_detector_inference import NAMES
from training.field_detector_materialize import ImageTask, materialize
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import _read_rows

CLASS_IDS = (302, 303)
FIELD_STEM = "field_adapt_1201"
CLIPS = {5: 462, 6: 269}
HOLDOUT_DIMENSIONS = (2336, 1080)
MAX_FIELD_EXPOSURES = 4
SPLITS = ("train", "val")
IMAGE_AREA = (0.001, 0.01, 0.05, 0.25)
ASPECT = (0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 10.0)
TARGET_FRACTION = 0.18
MAX_MANIFEST = 32 * 1024**2


@dataclass
class ImageRow:
    path: Path
    key: str
    cohort: str
    split: str
    width: int
    height: int
    boxes: list
    parse_issues: list


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _name(value, folder, suffixes):
    if not isinstance(value, str):
        raise TypeError("ZIP member path must be a string")
    path = PurePosixPath(value)
    if (
        path.as_posix() != value
        or path.parent.as_posix() != folder
        or path.suffix.lower() not in suffixes
        or any(ord(char) < 32 or char == "\\" for char in path.name)
    ):
        raise ValueError(f"Unexpected ZIP member path: {value}")
    return value


def _inventory(archive):
    names = set()
    folded = set()
    for info in archive.infolist():
        name = info.filename
        path = PurePosixPath(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or "\x00" in name
            or path.as_posix() + ("/" if info.is_dir() else "") != name
            or name.casefold() in folded
            or mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)
            or info.flag_bits & 1
        ):
            raise ValueError(f"Unsafe or duplicated field ZIP member: {name}")
        folded.add(name.casefold())
        if not info.is_dir():
            names.add(name)
    return names


def _members(archive, prefix, manifest_name):
    names = _inventory(archive)
    if f"{prefix}/{manifest_name}" not in names:
        raise ValueError(f"Expected the top-level folder {prefix}/")
    if any(not name.startswith(prefix + "/") for name in names):
        raise ValueError("Unexpected files outside the archive's top-level folder")
    return {name.removeprefix(prefix + "/"): name for name in names}


def _read_manifest(archive, members, name):
    if name not in members or archive.getinfo(members[name]).file_size > MAX_MANIFEST:
        raise ValueError(f"Missing or oversized {name}")
    return json.loads(archive.read(members[name]))


def _clip_rows(videos):
    if not isinstance(videos, list) or len(videos) != len(CLIPS):
        raise ValueError("Holdout index must describe two video files")
    clips = {}
    by_name = {f"fieldv{ident}": ident for ident in CLIPS}
    for video in videos:
        name, original = video.get("name"), video.get("original")
        if not isinstance(name, str) or name not in by_name or by_name[name] in clips:
            raise PermissionError("Holdout video IDs must be 5 and 6 once each")
        ident = by_name[name]
        if (
            not isinstance(original, str)
            or PurePosixPath(original).name != original
            or "\\" in original
            or not original.lower().endswith(".mp4")
            or not valid_sha(video.get("sha256"))
            or (video.get("W"), video.get("H")) != HOLDOUT_DIMENSIONS
            or video.get("frames") != CLIPS[ident]
            or video.get("fps") != 30
        ):
            raise PermissionError("Holdout source metadata differs from the published videos")
        clips[ident] = {
            "video_id": ident,
            "original": original,
            "path": f"{name}_{original}",
            "sha256": video["sha256"],
        }
    if len({v["sha256"] for v in clips.values()}) != len(CLIPS):
        raise PermissionError("Holdout videos must have different hashes")
    return [clips[ident] for ident in CLIPS]


def field_manifest(archive, class_ids):
    members = _members(archive, FIELD_STEM, "manifest.json")
    manifest = _read_manifest(archive, members, "manifest.json")
    classes = {"0": "scratch (AI Hub 302 긁힘)", "1": "flaking (AI Hub 303 도막떨어짐)"}
    if class_ids != CLASS_IDS or manifest.get("classes") != classes:
        raise PermissionError("Field class order must agree with AI Hub det_index 0=302, 1=303")
    images = manifest.get("items")
    if not isinstance(images, list):
        raise TypeError("Field manifest needs labeled item rows")
    holdout = _clip_rows(manifest.get("holdout"))
    originals = {clip["original"].casefold() for clip in holdout}
    declared = {"manifest.json"}
    normalized = []
    sources, images_sha, split_counts = set(), set(), Counter()
    timeline = defaultdict(lambda: defaultdict(list))
    for row in images:
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError("Field image split must be train or val")
        image = _name(row.get("file"), f"images/{split}", {".jpg"})
        label = _name(row.get("label"), f"labels/{split}", {".txt"})
        digest, counts = row.get("sha256"), row.get("n_boxes")
        source, labeler = row.get("source"), row.get("labeler")
        width, height = row.get("W"), row.get("H")
        if (
            not isinstance(source, str)
            or not source.strip()
            or not isinstance(labeler, str)
            or not labeler.strip()
            or not valid_sha(digest)
            or digest in images_sha
            or not isinstance(counts, dict)
            or counts.keys() != {"scratch", "flaking"}
            or any(type(n) is not int or n < 0 for n in counts.values())
            or any(type(n) is not int or n < 1 for n in (width, height))
            or image in declared
            or label in declared
            or PurePosixPath(image).stem != PurePosixPath(label).stem
        ):
            raise ValueError("Invalid, duplicated or overlapping field image metadata")
        ident = None
        if source == "photo":
            photo = row.get("photo")
            if not isinstance(photo, str) or not photo.strip() or "t_sec" in row:
                raise ValueError("Field photo provenance is incomplete")
            provenance = ("photo", photo.casefold())
        else:
            match = re.fullmatch(r"fieldv([1-9][0-9]*) \(([^()/\\]+)\)", source)
            if match is None:
                raise ValueError("Field video provenance is incomplete")
            ident, original = int(match[1]), match[2]
            if ident in CLIPS or original.casefold() in originals:
                raise PermissionError("Holdout source appears in field train/val metadata")
            stamp = row.get("t_sec")
            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
                raise ValueError("Field video frame time is invalid")
            provenance = (original.casefold(), stamp)
            timeline[original.casefold()][split].append(stamp)
        if provenance in sources:
            raise ValueError("Duplicated provenance in field train/val")
        if image not in members or label not in members:
            raise ValueError(f"Missing field image or label: {image}")
        declared.update((image, label))
        sources.add(provenance)
        images_sha.add(digest)
        split_counts[split] += 1
        normalized.append(
            row
            | {
                "image": image,
                "video_id": ident,
                "image_member": members[image],
                "label_member": members[label],
            }
        )
    if declared != members.keys() or set(split_counts) != set(SPLITS):
        raise ValueError("Field ZIP inventory differs from the manifest or a split is empty")
    for parts in timeline.values():
        if all(parts.get(split) for split in SPLITS) and max(parts["train"]) >= min(parts["val"]):
            raise PermissionError("Field val must use the later part of any shared video")
    return normalized, holdout


def _parse_label(payload, count):
    lines = [line for line in payload.decode("utf-8").splitlines() if line.strip()]
    issues, boxes = [], []
    if len(lines) != sum(count.values()):
        issues.append((None, "manifest_box_count_differs"))
    for line_no, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {"0", "1"}:
            issues.append((line_no, "invalid_yolo_row_or_class"))
            continue
        try:
            boxes.append((int(fields[0]), *map(float, fields[1:])))
        except ValueError:
            issues.append((line_no, "invalid_coordinate"))
    actual = Counter(box[0] for box in boxes)
    if [actual[0], actual[1]] != [count["scratch"], count["flaking"]]:
        issues.append((None, "manifest_class_counts_differ"))
    return boxes, issues


def field_rows(archive, manifest_rows, directory):
    rows = []
    for row in manifest_rows:
        key = row["image"]
        image, label = archive.read(row["image_member"]), archive.read(row["label_member"])
        if sha256_bytes(image) != row["sha256"]:
            raise PermissionError(f"Field image SHA-256 differs: {key}")
        path = directory / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(image)
        with Image.open(io.BytesIO(image)) as src:
            if src.format != "JPEG":
                raise ValueError(f"Field .jpg payload is not JPEG: {key}")
            width, height = src.size
            if src.getexif().get(274, 1) in {5, 6, 7, 8}:
                width, height = height, width
        if (width, height) != (row["W"], row["H"]):
            raise PermissionError(f"Field image dimensions differ from manifest: {key}")
        # TXT members are already covered by the pinned archive SHA.
        boxes, issues = _parse_label(label, row["n_boxes"])
        rows.append(ImageRow(path, key, "field", row["split"], width, height, boxes, issues))
    return rows


def aihub_rows(root):
    mapping = load_class_map(root / "classes.yaml")
    if mapping.det_aihub_ids != CLASS_IDS:
        raise PermissionError("AI Hub class order must be det_index 0=302, 1=303")
    annotations = defaultdict(list)
    with (root / "annotations.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                annotation = json.loads(line)
                annotations[annotation["image_key"]].append(annotation)
    rows = []
    for row in _read_rows(root / "subset_images.csv"):
        if row["split"] not in SPLITS or row["bucket"] not in SILOS:
            raise PermissionError("The staged AI Hub source exceeded approved train/val")
        if row["scheme"] != "noniid" or row.get("quarantine") or row["task_det"] != "1":
            continue
        key = row["image_key"]
        path = (root / row["tar_member"]).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != row["image_sha256"]:
            raise PermissionError(f"AI Hub image differs from staged metadata: {key}")
        width, height = int(row["width"]), int(row["height"])
        issues, boxes = [], []
        if width <= 0 or height <= 0:
            issues.append((None, "invalid_image_dimensions"))
        else:
            for index, annotation in enumerate(annotations[key], 1):
                idx = annotation["det_index"]
                if (
                    type(idx) is not int
                    or idx not in NAMES
                    or CLASS_IDS[idx] != annotation["aihub_id"]
                ):
                    issues.append((index, "invalid_aihub_class"))
                    continue
                try:
                    x, y, w, h = map(float, annotation["bbox_xywh"])
                except (ValueError, TypeError):
                    issues.append((index, "invalid_coordinate"))
                    continue
                boxes.append(
                    (idx, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
                )
        if (row["category_ids"] == "101") == bool(boxes):
            issues.append((None, "normal_label_mismatch"))
        rows.append(ImageRow(path, key, "aihub", row["split"], width, height, boxes, issues))
    return rows


def _histogram(values, limits):
    edges = (0, *limits, float("inf"))
    counts = [0] * (len(edges) - 1)
    for value in values:
        index = sum(value >= edge for edge in limits)
        counts[index] += 1
    return {f"[{lo:g},{hi:g})": n for lo, hi, n in zip(edges[:-1], edges[1:], counts, strict=True)}


def label_audit(rows):
    audit = {"panels": {}, "issues": []}
    for cohort in ("aihub", "field"):
        for split in SPLITS:
            panel = [r for r in rows if (r.cohort, r.split) == (cohort, split)]
            areas, ratios, categories = [], [], Counter()

            def issue(row, index, kind):
                audit["issues"].append(
                    {
                        "cohort": row.cohort,
                        "split": row.split,
                        "image": row.key,
                        "box": index,
                        "issue": kind,
                    }
                )

            for row in panel:
                for index, kind in row.parse_issues:
                    issue(row, index, kind)
                seen = defaultdict(set)
                for index, (cls, x, y, w, h) in enumerate(row.boxes, 1):
                    if not all(map(math.isfinite, (x, y, w, h))):
                        issue(row, index, "nonfinite")
                        continue
                    if w <= 0 or h <= 0:
                        issue(row, index, "zero_or_negative_size")
                        continue
                    # The source rounds field centers and sizes to six decimals.
                    tolerance = 7.6e-7 if row.cohort == "field" else 1e-7
                    if (
                        min(x - w / 2, y - h / 2) < -tolerance
                        or max(x + w / 2, y + h / 2) > 1 + tolerance
                    ):
                        issue(row, index, "outside_image")
                        continue
                    position = tuple(round(v, 7) for v in (x, y, w, h))
                    if cls in seen[position]:
                        issue(row, index, "duplicate_box")
                    if seen[position] - {cls}:
                        issue(row, index, "coincident_different_class")
                    seen[position].add(cls)
                    area, ratio = w * h, (w * row.width) / (h * row.height)
                    areas.append(area)
                    ratios.append(ratio)
                    categories[cls] += 1
            audit["panels"][f"{cohort}_{split}"] = {
                "images": len(panel),
                "background": sum(not r.boxes for r in panel),
                "valid_boxes": len(areas),
                "boxes_by_class": dict(categories),
                "area_fraction_histogram": _histogram(areas, IMAGE_AREA),
                "area_at_least_quarter": sum(a >= 0.25 for a in areas),
                "area_at_least_quarter_rate": sum(a >= 0.25 for a in areas) / len(areas)
                if areas
                else None,
                "width_over_height_histogram": _histogram(ratios, ASPECT),
            }
    audit["issue_counts"] = dict(Counter(x["issue"] for x in audit["issues"]))
    return audit


def field_counts(base, field):
    if min(base, field) <= 0:
        raise ValueError("AI Hub and field training data must both be present")
    requested = max(field, round(base * TARGET_FRACTION / (1 - TARGET_FRACTION)))
    effective = min(requested, field * MAX_FIELD_EXPOSURES)
    return {
        "aihub_train": base,
        "field_original": field,
        "field_effective": effective,
        "field_fraction": effective / (base + effective),
        "uncapped_target_fraction": TARGET_FRACTION,
        "uncapped_field_effective": requested,
        "max_exposures_per_field_frame": MAX_FIELD_EXPOSURES,
        "cap_applied": effective < requested,
        "reason": "같은 영상의 유사 프레임 암기 위험을 줄이도록 원본 포함 프레임당 최대 4회.",
    }


def write_yolo(rows, root, *, workers=1, progress=None):
    counts = field_counts(
        sum(r.cohort == "aihub" and r.split == "train" for r in rows),
        sum(r.cohort == "field" and r.split == "train" for r in rows),
    )
    for folder in ("train", "val_aihub", "val_field"):
        for kind in ("images", "labels"):
            (root / kind / folder).mkdir(parents=True)
    tasks = []
    for index, row in enumerate(rows):
        folder = "train" if row.split == "train" else f"val_{row.cohort}"
        stem = f"{row.cohort}_{index:06d}"
        tasks.append(
            ImageTask(
                row.path,
                row.key,
                row.width,
                row.height,
                root / "images" / folder / stem,
                root / "labels" / folder / f"{stem}.txt",
                row.boxes,
            )
        )
    total = len(rows)
    paths = [None] * total
    png = {"non_jpeg": 0, "exif_rotation": 0}
    if progress is not None:
        progress("write_yolo", 0, total, png_writes=dict(png))
    with closing(materialize(tasks, workers)) as outputs:
        for processed, (index, (path, reason)) in enumerate(outputs, 1):
            paths[index] = path
            if reason is not None:
                png[reason] += 1
            if progress is not None and (processed % 500 == 0 or processed == total):
                progress("write_yolo", processed, total, png_writes=dict(png))

    # Lists and seeded repeats must use input order, regardless of worker completion order.
    field, validation = [], {}
    for row, task, path in zip(rows, tasks, paths, strict=True):
        if row.split == "train" and row.cohort == "field":
            field.append((path, task.label))
        if row.split == "val":
            validation.setdefault(row.cohort, []).append(
                {
                    "rel": path.relative_to(root).as_posix(),
                    "width": row.width,
                    "height": row.height,
                    "boxes": row.boxes,
                    "key": task.label.stem,
                }
            )
    random.Random(0).shuffle(field)
    for index in range(counts["field_effective"] - len(field)):
        image, label = field[index % len(field)]
        os.link(image, image.with_name(f"repeat_{index:06d}{image.suffix}"))
        os.link(label, label.with_name(f"repeat_{index:06d}.txt"))
    (root / "validation.json").write_bytes(pretty_json_bytes(validation))
    return counts | {"png_writes": png}


def write_dataset(root, *, final_root=None):
    document = {
        "path": str(final_root or root),
        "train": "images/train",
        "val": ["images/val_aihub", "images/val_field"],
        "names": NAMES,
    }
    path = root / "dataset.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path

"""Assemble E02 v2 and R0 independently from the pinned review tables and source ZIPs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import re
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image, ImageOps

from training.data import load_class_map
from training.hashing import canonical_json, pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import _read_rows, subset_manifest
from training.paths import SYNTHETIC_MARKER, check_data_source

BASE_REFS = "base_shards.json"
SCHEMA = "nova508.e02.subset/v1"
CLASSES = {302: 0, 303: 1}
ALLOWED_CELLS = {
    "train": {"s1", "s2", "s3"},
    "val": {"s1", "s2", "s3"},
    "r0": {"s1", "s2", "s3", "holdout"},
}
DIGEST = re.compile(r"[0-9a-f]{64}")
V2_SHARD = "e02_add"
R0_SHARD = "e02_r0"
IMAGES_PER_SHARD = 128


def _name(name):
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[^/\\\x00\r\n]+", name)
        or name in (".", "..")
    ):
        raise ValueError("Expected a bare file or subset name")
    return name


def _read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _exclusive(path, data):
    with path.open("xb") as file:
        file.write(data)


def _jsonl_bytes(rows):
    return "".join(canonical_json(row) + "\n" for row in rows).encode()


def _check_entries(root, entries):
    for name, digest in entries.items():
        if not (root / name).is_file() or sha256_file(root / name) != digest:
            raise ValueError(f"Missing or changed metadata: {name}")


def _inputs(directory, pin):
    sums = (directory / "SHA256SUMS").read_bytes()
    if sha256_bytes(sums) != pin:
        raise ValueError("E02 assignment SHA256SUMS differs from the pinned hash")
    entries = {}
    for line in sums.decode().splitlines():
        digest, sep, name = line.partition("  ")
        if not sep or not DIGEST.fullmatch(digest) or _name(name) in entries:
            raise ValueError("Invalid E02 assignment SHA256SUMS")
        entries[name] = digest
    required = {"assignments.jsonl", "boxes.jsonl", "train_exclude.local.yaml", "summary.json"}
    if not required <= entries.keys():
        raise ValueError("Missing required E02 table")
    _check_entries(directory, entries)
    overlay = yaml.safe_load((directory / "train_exclude.local.yaml").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    return (
        _read_jsonl(directory / "assignments.jsonl"),
        _read_jsonl(directory / "boxes.jsonl"),
        overlay["data"]["train_exclude"],
        summary,
    )


def train_exclusion_sha256(keys):
    return sha256_bytes(canonical_json(sorted(keys)).encode())


def _validate(rows, annotations, e01_rows, exclusions):
    base = {r["image_key"].casefold() for r in e01_rows}
    members = {r["tar_member"] for r in e01_rows}
    images = {r["image_sha256"] for r in e01_rows}
    by_group = {r["group_id"]: (r["split"], r["bucket"]) for r in e01_rows}
    assigned = {}
    for row in rows:
        key = _name(row["image_key"])
        member = row["member"]
        if (
            key.casefold() in base
            or f"images/{key}" in members
            or row["image_sha256"] in images
            or row["bucket"] not in ALLOWED_CELLS.get(row["split"], ())
            or not DIGEST.fullmatch(row["image_sha256"])
            or not DIGEST.fullmatch(row["zip_sha256"])
            or not DIGEST.fullmatch(row["label_sha256"])
            or not isinstance(member, str)
            or member != f"raw/{_name(PurePosixPath(member).name)}"
            or PurePosixPath(member).name.casefold() != key.casefold()
            or not _name(row["zip_name"]).endswith(".zip")
            or row["width"] < 1
            or row["height"] < 1
        ):
            raise ValueError("Invalid, duplicate, or preexisting E02 image assignment")
        cell = row["split"], row["bucket"]
        if row["group_id"] in by_group:
            expected = by_group[row["group_id"]]
            mapped = ("r0", expected[1]) if expected[0] in ("test", "holdout") else expected
            if mapped != cell or row["source_split"] != expected[0]:
                raise ValueError("E02 assignment conflicts with the E01 source group")
        elif row["source_split"] != row["split"]:
            raise ValueError("New E02 group has a conflicting source split")
        by_group.setdefault(row["group_id"], cell)
        base.add(key.casefold())
        images.add(row["image_sha256"])
        assigned[key] = row

    if len(exclusions) != len(set(exclusions)) or not set(exclusions) <= {
        r["image_key"] for r in e01_rows if r["split"] == "train"
    }:
        raise ValueError("E02 exclusion overlay contains duplicate or non-train keys")

    boxes = defaultdict(list)
    for box in annotations:
        row = assigned.get(box["image_key"])
        cat = box["aihub_id"]
        coords = box["bbox_xywh"]
        if row is None or cat not in CLASSES or box["det_index"] != CLASSES[cat]:
            raise ValueError("E02 annotation has an unknown key or class")
        x, y, w, h = coords
        if (
            not all(math.isfinite(n) for n in coords)
            or min(x, y) < 0
            or min(w, h) <= 0
            or x + w > row["width"] + 1e-6
            or y + h > row["height"] + 1e-6
        ):
            raise ValueError("E02 box lies outside its label frame")
        boxes[row["image_key"]].append(box)
    if any(
        sorted({b["aihub_id"] for b in boxes[key]}) != row["categories"] or not boxes[key]
        for key, row in assigned.items()
    ):
        raise ValueError("E02 annotations and image classes differ")
    return boxes


class _TarWriter:
    def __init__(self, root, prefix):
        self.root, self.prefix = root, prefix
        self.count, self.archive = 0, None
        self.stack = ExitStack()

    def __enter__(self):
        self.stack.__enter__()
        return self

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)

    def write(self, member, data):
        name = f"{self.prefix}_{self.count // IMAGES_PER_SHARD:04d}.tar"
        if self.count % IMAGES_PER_SHARD == 0:
            self.stack.close()
            file = self.stack.enter_context((self.root / name).open("xb"))
            self.archive = self.stack.enter_context(
                tarfile.open(fileobj=file, mode="w|")  # noqa: SIM115 - closed by ExitStack
            )
        info = tarfile.TarInfo(member)
        info.size = len(data)
        self.archive.addfile(info, io.BytesIO(data))
        self.count += 1
        return name


def _extract(archive, row):
    try:
        data = archive.read(row["member"])
    except KeyError:
        return None, "missing_zip_member", None
    except zipfile.BadZipFile:
        return None, "invalid_zip_member", None
    if sha256_bytes(data) != row["image_sha256"]:
        return None, "image_sha256_mismatch", None
    try:
        with Image.open(io.BytesIO(data)) as img:
            orientation = img.getexif().get(0x0112)
            decoded = ImageOps.exif_transpose(img)
            if decoded.size != (row["width"], row["height"]):
                return None, "exif_label_dimensions_mismatch", None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None, "image_decode_failed", None
    return data, None, orientation


def _write_added(raw_dir, assigned, boxes, v2, r0):
    by_part = defaultdict(list)
    for row in assigned:
        by_part[(row["zip_name"], row["zip_sha256"])].append(row)
    if len({name for name, _ in by_part}) != len(by_part):
        raise ValueError("One source ZIP has multiple expected hashes")
    v2_rows, r0_rows, reasons, by_cell = [], [], Counter(), Counter()
    with _TarWriter(v2, V2_SHARD) as train_tar, _TarWriter(r0, R0_SHARD) as eval_tar:
        for (name, digest), rows in sorted(by_part.items()):
            path = raw_dir / name
            if sha256_file(path) != digest:
                raise ValueError(f"Source ZIP checksum differs: {name}")
            with zipfile.ZipFile(path) as archive:
                for row in rows:
                    data, reason, orientation = _extract(archive, row)
                    if reason:
                        reasons[reason] += 1
                        by_cell[f"{reason}/{row['split']}/{row['bucket']}"] += 1
                        continue
                    key = row["image_key"]
                    writing_r0 = row["split"] == "r0"
                    tar = eval_tar if writing_r0 else train_tar
                    member = f"images/{key}"
                    shard = tar.write(member, data)
                    added = {
                        "image_key": key,
                        "image_sha256": row["image_sha256"],
                        "official_split": row["official_split"],
                        "image_archive": name,
                        "image_member": row["member"],
                        "label_archive": name,
                        "label_member": f"labels/{PurePosixPath(row['member']).stem}.json",
                        "label_member_sha256": row["label_sha256"],
                        "width": row["width"],
                        "height": row["height"],
                        "width_actual": row["width"],
                        "height_actual": row["height"],
                        "exif_orientation": orientation,
                        "date_captured": row["date_captured"],
                        "part": row["part"],
                        "category_ids": "+".join(map(str, row["categories"])),
                        "n_annotations": len(boxes[key]),
                        "group_id": row["group_id"],
                        "task_det": 1,
                        "task_cls": 0,
                        "scheme": "noniid",
                        "group_rule_version": "g1:R2(30m)+R4",
                        "split": row["split"],
                        "bucket": row["bucket"],
                        "tar_shard": shard,
                        "tar_member": member,
                    }
                    (r0_rows if writing_r0 else v2_rows).append(added)
    return v2_rows, r0_rows, reasons, by_cell


def _seal(root, rows, columns, annotations, meta, synthetic, references=None):
    with (root / "subset_images.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    _exclusive(root / "annotations.jsonl", annotations)
    _exclusive(
        root / "classes.yaml",
        yaml.safe_dump(
            {
                "class_map_version": "e02-scratch-flaking-v1",
                "classes": [
                    {"aihub_id": 302, "det_index": 0, "name_en": "scratch", "name_ko": "스크래치"},
                    {
                        "aihub_id": 303,
                        "det_index": 1,
                        "name_en": "flaking",
                        "name_ko": "도막떨어짐",
                    },
                ],
            },
            allow_unicode=True,
            sort_keys=False,
        ).encode(),
    )
    _exclusive(root / "meta.json", pretty_json_bytes({"schema": SCHEMA, **meta}))
    if synthetic:
        _exclusive(root / SYNTHETIC_MARKER, pretty_json_bytes({"synthetic": True}))
    hashes = {path.name: sha256_file(path) for path in root.iterdir()}
    if references:
        if hashes.keys() & references.keys():
            raise ValueError("New shard names overlap base shards")
        hashes.update(references)
    sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())).encode()
    _exclusive(root / "SHA256SUMS", sums)
    return sha256_bytes(sums)


def assemble(
    *,
    e01: Path,
    v2: Path,
    r0: Path,
    raw_dir: Path,
    inputs: Path,
    inputs_sha256: str,
    e01_approval: Path | None = None,
):
    for path in (e01, v2, r0, raw_dir, inputs):
        if any(
            p in path.resolve().as_posix() for p in ("Library/CloudStorage", "/Volumes/GoogleDrive")
        ):
            raise ValueError("Use the Colab Drive mount for image ZIP access")
    kind = check_data_source(e01, e01_approval)
    synthetic = kind == "synthetic"
    if not synthetic and (
        platform.system() != "Linux" or not e01.resolve().is_relative_to("/content")
    ):
        raise ValueError("Real E02 assembly requires the Colab VM")
    if e01.parent != v2.parent or e01.parent != r0.parent or v2 == r0:
        raise ValueError("E01 and the two new E02 folders must share a subsets parent")
    if v2.exists() or r0.exists():
        raise FileExistsError("E02 output subset folders must both be new")

    listed = subset_manifest(e01)
    _check_entries(
        e01,
        {
            key: listed[key]
            for key in ("subset_images.csv", "annotations.jsonl", "classes.yaml", "meta.json")
        },
    )
    if load_class_map(e01 / "classes.yaml").det_aihub_ids != (302,):
        raise ValueError("Expected the E01 scratch-only task class map")
    e01_rows = _read_rows(e01 / "subset_images.csv")
    if not e01_rows:
        raise ValueError("E01 metadata table is empty")
    assigned, annotations, exclusions, summary = _inputs(inputs, inputs_sha256)
    if summary["source_e01_table_sha256"] != listed["subset_images.csv"]:
        raise ValueError("E02 assignments are for a different E01 table")
    boxes = _validate(assigned, annotations, e01_rows, exclusions)
    base_refs = {_name(row["tar_shard"]): listed[_name(row["tar_shard"])] for row in e01_rows}
    if any(not n.endswith(".tar") for n in base_refs):
        raise ValueError("An E01 shard is not a tar file")
    v2.mkdir()
    r0.mkdir()
    new_v2, new_r0, reasons, by_cell = _write_added(raw_dir, assigned, boxes, v2, r0)
    if not new_v2 or not new_r0:
        raise ValueError("No validated images for v2 additions or R0")
    base_complete = (e01 / "COMPLETE").read_text().strip()
    _exclusive(
        v2 / BASE_REFS,
        pretty_json_bytes(
            {
                "subset_id": e01.name,
                "complete_sha256": base_complete,
                "shards": sorted(base_refs),
            }
        ),
    )
    common = {
        "assignment_sums_sha256": inputs_sha256,
        "base_complete_sha256": base_complete,
        "image_rejections": dict(reasons),
        "image_rejections_by_cell": dict(by_cell),
    }
    base_anns = (e01 / "annotations.jsonl").read_bytes()
    if base_anns and not base_anns.endswith(b"\n"):
        base_anns += b"\n"
    counts = {
        "train_added": sum(row["split"] == "train" for row in new_v2),
        "val_added": sum(row["split"] == "val" for row in new_v2),
        "r0": len(new_r0),
    }

    train_digest = _seal(
        v2,
        [*e01_rows, *new_v2],
        list(e01_rows[0]),
        base_anns + _jsonl_bytes(b for row in new_v2 for b in boxes[row["image_key"]]),
        {
            **common,
            "purpose": "training",
            "counts": counts,
            "train_exclusion_sha256": train_exclusion_sha256(exclusions),
        },
        synthetic,
        base_refs,
    )
    r0_digest = _seal(
        r0,
        new_r0,
        list(dict.fromkeys([*e01_rows[0], *new_r0[0]])),
        _jsonl_bytes(b for row in new_r0 for b in boxes[row["image_key"]]),
        {**common, "purpose": "r0", "counts": {"r0": len(new_r0)}},
        synthetic,
    )
    for directory, digest in ((v2, train_digest), (r0, r0_digest)):
        _exclusive(directory / "COMPLETE", (digest + "\n").encode())
    return {
        "v2": {"name": v2.name, "complete": train_digest, "rows": len(e01_rows) + len(new_v2)},
        "r0": {"name": r0.name, "complete": r0_digest, "rows": len(new_r0)},
        "counts": counts,
        "image_rejections": dict(reasons),
    }


def copy_with_base_shards(src: Path, dst: Path, approval: Path | None):
    """Copy an approved v2 export and resolve only its pinned E01 shards."""
    check_data_source(src, approval)
    files = subset_manifest(src)
    if BASE_REFS not in files:
        raise ValueError("Base shard references are not sealed by the subset manifest")
    _check_entries(src, {BASE_REFS: files[BASE_REFS]})
    refs = json.loads((src / BASE_REFS).read_bytes())
    base = src.parent / _name(refs["subset_id"])
    if base == src or (base / "COMPLETE").read_text().strip() != refs["complete_sha256"]:
        raise ValueError("Referenced base subset does not match its COMPLETE")
    base_files = subset_manifest(base)
    shards = set(refs["shards"])
    if (
        not shards
        or len(shards) != len(refs["shards"])
        or any(
            not _name(shard).endswith(".tar")
            or files.get(shard) != base_files.get(shard)
            or shard not in files
            or (src / shard).exists()
            for shard in shards
        )
    ):
        raise ValueError("Base shard references differ from their pinned hashes")
    dst.mkdir(parents=True)
    for name in sorted(files.keys() | {"COMPLETE", "SHA256SUMS"}):
        source = base if name in shards else src
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)


def require_training_subset(root, cfg, kind):
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_bytes()) if meta_path.is_file() else {}
    if meta.get("schema") == SCHEMA:
        if meta["purpose"] != "training" or cfg.experiment != "E02":
            raise ValueError("E02 training requires the v2 training subset")
        if meta["train_exclusion_sha256"] != train_exclusion_sha256(cfg.data.train_exclude):
            raise ValueError("E02 train_exclude differs from the approved subset")
    elif cfg.experiment == "E02" and kind != "synthetic":
        raise ValueError("E02 training requires the v2 training subset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("subsets", "raw-dir", "inputs", "e01-approval"):
        parser.add_argument(f"--{key}", type=Path, required=key != "e01-approval")
    for key in ("e01", "v2", "r0", "inputs-sha256"):
        parser.add_argument(f"--{key}", required=True)
    args = parser.parse_args()
    try:
        result = assemble(
            e01=args.subsets / _name(args.e01),
            v2=args.subsets / _name(args.v2),
            r0=args.subsets / _name(args.r0),
            raw_dir=args.raw_dir,
            inputs=args.inputs,
            inputs_sha256=args.inputs_sha256,
            e01_approval=args.e01_approval,
        )
    except OSError as exc:
        name = Path(exc.filename).name if exc.filename else type(exc).__name__
        parser.exit(1, f"E02 assembly failed: {name}\n")
    except ValueError as exc:
        parser.exit(1, f"E02 assembly failed: {exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

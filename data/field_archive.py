"""Extract local field frames and pack selections recorded in a review manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

PREFIX = "field_adapt_1201"
CLASSES = {"0": "scratch (AI Hub 302 긁힘)", "1": "flaking (AI Hub 303 도막떨어짐)"}
SPLITS = {"train", "val"}
HOLDOUT_FRAMES = {"fieldv5": 462, "fieldv6": 269}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _basename(value, suffixes) -> str:
    if (not isinstance(value, str) or Path(value).name != value or "\\" in value
            or not value or any(ord(char) < 32 for char in value)
            or Path(value).suffix.lower() not in suffixes):
        raise ValueError("Expected a local basename with the documented extension")
    return value


def _source(root: Path, name: str) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root):
        raise ValueError("Media is outside the configured source directory")
    return path


def _index(path: Path) -> dict:
    records, names = {}, set()
    for row in _read(path):
        name = _basename(row["file"], {".jpg"})
        width, height = row["W"], row["H"]
        if name.casefold() in names or any(type(n) is not int or n < 1 for n in (width, height)):
            raise ValueError("Duplicated frame name or invalid dimensions in index")
        names.add(name.casefold())
        if "photo" in row and "video" not in row and "t_sec" not in row:
            original = _basename(row["source"], {".jpg", ".jpeg", ".png"})
            if original != row["photo"]:
                raise ValueError("Photo identity and source differ")
            key = "photo", original, None
        elif "video" in row and "photo" not in row:
            original = _basename(row["source"], {".mp4"})
            video, stamp = row["video"], row["t_sec"]
            if (not isinstance(video, str) or not re.fullmatch(r"v[1-9][0-9]*", video)
                    or type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp < 0):
                raise ValueError("Video identifier or frame time is invalid")
            key = "field" + video, original, stamp
        else:
            raise ValueError("Index item needs either photo or video provenance")
        if key in records:
            raise ValueError("Duplicated capture provenance in source index")
        records[key] = row
    return records


def _holdout(path: Path, root: Path) -> list:
    pins = _read(path)["videos"]
    if len(pins) != len(HOLDOUT_FRAMES) or {p["name"] for p in pins} != HOLDOUT_FRAMES.keys():
        raise ValueError("Expected both reserved holdout video identities")
    digests = set()
    for pin in pins:
        original = _basename(pin["original"], {".mp4"})
        digest = _sha(_source(root, original))
        if (digest != pin["sha256"] or digest in digests
                or (pin["W"], pin["H"], pin["fps"]) != (2336, 1080, 30)
                or pin["frames"] != HOLDOUT_FRAMES[pin["name"]]):
            raise ValueError("Holdout media differs from its pin or is duplicated")
        digests.add(digest)
    return pins


def _media(records, root: Path, holdout) -> dict:
    prohibited_names = {x["original"].casefold() for x in holdout}
    prohibited_hashes = {x["sha256"] for x in holdout}
    paths = {}
    for kind, original, _ in records:
        if kind in HOLDOUT_FRAMES or original.casefold() in prohibited_names:
            raise ValueError("A reserved holdout source appears in the frame index")
        if original not in paths:
            path = _source(root, original)
            if _sha(path) in prohibited_hashes:
                raise ValueError("A reserved holdout file was renamed in the frame index")
            paths[original] = path
    return paths


def _jpeg(source: Path, stamp, size) -> bytes:
    if stamp is None:
        raw_image = Image.open(source)
    else:
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
             "-ss", str(stamp), "-i", str(source),
             "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            check=True, capture_output=True,
        )
        raw_image = Image.open(io.BytesIO(decoded.stdout))
    with raw_image:
        frame = ImageOps.exif_transpose(raw_image).convert("RGB")
        if frame.size != size:
            raise ValueError("Decoded image dimensions differ from the index")
        result = io.BytesIO()
        frame.save(result, format="JPEG", quality=95)
        return result.getvalue()


def extract(args) -> dict:
    records = _index(args.index)
    root = args.media_root.resolve(strict=True)
    media = _media(records, root, _holdout(args.holdout_index, root))
    args.out.mkdir(parents=True)
    for (_, original, stamp), row in records.items():
        (args.out / row["file"]).write_bytes(_jpeg(media[original], stamp, (row["W"], row["H"])))
    return {"extracted": len(records)}


def _stage_key(row):
    if row["source"] == "photo" and "t_sec" not in row:
        return "photo", row["photo"], None
    match = re.fullmatch(r"(fieldv[1-9][0-9]*) \(([^()/\\]+)\)", row["source"])
    if match is None or "t_sec" not in row:
        raise ValueError("Stage manifest has an unrecognized provenance format")
    return match[1], match[2], row["t_sec"]


def _yolo(boxes, width: int, height: int) -> tuple[bytes, dict]:
    if not isinstance(boxes, list):
        raise TypeError("Missing box list")
    lines, count = [], Counter()
    for box in boxes:
        if not isinstance(box, list) or len(box) != 5:
            raise ValueError("Expected class and four corner coordinates")
        cls, x1, y1, x2, y2 = box
        if (type(cls) is not int or cls not in (0, 1)
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in box[1:])
                or not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100)
                or (x2 - x1) * width < 300 or (y2 - y1) * height < 300):
            raise ValueError("Invalid box or box smaller than three pixels")
        lines.append(f"{cls} {(x1+x2)/200:.6f} {(y1+y2)/200:.6f} "
                     f"{(x2-x1)/100:.6f} {(y2-y1)/100:.6f}\n")
        count[cls] += 1
    return "".join(lines).encode(), {"scratch": count[0], "flaking": count[1]}


def _selected(records, manifest, labels, frames: Path):
    rejected, accepted = [], []
    timeline = defaultdict(lambda: defaultdict(list))
    seen, digests, output_names = set(), set(), set()
    for row in manifest["items"]:
        try:
            key = _stage_key(row)
        except (TypeError, ValueError, KeyError):
            rejected.append({"file": row.get("file"), "reason": "unknown_stage_provenance"})
            continue
        indexed = records.get(key)
        if indexed is None or row.get("split") not in SPLITS or not row.get("labeler"):
            rejected.append({"file": row.get("file"), "reason": "unconfirmed_stage_selection"})
            continue
        if key in seen:
            raise ValueError("Stage selection cannot be uniquely joined to the source index")
        seen.add(key)
        name = indexed["file"]
        lab = labels.get(name)
        if not lab or lab.get("drop") or lab.get("decision") in {"hold", "exclude", "ambiguous"}:
            rejected.append({"file": name, "reason": "no_confirmed_label"})
            continue
        try:
            text, counts = _yolo(lab.get("boxes"), indexed["W"], indexed["H"])
        except (TypeError, ValueError):
            rejected.append({"file": name, "reason": "box_geometry_needs_review"})
            continue
        if counts != row["n_boxes"]:
            rejected.append({"file": name, "reason": "box_counts_differ_from_stage"})
            continue
        try:
            frame = _source(frames, name)
            digest = _sha(frame)
            with Image.open(frame) as image:
                if (image.format != "JPEG" or image.size != (indexed["W"], indexed["H"])
                        or image.getexif().get(274, 1) != 1):
                    rejected.append({"file": name, "reason": "frame_geometry_differs"})
                    continue
        except OSError:
            rejected.append({"file": name, "reason": "missing_or_unreadable_frame"})
            continue
        if digest != row["sha256"] or (row["W"], row["H"]) != (indexed["W"], indexed["H"]):
            rejected.append({"file": name, "reason": "frame_differs_from_stage"})
            continue
        if digest in digests:
            raise ValueError("Exact duplicate images in stage selection")
        digests.add(digest)
        split = row["split"]
        stem = Path(_basename(Path(row["file"]).name, {".jpg"})).stem
        if stem.casefold() in output_names:
            raise ValueError("Duplicate image basename in stage selection")
        output_names.add(stem.casefold())
        item = {k: row[k] for k in ("split", "W", "H", "labeler", "sha256", "source")}
        item.update(file=f"images/{split}/{stem}.jpg", label=f"labels/{split}/{stem}.txt",
                    n_boxes=counts)
        if key[2] is None:
            item["photo"] = key[1]
        else:
            item["t_sec"] = key[2]
            timeline[key[1].casefold()][split].append(key[2])
        accepted.append((item, frame, text))
    for slices in timeline.values():
        if SPLITS <= slices.keys() and max(slices["train"]) >= min(slices["val"]):
            raise ValueError("Validation must use later frames of each shared video")
    return accepted, rejected, len(records) - len(seen)


def _write_member(archive, name: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(f"{PREFIX}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_STORED
    archive.writestr(info, payload)


def pack(args) -> dict:
    if args.out.resolve() == args.report.resolve() or args.out.exists() or args.report.exists():
        raise FileExistsError("Choose new ZIP and report paths")
    records = _index(args.index)
    manifest, labels, ambiguous = (_read(p) for p in (args.stage_manifest, args.labels, args.ambiguous))
    root, frames = (p.resolve(strict=True) for p in (args.media_root, args.frames_root))
    holdout = _holdout(args.holdout_index, root)
    _media(records, root, holdout)
    if (manifest["classes"] != CLASSES or manifest["holdout"] != holdout
            or manifest.get("ambiguous") != ambiguous):
        raise ValueError("Stage classes, holdout pins or ambiguity ledger do not match")
    accepted, rejected, not_selected = _selected(records, manifest, labels, frames)
    counts = Counter(item["split"] for item, _, _ in accepted)
    report = {
        "included": dict(counts), "rejected": rejected,
        "not_selected": not_selected,
        "ambiguity_notes": len(ambiguous), "stage_sha256": _sha(args.stage_manifest),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    if counts.keys() != SPLITS:
        raise ValueError("No usable train or validation images remain; see the report")
    accepted.sort(key=lambda pair: pair[0]["file"])
    output = {
        "schema": "shield.field-yolo-archive/v1", "classes": CLASSES, "holdout": holdout,
        "items": [item for item, _, _ in accepted],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        tmp = Path(stage) / "archive.zip"
        with zipfile.ZipFile(tmp, "w") as archive:
            manifest_bytes = json.dumps(
                output, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode()
            _write_member(archive, "manifest.json", manifest_bytes)
            for item, frame, text in accepted:
                payload = frame.read_bytes()
                if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                    raise ValueError("A selected JPEG changed during packing")
                _write_member(archive, item["file"], payload)
                _write_member(archive, item["label"], text)
        os.link(tmp, args.out)
    return {**report, "zip_sha256": _sha(args.out)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser("extract")
    packaging = commands.add_parser("pack")
    for command in (extraction, packaging):
        for flag in ("index", "media-root", "holdout-index", "out"):
            command.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("frames-root", "labels", "ambiguous", "stage-manifest", "report"):
        packaging.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = (extract if args.command == "extract" else pack)(args)
    except subprocess.CalledProcessError:
        parser.exit(2, "data.field_archive: unable to decode the requested video frame\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"data.field_archive: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

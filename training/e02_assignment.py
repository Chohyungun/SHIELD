"""Assign reviewed E02 labels to dataset splits using metadata only.

The E01 selection, group table and label audit define the existing splits.
The review records and raw ZIP inventory supply labels and source references
for new candidates. The tool writes assignment and box tables without
extracting image members.
"""

from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path, PurePosixPath

from training.hashing import canonical_json, pretty_json_bytes, sha256_bytes, sha256_file

SPLITS = ("train", "val", "r0")
CLASS_IDS = (302, 303)
GAP = timedelta(minutes=30)


@dataclass(frozen=True)
class Cell:
    split: str
    bucket: str
    group_id: str


@dataclass(frozen=True)
class Capture:
    image_key: str
    part: str
    captured: datetime
    polygon: str = ""

    @property
    def series(self):
        return self.image_key.split("_")[1], self.part


@dataclass(frozen=True)
class Source:
    zip_name: str
    member: str
    zip_sha256: str
    label_sha256: str
    official_split: str
    image_sha256: str = ""


@dataclass(frozen=True)
class Candidate:
    capture: Capture
    review_id: str
    image_sha256: str
    width: int
    height: int
    classes: tuple[int, ...]
    boxes: tuple
    source: Source | None


class Baseline:
    def __init__(self, rows):
        series, polygons = defaultdict(list), defaultdict(set)
        for capture, cell in rows:
            series[capture.series].append((capture.captured, cell))
            if capture.polygon:
                polygons[capture.polygon].add(cell)
        self.series = {
            key: tuple(zip(*sorted(vals, key=lambda item: item[0]), strict=True))
            for key, vals in series.items()
        }
        self.polygons = polygons

    def matches(self, capture):
        times, cells = self.series.get(capture.series, ((), ()))
        lo = bisect_left(times, capture.captured - GAP)
        hi = bisect_right(times, capture.captured + GAP)
        return set(cells[lo:hi]) | self.polygons.get(capture.polygon, set())


def groups(candidates):
    """Group candidates by capture sequence or an identical polygon signature.

The E01 capture rule links consecutive photos up to 30 minutes apart when
they share the second filename field and the annotated part. The polygon
rule links matching nonempty signatures, even across capture sequences.
"""
    by_key = {c.capture.image_key: c for c in candidates}
    parent = {key: key for key in by_key}
    series, polygons = defaultdict(list), defaultdict(list)

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def link(a, b):
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    for c in by_key.values():
        x = c.capture
        series[x.series].append((x.captured, x.image_key))
        if x.polygon:
            polygons[x.polygon].append(x.image_key)
    for snapshots in series.values():
        for (ta, a), (tb, b) in pairwise(sorted(snapshots)):
            if tb - ta <= GAP:
                link(a, b)
    for keys in polygons.values():
        for a, b in pairwise(sorted(keys)):
            link(a, b)
    result = defaultdict(list)
    for key, c in sorted(by_key.items()):
        result[root(key)].append(c)
    return sorted(
        [
            (
                min(c.capture.captured for c in members),
                "g_"
                + sha256_bytes("".join(f"{c.capture.image_key}\n" for c in members).encode())[:12],
                members,
            )
            for members in result.values()
        ],
        key=lambda g: (g[0], g[1]),
    )


def assign(candidates, baseline, silo_counts):
    assigned, excluded, new = {}, {}, []
    for c in candidates:
        matches = baseline.matches(c.capture)
        if len(matches) > 1:
            excluded[c.review_id] = "multiple_e01_groups"
        elif matches:
            cell = next(iter(matches))
            assigned[c.review_id] = cell
            if cell.bucket in ("s1", "s2"):
                silo_counts[cell.bucket].update(c.classes)
        else:
            new.append(c)
    by_silo = defaultdict(list)
    for _, group_id, members in groups(new):
        counts = Counter(cat for c in members for cat in c.classes)
        parts = {c.capture.part for c in members}
        silo = "s3"
        if parts == {"선실"}:
            # The filename class indicates the source class of mixed-label photos.
            primary = Counter(int(c.capture.image_key.split("_")[0]) for c in members)
            cat = min(primary, key=lambda k: (-primary[k], k))
            silo = min(("s1", "s2"), key=lambda s: (silo_counts[s][cat], s))
            silo_counts[silo].update(counts)
        by_silo[silo].append((group_id, members))

    for silo, grouped in by_silo.items():
        total = sum(len(members) for _, members in grouped)
        count = Counter()
        for group_id, members in grouped:
            # Integer hundredths keep equal deficits tied exactly.
            split = max(SPLITS, key=lambda s: (70 if s == "train" else 15) * total - 100 * count[s])
            count[split] += len(members)
            for c in members:
                assigned[c.review_id] = Cell(split, silo, group_id)
    return assigned, excluded


def _rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _json(path):
    return json.loads(path.read_bytes())


def _jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _label_map(directory):
    labels = {}
    for path in sorted(directory.glob("accepted-export-*-complete.json")):
        for row in _json(path).get("private_metadata_rows", ()):
            identity = "review-" + row["image_sha256"][:24]
            payload = {
                key: row[key] for key in ("image_sha256", "source_label_sha256", "source_label")
            }
            if labels.setdefault(identity, payload) != payload:
                raise ValueError("accepted label metadata conflicts for one review identity")
    return labels


def _base(rows, group_map, audit_path):
    needed = {(r["image_key"].casefold(), r["label_member_sha256"]) for r in rows}
    polygons = {}
    with audit_path.open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            key = r["image_key"].casefold(), r["label_member_sha256"]
            if key in needed and polygons.setdefault(key, r["poly_sig"]) != r["poly_sig"]:
                raise ValueError("conflicting E01 polygon signatures")
    if needed - polygons.keys():
        raise ValueError(f"missing E01 audit signatures: {len(needed - polygons.keys())}")
    cells, counts = [], defaultdict(Counter)
    for row in rows:
        cell = Cell(row["split"], row["bucket"], row["group_id"])
        if group_map[cell.group_id] != {"split": cell.split, "bucket": cell.bucket}:
            raise ValueError("E01 subset assignment differs from selection group table")
        key = (row["image_key"].casefold(), row["label_member_sha256"])
        cells.append(
            (
                Capture(
                    row["image_key"],
                    row["part"],
                    datetime.fromisoformat(row["date_captured"]),
                    polygons[key],
                ),
                cell,
            )
        )
        for cat in CLASS_IDS:
            if str(cat) in row["category_ids"].split("+"):
                counts[cell.bucket][cat] += 1
    return Baseline(cells), counts


def _raw_sources(directory):
    raw = {}
    scratch = _json(next(iter(sorted(directory.glob("a-collect-v1-plan-*.json")))))
    ident = scratch["plan_sha256"]
    ckpt = _json(max(directory.glob(f"a-collect-v1-ckpt-{ident[:16]}-*.json")))
    if ckpt["plan_sha256"] != ident or ckpt["next_index"] != len(scratch["items"]):
        raise ValueError("scratch plan and final checkpoint differ")
    skipped = {r["index"] for r in ckpt["excluded"]}
    for part in ckpt["parts"]:
        if not (directory / part["name"]).is_file():
            continue
        for index in range(part["first_index"], part["end_index"]):
            if index in skipped:
                continue
            row = scratch["items"][index]
            member = PurePosixPath(row["member"]).name
            raw[member.casefold()] = Source(
                part["name"],
                f"raw/{member}",
                part["sha256"],
                row["label_member_sha256"],
                row["official_split"],
                row["image_sha256"],
            )
    flaking = _json(next(iter(sorted(directory.glob("flaking-collect-v1-plan-*.json")))))
    ident = flaking["plan_sha256"]
    cursor, last_digest = 0, None
    for seq, path in enumerate(
        sorted(directory.glob(f"flaking-collect-v1-checkpoint-{ident[:16]}-*.json")), 1
    ):
        blob = path.read_bytes()
        ckpt = json.loads(blob)
        end = ckpt["cursor"]
        if (ckpt["sequence"], ckpt["plan_sha256"], ckpt["previous_checkpoint_sha256"]) != (
            seq,
            ident,
            last_digest,
        ) or not cursor < end <= len(flaking["members"]):
            raise ValueError("flaking plan and checkpoint chain differ")
        part = ckpt["part"]
        if (directory / part["name"]).is_file():
            for row in flaking["members"][cursor:end]:
                member = PurePosixPath(row["member"]).name
                key = member.casefold()
                source = Source(
                    part["name"],
                    f"raw/{member}",
                    part["sha256"],
                    row["label_member_sha256"],
                    "Training",
                )
                if raw.setdefault(key, source) != source:
                    raise ValueError("two raw sources have the same image name")
        cursor, last_digest = end, sha256_bytes(blob)
    return raw


def _candidate(review_id, label, raw, audit_config):
    # Parse the boxes and polygons with the same rules as the dataset's label audit.
    from data.audit import check_polygon_annotation, polygon_signature
    from data.schema import parse_label_doc

    payload, image_sha = label["source_label"], label["image_sha256"]
    doc = parse_label_doc(
        canonical_json(payload).encode(), archive="review", member="label.json", official_split=""
    )
    if len(doc.images) != 1 or doc.orphan_annotations:
        raise ValueError("review source must have one image and only linked annotations")
    image = doc.images[0]
    if not image.captured_at or not image.fname.ok or not image.width or not image.height:
        raise ValueError("review source missing capture metadata")
    parts = {a.part for a in doc.annotations if a.part}
    part = next(iter(parts)) if len(parts) == 1 else "MIXED" if parts else ""
    boxes, polygons = [], []
    classes = {a.category_id for a in doc.annotations}
    if None in classes or not classes:
        raise ValueError("missing source category")
    for ann in doc.annotations:
        if ann.category_id not in CLASS_IDS:
            continue
        _, box, polys = check_polygon_annotation(ann, image.width, image.height, audit_config)
        polygons.extend(polys)
        if box is not None:
            boxes.append((ann.category_id, *(round(n, 4) for n in box)))
    signed = polygon_signature(polygons, image.width, image.height) if polygons else ""
    source = raw.get(image.image_key.casefold())
    if source is not None and (
        source.label_sha256 != label["source_label_sha256"]
        or (source.image_sha256 and source.image_sha256 != image_sha)
    ):
        raise ValueError("review and raw source hashes differ")
    return Candidate(
        Capture(image.image_key, part, image.captured_at, signed),
        review_id,
        image_sha,
        image.width,
        image.height,
        tuple(sorted(classes)),
        tuple(sorted(boxes)),
        source,
    )


def _reference_diffs(candidates, baseline, reference, decisions):
    got = {
        c.review_id: (
            c.capture.image_key,
            sorted(baseline.matches(c.capture), key=lambda r: r.group_id),
        )
        for c in candidates
    }
    want = {r["review_id"]: r for r in reference}
    differences = []
    for key in sorted(want.keys() | got.keys()):
        row = want.get(key)
        found = got.get(key)
        expected = Cell(row["split"], row["bucket"], row["group_id"]) if row else None
        if (
            not row
            or not found
            or found != (row["image_key"], [expected])
            or (row["decision"] != decisions.get(key, ""))
        ):
            differences.append(
                {
                    "review_id": key,
                    "expected": asdict(expected) if expected else None,
                    "actual": [asdict(cell) for cell in found[1]] if found else None,
                }
            )
    return differences


def _write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(canonical_json(row) + "\n")


def _finish(output, names):
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(output / name)}  {name}\n" for name in sorted(names)),
        encoding="utf-8",
    )


def build(args):
    from data.audit import load_audit_config

    rows = _rows(args.e01)
    exclusions = _json(args.train_exclude)["image_keys"]
    if len(exclusions) != len(set(exclusions)) or not set(exclusions) <= {
        r["image_key"] for r in rows if r["split"] == "train"
    }:
        raise ValueError("train exclusion list is not a unique subset of E01 train")
    baseline, counts = _base(rows, _json(args.groups), args.audit)
    already = {r["image_sha256"] for r in rows}
    already_review_ids = {"review-" + digest[:24] for digest in already}
    already_keys = {r["image_key"].casefold() for r in rows}
    labels = _label_map(args.labels)
    raw = _raw_sources(args.raw_dir)
    review = _jsonl(args.review)
    decisions = {row["sample_id"]: row["decision"] for row in review}
    machine = _json(args.machine)["reviews"]
    if len(decisions) != len(review) or not set(decisions) <= set(machine):
        raise ValueError("review has duplicate or unknown sample identities")
    reviewed_x = defaultdict(list)
    for row in rows:
        if decisions.get("review-" + row["image_sha256"][:24]) == "X":
            reviewed_x[row["split"]].append(row["image_key"])
    if set(exclusions) != set(reviewed_x["train"]):
        raise ValueError("train exclusion list and E01 review X rows differ")
    audit = load_audit_config(args.audit_config)
    # First reproduce every outside scratch row, including unreviewed and excluded rows.
    scratch, missing = {}, Counter()
    for key, record in sorted(machine.items()):
        if record["defect_class"] != "scratch" or key not in labels:
            continue
        label = labels[key]
        if label["image_sha256"] not in already:
            scratch[key] = _candidate(key, label, raw, audit)
    pool = {r["image_key"]: r for r in _jsonl(args.scratch_pool)}
    for c in scratch.values():
        p = pool.get(c.capture.image_key)
        if not p or (p["part"], p["date_captured"], p["width"], p["height"]) != (
            c.capture.part,
            str(c.capture.captured),
            c.width,
            c.height,
        ):
            missing["scratch_pool_metadata_difference"] += 1

    diffs = _reference_diffs(scratch.values(), baseline, _jsonl(args.reference), decisions)
    args.out.mkdir(parents=True, exist_ok=False)
    if diffs or missing:
        _write_jsonl(args.out / "scratch_reference_diffs.jsonl", diffs)
        (args.out / "summary.json").write_bytes(
            pretty_json_bytes({"scratch_reference_differences": len(diffs), **missing})
        )
        _finish(args.out, ("scratch_reference_diffs.jsonl", "summary.json"))
        raise ValueError("scratch reference differs; flaking assignment was not attempted")

    candidates, reasons = [], Counter()
    for key, record in sorted(machine.items()):
        vote = decisions.get(key)
        label = labels.get(key)
        if key in already_review_ids:
            reasons["in_e01"] += 1
        elif vote != "O":
            reasons["review_X" if vote == "X" else "unreviewed"] += 1
        elif not label:
            reasons["missing_label"] += 1
        else:
            c = scratch.get(key) or _candidate(key, label, raw, audit)
            if c.capture.image_key.casefold() in already_keys:
                reasons["in_e01"] += 1
            elif not set(c.classes) <= set(CLASS_IDS):
                reasons["other_class"] += 1
            elif not c.source:
                reasons["missing_raw_source"] += 1
            elif not c.capture.part:
                reasons["invalid_part"] += 1
            elif set(c.classes) != {box[0] for box in c.boxes}:
                reasons["missing_valid_box"] += 1
            else:
                if record["defect_class"] == "flaking" and 303 not in c.classes:
                    raise ValueError("flaking review and label category differ")
                candidates.append(c)
    cells, rejected = assign(candidates, baseline, counts)
    reasons.update(rejected.values())
    assigned_rows, box_rows = [], []
    by_cell, by_class, r0_groups = Counter(), Counter(), Counter()
    for c in candidates:
        if c.review_id not in cells:
            continue
        cell = cells[c.review_id]
        split = "r0" if cell.split in ("test", "holdout") else cell.split
        row = {
            **asdict(c.source),
            "image_key": c.capture.image_key,
            "image_sha256": c.image_sha256,
            "width": c.width,
            "height": c.height,
            "review_id": c.review_id,
            "part": c.capture.part,
            "date_captured": str(c.capture.captured),
            "categories": list(c.classes),
            "split": split,
            "source_split": cell.split,
            "bucket": cell.bucket,
            "group_id": cell.group_id,
        }
        assigned_rows.append(row)
        for cat, *xywh in c.boxes:
            box_rows.append(
                {
                    "image_key": c.capture.image_key,
                    "aihub_id": cat,
                    "bbox_xywh": xywh,
                    "det_index": CLASS_IDS.index(cat),
                }
            )
        by_cell[f"{split}/{cell.bucket}"] += 1
        for cat in c.classes:
            by_class[f"{cat}/{split}/{cell.bucket}"] += 1
        if split == "r0":
            r0_groups[cell.group_id] += 1

    _write_jsonl(
        args.out / "assignments.jsonl", sorted(assigned_rows, key=lambda r: r["image_key"])
    )
    _write_jsonl(
        args.out / "boxes.jsonl",
        sorted(box_rows, key=lambda r: (r["image_key"], r["det_index"], r["bbox_xywh"])),
    )
    (args.out / "train_exclude.local.yaml").write_bytes(
        pretty_json_bytes({"data": {"train_exclude": sorted(exclusions)}})
    )
    (args.out / "test_reviewed_x.json").write_bytes(
        pretty_json_bytes({"image_keys": sorted(reviewed_x["test"])})
    )
    summary = {
        "scratch_reference_rows": len(scratch),
        "scratch_reference_differences": 0,
        "assigned": len(assigned_rows),
        "train_excluded": len(exclusions),
        "test_reviewed_x": len(reviewed_x["test"]),
        "flaking_images": sum(303 in r["categories"] for r in assigned_rows),
        "mixed_class_images": sum(len(r["categories"]) == 2 for r in assigned_rows),
        "boxes": len(box_rows),
        "by_cell": dict(by_cell),
        "by_class_and_cell": dict(by_class),
        "excluded_by_reason": dict(reasons),
        "r0_by_group": dict(r0_groups),
        "n_multiple_e01_groups": reasons["multiple_e01_groups"],
        "source_e01_table_sha256": sha256_file(args.e01),
    }
    (args.out / "summary.json").write_bytes(pretty_json_bytes(summary))
    _finish(
        args.out,
        (
            "assignments.jsonl",
            "boxes.jsonl",
            "train_exclude.local.yaml",
            "test_reviewed_x.json",
            "summary.json",
        ),
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "scratch_reference_rows",
                    "scratch_reference_differences",
                    "assigned",
                    "flaking_images",
                    "mixed_class_images",
                    "n_multiple_e01_groups",
                )
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "e01",
        "groups",
        "audit",
        "audit-config",
        "labels",
        "review",
        "machine",
        "raw-dir",
        "scratch-pool",
        "reference",
        "train-exclude",
        "out",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    try:
        build(parser.parse_args())
    except OSError as error:
        parser.exit(
            1,
            f"Cannot access E02 metadata: {Path(error.filename).name if error.filename else type(error).__name__}\n",
        )
    except ValueError as error:
        parser.exit(1, f"E02 metadata: {error}\n")


if __name__ == "__main__":
    main()

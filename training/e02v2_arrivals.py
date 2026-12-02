"""Freeze two-stage assignments from AI Hub metadata and reviewed field annotations.

Every field row uses the JSON boolean `verified_negative` to confirm whether
its box list is empty. `own_capture_1129` marks November 29 field photos,
which are accepted only as verified training negatives. Their `reviewed_by` must match
`NOVA508_FIELD_REVIEWER`, which defaults to `검수 담당자`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from training.data import Item
from training.hashing import canonical_json, pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import _read_rows, subset_manifest

KST = ZoneInfo("Asia/Seoul")
FIELD_CUTOFF = datetime(2026, 12, 1, 21, tzinfo=KST)
SILOS = ("s1", "s2", "s3")
SECOND_STAGE = 21
SCHEMA = "nova508.e02v2.arrivals/v2"


def _time(value):
    dt = datetime.fromisoformat(value)
    return dt.replace(tzinfo=KST) if dt.tzinfo is None else dt.astimezone(KST)


def _eligible(row):
    return (
        row["split"] == "train"
        and row["scheme"] == "noniid"
        and row["task_det"] == "1"
        and not row.get("quarantine")
        and set(row["category_ids"].split("+")) <= {"101", "302", "303"}
    )


def aihub_arrivals(rows, train_exclude=()):
    by_group = defaultdict(list)
    excluded = set(train_exclude)
    eligible = [r for r in rows if _eligible(r)]
    keys = {r["image_key"] for r in eligible}
    if len(keys) != len(eligible):
        raise ValueError("Duplicate eligible AI Hub training key")
    if len(excluded) != len(train_exclude) or not excluded <= keys:
        raise ValueError("The reviewed exclusion list must name unique eligible training keys")
    for row in eligible:
        if row["image_key"] in excluded:
            continue
        silo, group = row["bucket"], row["group_id"]
        if silo not in SILOS or not group:
            raise ValueError("AI Hub train row lacks silo/group identity")
        by_group[group].append(row)

    by_silo = defaultdict(list)
    for group, members in by_group.items():
        buckets = {r["bucket"] for r in members}
        if len(buckets) != 1:
            raise ValueError("AI Hub group spans multiple silos")
        by_silo[buckets.pop()].append(
            (min(_time(r["date_captured"]) for r in members), group, members)
        )
    if set(by_silo) != set(SILOS):
        raise ValueError("AI Hub training must include three eligible silos")

    out = []
    for silo in SILOS:
        groups = by_silo[silo]
        target = 65 * sum(len(rows) for _, _, rows in groups)
        count = 0
        for _, group, members in sorted(groups, key=lambda g: (g[0], g[1])):
            release = 1 if 100 * count < target else SECOND_STAGE
            count += len(members)
            for row in members:
                out.append(
                    {
                        "image_key": row["image_key"],
                        "bucket": silo,
                        "group_id": group,
                        "release_round": release,
                        "source": "aihub",
                        "is_normal": row["category_ids"] == "101",
                    }
                )
    return out


def _group(row):
    kind = row["kind"]
    if kind == "ship" and row["target"]:
        return kind, row["target"], _time(row["captured_at"]).date().isoformat()
    if kind == "classroom" and row["session"]:
        return kind, row["session"]
    raise ValueError("Field capture lacks ship/date or classroom session")


def _field_image(row, bucket, group):
    rel = PurePosixPath(row["rel_path"])
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in row["rel_path"]:
        raise ValueError("Field image path must stay within the authorized data root")
    digest = row["image_sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Field image digest must be sha256")
    w, h = row["width"], row["height"]
    if type(w) is not int or type(h) is not int or min(w, h) < 1:
        raise ValueError("Invalid field EXIF-frame dimensions")
    boxes = []
    for aid, x, y, bw, bh in row["boxes"]:
        if (
            aid not in (302, 303)
            or not all(math.isfinite(n) for n in (x, y, bw, bh))
            or min(x, y) < 0
            or min(bw, bh) <= 0
            or x + bw > w + 1e-6
            or y + bh > h + 1e-6
        ):
            raise ValueError("Field annotation has an invalid class or box")
        boxes.append([aid - 302, x, y, bw, bh])
    verified_negative = row.get("verified_negative")
    if type(verified_negative) is not bool:
        raise ValueError("Field annotation must explicitly declare the verified_negative boolean")
    if verified_negative != (not boxes):
        raise ValueError("Empty field labels require a verified negative")
    if row.get("own_capture_1129"):
        if row["split"] != "train" or boxes:
            raise ValueError("11-29 own capture is reserved for approved training negatives")
        if row.get("reviewed_by") != os.environ.get("NOVA508_FIELD_REVIEWER", "검수 담당자"):
            raise ValueError("11-29 own capture must have reviewed_by set to 검수 담당자")
    if not isinstance(row["image_key"], str) or not row["image_key"].strip():
        raise ValueError("Field image key is required")
    return {
        "image_key": row["image_key"],
        "rel_path": rel.as_posix(),
        "image_sha256": digest,
        "width": w,
        "height": h,
        "bucket": bucket,
        "group_id": group,
        "split": row["split"],
        "kind": row["kind"],
        "target": row.get("target"),
        "is_normal": not boxes,
        "boxes": sorted(boxes),
    }


def field_assignments(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[_group(row)].append(row)

    ordered = sorted(groups, key=lambda g: (min(_time(r["captured_at"]) for r in groups[g]), g))
    counts = Counter()
    out = []
    for group in ordered:
        members = groups[group]
        splits = {r["split"] for r in members}
        if len(splits) != 1 or not splits <= {"train", "val", "test"}:
            raise ValueError("Field capture group crosses train/val/test or has an invalid split")
        if any(not r.get("reviewed_at") or _time(r["reviewed_at"]) > FIELD_CUTOFF for r in members):
            counts["unreviewed_or_late_groups"] += 1
            continue
        split = splits.pop()
        bucket = SILOS[counts["train_groups"] % len(SILOS)] if split == "train" else "field"
        counts[f"{split}_groups"] += 1
        group_id = "field-" + sha256_bytes(canonical_json(group).encode())[:16]
        out.extend(_field_image(row, bucket, group_id) for row in members)

    if not counts["train_groups"]:
        counts["withheld_val_groups"] = counts.pop("val_groups", 0)
        out = [r for r in out if r["split"] == "test"]
    known_ships = {r["target"] for r in out if r["kind"] == "ship" and r["split"] != "test"}
    for row in out:
        if row["kind"] == "ship" and row["split"] == "test":
            row["test_ship_relation"] = (
                "same_ship_different_day" if row["target"] in known_ships else "unseen_ship"
            )
    return out, dict(counts)


def build_schedule(aihub_rows, train_exclude, field_rows):
    arrivals = aihub_arrivals(aihub_rows, train_exclude)
    stage_two_buckets = {r["bucket"] for r in arrivals if r["release_round"] == SECOND_STAGE}
    warnings = [
        {"code": "no_stage_two_aihub_increment", "silo": silo}
        for silo in SILOS
        if silo not in stage_two_buckets
    ]
    field, counts = field_assignments(field_rows)
    keys = {r["image_key"] for r in aihub_rows}
    digests = {r["image_sha256"] for r in aihub_rows}
    for row in field:
        if row["image_key"] in keys or row["image_sha256"] in digests:
            raise ValueError("Duplicate field key or image content")
        keys.add(row["image_key"])
        digests.add(row["image_sha256"])
        if row["split"] == "train":
            arrivals.append(
                {
                    "image_key": row["image_key"],
                    "bucket": row["bucket"],
                    "group_id": row["group_id"],
                    "release_round": SECOND_STAGE,
                    "source": "field",
                    "is_normal": row["is_normal"],
                }
            )
    normal_counts = {}
    for round_number in (1, SECOND_STAGE):
        for silo in SILOS:
            active = [
                r for r in arrivals if r["bucket"] == silo and r["release_round"] <= round_number
            ]
            normal = sum(r["is_normal"] for r in active)
            normal_counts[f"{round_number}/{silo}"] = {
                "images": len(active),
                "normal": normal,
                "normal_fraction": normal / len(active),
            }
    return {
        "schema": SCHEMA,
        "field_cutoff": FIELD_CUTOFF.isoformat(),
        "arrivals": sorted(
            arrivals, key=lambda r: (r["release_round"], r["bucket"], r["image_key"])
        ),
        "field": sorted((r for r in field if r["split"] == "train"), key=lambda r: r["image_key"]),
        "field_group_counts": counts,
        "cumulative_train_counts": normal_counts,
        "warnings": warnings,
    }


def active_keys(schedule, silo, round_number):
    if schedule["schema"] != SCHEMA or silo not in SILOS or not 1 <= round_number <= 40:
        raise ValueError("Invalid arrival schedule, silo, or round")
    return {
        row["image_key"]
        for row in schedule["arrivals"]
        if row["bucket"] == silo and row["release_round"] <= round_number
    }


def field_train_items(schedule):
    if schedule["schema"] != SCHEMA:
        raise ValueError("Rebuild arrivals with the current field review rules")
    return [
        Item(
            r["image_key"],
            r["rel_path"],
            r["width"],
            r["height"],
            r["bucket"],
            r["split"],
            r["group_id"],
            r["is_normal"],
            tuple(map(tuple, r["boxes"])),
        )
        for r in schedule["field"]
        if r["split"] == "train"
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aihub", "exclusions", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--field", type=Path, help="Reviewed field metadata and annotation JSONL")
    a = parser.parse_args(argv)
    field_blob = a.field.read_bytes() if a.field else b""
    rows = [json.loads(line) for line in field_blob.splitlines() if line.strip()]
    exclusions_blob = a.exclusions.read_bytes()
    exclusions = json.loads(exclusions_blob)["data"]["train_exclude"]
    images = a.aihub / "subset_images.csv"
    images_sha = sha256_file(images)
    if images_sha != subset_manifest(a.aihub)[images.name]:
        raise ValueError("AI Hub image metadata differs from the sealed subset")
    result = build_schedule(_read_rows(images), exclusions, rows)
    result.update(
        aihub_complete=(a.aihub / "COMPLETE").read_text().strip(),
        aihub_rows_sha256=images_sha,
        train_exclusions_sha256=sha256_bytes(exclusions_blob),
        field_manifest_sha256=sha256_bytes(field_blob) if a.field else None,
    )
    blob = pretty_json_bytes(result)
    with a.out.open("xb") as file:
        file.write(blob)
    print(sha256_bytes(blob))


if __name__ == "__main__":
    main()

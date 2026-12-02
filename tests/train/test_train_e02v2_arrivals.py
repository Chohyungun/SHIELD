from __future__ import annotations

import csv
import json

import pytest

from training.e02v2_arrivals import (
    active_keys,
    build_schedule,
    field_assignments,
    field_train_items,
    main,
)
from training.hashing import sha256_bytes, sha256_file
from training.importer import REQUIRED


def _aihub():
    return [
        {
            "image_key": key,
            "image_sha256": sha256_bytes(key.encode()),
            "bucket": silo,
            "group_id": f"{silo}-{group}",
            "date_captured": f"2022-12-0{day} 10:00:00",
            "scheme": "noniid",
            "split": "train",
            "task_det": "1",
            "category_ids": "101",
        }
        for silo in ("s1", "s2", "s3")
        for group, day, count in (("c", 1, 2), ("b", 1, 4), ("a", 1, 2), ("d", 2, 2))
        for i in range(count)
        for key in (f"{silo}-{group}-{i}",)
    ]


def _field(key, **options):
    return {
        "image_key": key,
        "image_sha256": sha256_bytes(key.encode()),
        "captured_at": "2026-11-30T10:00:00+09:00",
        "reviewed_at": "2026-12-01T12:00:00Z",
        "kind": "ship",
        "target": key,
        "split": "train",
        "rel_path": f"images/{key}.jpg",
        "width": 48,
        "height": 32,
        "verified_negative": True,
        "boxes": [],
    } | options


def test_group_prefix_and_w1_exclusions():
    rows = _aihub()
    rows.append(rows[-1] | {"image_key": "test", "split": "test"})
    schedule = build_schedule(rows, ["s1-d-1"], [])
    assert schedule == build_schedule(list(reversed(rows)), ["s1-d-1"], [])
    assert active_keys(schedule, "s1", 1) == {
        "s1-a-0",
        "s1-a-1",
        "s1-b-0",
        "s1-b-1",
        "s1-b-2",
        "s1-b-3",
    }
    assert len(active_keys(schedule, "s2", 20)) == 8
    assert len(active_keys(schedule, "s1", 21)) == 9
    assert len(active_keys(schedule, "s2", 40)) == 10
    assert schedule["cumulative_train_counts"]["21/s1"] == {
        "images": 9,
        "normal": 9,
        "normal_fraction": 1.0,
    }


def test_reviewed_whole_groups_round_robin_and_empty_labels():
    own = _field(
        "own", captured_at="2026-11-29T10:00:00+09:00", own_capture_1129=True, reviewed_by="검수 담당자"
    )
    ship = _field("same_ship", captured_at="2026-11-30T12:00:00+09:00")
    ship2 = _field("same_ship_other_frame", target="same_ship")
    classroom = _field(
        "class",
        kind="classroom",
        session="session-1",
        captured_at="2026-11-30T13:00:00+09:00",
        verified_negative=False,
        boxes=[[303, 2, 3, 16, 20]],
    )
    later = _field("later", captured_at="2026-11-30T14:00:00+09:00")
    held = _field("held", captured_at="2026-11-30T14:00:00+09:00")
    late = _field(
        "late", target="held", captured_at=held["captured_at"], reviewed_at="2026-12-01T12:00:01Z"
    )
    same_ship_test = _field(
        "same_ship_test", target="same_ship", split="test", captured_at="2026-12-01T10:00:00+09:00"
    )
    new_ship_test = _field("new_ship_test", split="test")
    rows = [same_ship_test, ship, late, held, classroom, own, later, ship2, new_ship_test]
    assignments, counts = field_assignments(rows)
    assert counts["unreviewed_or_late_groups"] == 1
    by_key = {r["image_key"]: r for r in assignments}
    assert by_key["same_ship_test"]["test_ship_relation"] == "same_ship_different_day"
    assert by_key["new_ship_test"]["test_ship_relation"] == "unseen_ship"
    assert by_key["same_ship"]["group_id"] == by_key["same_ship_other_frame"]["group_id"]
    schedule = build_schedule(_aihub(), [], rows)
    assert schedule == build_schedule(_aihub(), [], list(reversed(rows)))
    items = {r.image_key: r for r in field_train_items(schedule)}
    assert {key: item.bucket for key, item in items.items()} == {
        "own": "s1",
        "same_ship": "s2",
        "same_ship_other_frame": "s2",
        "class": "s3",
        "later": "s1",
    }
    assert items["own"].is_normal and items["own"].boxes == ()
    assert items["class"].boxes == ((1, 2, 3, 16, 20),)
    assert "own" not in active_keys(schedule, "s1", 20)
    assert "own" in active_keys(schedule, "s1", 21)


@pytest.mark.parametrize(
    "rows, match",
    [
        ([_field("unverified", verified_negative=False)], "verified negative"),
        ([_field("own_test", own_capture_1129=True, split="test")], "training negatives"),
        ([_field("own_no_reviewer", own_capture_1129=True)], "reviewed_by set to 검수 담당자"),
        (
            [_field("own_wrong_reviewer", own_capture_1129=True, reviewed_by="실무")],
            "reviewed_by set to 검수 담당자",
        ),
        ([_field("one"), _field("two", target="one", split="test")], "crosses"),
        ([_field("one", image_sha256=sha256_bytes(b"s1-a-0"))], "Duplicate"),
        (
            [_field("box", verified_negative=False, boxes=[[302, 25, 3, 25, 20]])],
            "invalid class or box",
        ),
    ],
)
def test_reject_inconsistent_annotations(rows, match):
    with pytest.raises(ValueError, match=match):
        build_schedule(_aihub(), [], rows)


def test_defect_requires_explicit_negative_false():
    row = _field("defect", boxes=[[302, 4, 4, 10, 10]])
    del row["verified_negative"]
    with pytest.raises(ValueError, match="verified_negative boolean"):
        build_schedule(_aihub(), [], [row])
    assert (
        build_schedule(_aihub(), [], [row | {"verified_negative": False}])["field"][0]["is_normal"]
        is False
    )


def test_zero_stage_two_aihub_increment_warns_even_with_field_increment():
    rows = _aihub()
    for row in rows:
        if row["bucket"] == "s1":
            row["group_id"] = "s1-indivisible"
    result = build_schedule(rows, [], [_field("s1-field")])
    assert result["warnings"] == [{"code": "no_stage_two_aihub_increment", "silo": "s1"}]
    assert "s1-field" in active_keys(result, "s1", 21) - active_keys(result, "s1", 20)
    with pytest.raises(ValueError, match="current field review rules"):
        field_train_items(result | {"schema": "nova508.e02v2.arrivals/v1"})


def test_second_phase_without_field_train_uses_aihub_tail_only():
    rows = [
        _field("val", split="val"),
        _field("test", split="test"),
        _field("pending", reviewed_at=None),
    ]
    field, counts = field_assignments(rows)
    assert {r["image_key"] for r in field} == {"test"}
    assert counts["withheld_val_groups"] == 1
    schedule = build_schedule(_aihub(), [], rows)
    assert not schedule["field"]
    assert len(active_keys(schedule, "s3", 21)) == 10


def test_cli_uses_sealed_metadata_and_creates_schedule_once(tmp_path):
    aihub = tmp_path / "subset"
    aihub.mkdir()
    images = aihub / "subset_images.csv"
    rows = _aihub()
    with images.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sums = "".join(f"{sha256_file(images)}  {name}\n" for name in sorted(REQUIRED)).encode()
    (aihub / "SHA256SUMS").write_bytes(sums)
    (aihub / "COMPLETE").write_text(sha256_bytes(sums))
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text('{"data": {"train_exclude": []}}')
    out = tmp_path / "schedule.json"
    args = ["--aihub", str(aihub), "--exclusions", str(exclusions), "--out", str(out)]
    main(args)
    schedule = json.loads(out.read_text())
    assert schedule["aihub_rows_sha256"] == sha256_file(images)
    assert schedule["train_exclusions_sha256"] == sha256_file(exclusions)
    with pytest.raises(FileExistsError):
        main(args)
    images.write_bytes(images.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sealed subset"):
        main(args)

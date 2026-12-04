import json

import pytest

from vlm.ledger import check  # noqa: F401
from vlm.scope import evaluate_scope, ledger_dedup_summary

EXPECT = {"selection_rows": 8,
          "splits": {"scratch:train": 2, "scratch:val": 1, "scratch:test": 1, "scratch:holdout": 1,
                     "normal:train": 1, "normal:val": 0, "normal:test": 1, "normal:holdout": 1},
          "protected": 4, "protected_scratch": 2, "priority": 3}


def sel(key, role, split, group, sha="", crc=""):
    return {"image_key": key, "role": role, "split": split, "group_id": group, "image_sha256": sha,
            "image_crc32": crc, "bucket": "b1"}


def fixture():
    selection = [sel("t1.jpg", "scratch", "train", "g1", "s1"), sel("t2.jpg", "scratch", "train", "g2"),
                 sel("v1.jpg", "scratch", "val", "g3", "s3"), sel("x1.jpg", "scratch", "test", "gT", "sT", "aaaa0001"),
                 sel("h1.jpg", "scratch", "holdout", "gH", "sH"), sel("n1.jpg", "normal", "train", "g9"),
                 sel("n2.jpg", "normal", "test", "gT2"), sel("n3.jpg", "normal", "holdout", "gH")]
    holdout = {"image_keys": ["h1.jpg", "n3.jpg"], "groups": ["gH"]}
    keys = ["t1.jpg", "t2.jpg", "v1.jpg", "x1.jpg", "h1.jpg", "n1.jpg", "n2.jpg", "n3.jpg",
            "u_ok.jpg", "u_group.jpg", "u_sha.jpg", "u_crc.jpg"]
    groups = {"u_ok.jpg": "g7", "u_group.jpg": "gT", "u_sha.jpg": "g8", "u_crc.jpg": "g6"}
    population = [{"image_key": k, "group_id": groups.get(k, next((r["group_id"] for r in selection if r["image_key"] == k), "g0")),
                   "label_sha256": "L" + k} for k in keys]
    collected = [{"image_key": k, "image_sha256": s, "label_sha256": "L" + k, "source_kind": "collected",
                  "crc32": c, "defect_class": "scratch"}
                 for k, s, c in [("t1.jpg", "s1", ""), ("v1.jpg", "s3", ""), ("u_ok.jpg", "s10", ""),
                                 ("u_group.jpg", "s11", ""), ("u_sha.jpg", "sH", ""), ("u_crc.jpg", "s12", "AAAA0001"),
                                 ("x1.jpg", "sT", "")]]
    engine = [{"image_key": "t2.jpg", "image_sha256": "", "source_kind": "engine", "crc32": "bbbb0002",
               "defect_class": "scratch"}]
    return selection, holdout, population, collected, engine


def test_local_scope_reports_only_aggregate_counts(tmp_path, capsys):
    from vlm.__main__ import main

    source = tmp_path / "scope.json"
    expected = tmp_path / "counts.json"
    source.write_text(json.dumps(dict(zip(("selection", "holdout", "population", "collected", "engine"),
                                          fixture(), strict=True))))
    expected.write_text(json.dumps(EXPECT))
    main(["scope", str(source), "--expected", str(expected)])
    out = json.loads(capsys.readouterr().out)
    assert out == {"priority": 3, "secondary": 1, "api_requests": 0, "image_reads": 0,
                   "excluded": {"protected_key": 1, "protected_group": 1, "protected_sha": 1, "protected_crc": 1}}


def test_protected_key_group_sha_crc_excluded():
    priority, secondary, summary, bsha = evaluate_scope(*fixture(), expect=EXPECT)
    assert sorted(r["image_key"] for r in priority) == ["t1.jpg", "t2.jpg", "v1.jpg"]
    assert [r["image_key"] for r in secondary] == ["u_ok.jpg"]
    assert summary["excluded"] == {"protected_key": 1, "protected_group": 1, "protected_sha": 1, "protected_crc": 1}
    assert {"sT", "sH"} <= bsha
    dedup = ledger_dedup_summary(priority, secondary, {"s1"})
    assert dedup["priority"] == {"rows": 3, "sha_known": 2, "already_reserved": 1, "sha_unknown": 1}


def test_priority_overlapping_protected_group_fails():
    selection, holdout, population, collected, engine = fixture()
    for p in population:
        if p["image_key"] == "t1.jpg":
            p["group_id"] = "gT"
    selection[0]["group_id"] = "gT"
    with pytest.raises(RuntimeError, match="Priority overlaps protected"):
        evaluate_scope(selection, holdout, population, collected, engine, expect=EXPECT)


def test_split_count_drift_fails():
    selection, *rest = fixture()
    selection[1]["split"] = "val"
    with pytest.raises(RuntimeError, match="Split counts differ"):
        evaluate_scope(selection, *rest, expect=EXPECT)


def test_content_duplicate_of_protected_is_excluded_from_priority_not_relaxed():
    selection, holdout, population, collected, engine = fixture()
    # The collected train candidate t1 shares a CRC32 with protected test image x1.
    for row in collected:
        if row["image_key"] == "t1.jpg":
            row["crc32"] = "AAAA0001"
    priority, secondary, summary, _ = evaluate_scope(selection, holdout, population, collected, engine, expect=EXPECT)
    assert sorted(r["image_key"] for r in priority) == ["t2.jpg", "v1.jpg"]
    assert summary["priority_total"] == 3 and summary["priority_after_protection"] == 2
    (item,) = summary["priority_content_duplicates_excluded"]
    assert item["image_key"] == "t1.jpg" and item["reason"] == "protected_crc"
    assert [p["image_key"] for p in item["protected"]] == ["x1.jpg"] and item["protected"][0]["split"] == "test"
    assert "t1.jpg" not in {r["image_key"] for r in secondary}  # never re-enters through the secondary pool
    # protected exclusions for the secondary pool are unchanged
    assert summary["excluded"] == {"protected_key": 1, "protected_group": 1, "protected_sha": 1, "protected_crc": 1}


def test_sha_duplicate_of_protected_is_excluded():
    selection, holdout, population, collected, engine = fixture()
    for row in collected:
        if row["image_key"] == "v1.jpg":
            row["image_sha256"] = "sH"
    selection[2]["image_sha256"] = ""
    priority, _, summary, _ = evaluate_scope(selection, holdout, population, collected, engine, expect=EXPECT)
    assert "v1.jpg" not in {r["image_key"] for r in priority}
    assert summary["priority_content_duplicates_excluded"][0]["protected"][0]["image_key"] == "h1.jpg"

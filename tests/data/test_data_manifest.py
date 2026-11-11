"""manifest 쓰기 시험 — 계약 바이트 결정성(A2) · SHA256SUMS · provenance 분리 · 끝단 연결."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from data.audit import run_label_audit
from data.fixtures import FixtureSpec, make_synthetic_dataset
from data.manifest import (
    CONTRACT_FILES,
    GROUP_STATEMENT,
    IMAGE_COLUMNS,
    holdout_keys,
    read_key_list,
    verify_manifest,
    write_key_list,
    write_manifest,
)
from data.split import build_split, check_no_leakage, load_split_config

GPC = {c: 20 for c in (101, 201, 202, 203, 204, 205, 206, 207, 301, 302, 303)}


@pytest.fixture
def result(rows_factory):
    rows, _ = rows_factory(GPC)
    return build_split(rows, load_split_config())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_contract_bytes_ignore_clock_and_commit(tmp_path, result):
    write_manifest(result, tmp_path / "a", now=datetime(2026, 1, 1), code_commit="aaa")
    write_manifest(result, tmp_path / "b", now=datetime(2027, 6, 1), code_commit="bbb")
    for name in CONTRACT_FILES + ("SHA256SUMS",):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    pa = json.loads((tmp_path / "a" / "provenance.json").read_text())
    pb = json.loads((tmp_path / "b" / "provenance.json").read_text())
    assert pa["generated_at"] != pb["generated_at"] and pa["code_commit"] == "aaa"


def test_sha256sums_cover_contract_files_only(tmp_path, result):
    out = tmp_path / "m"
    write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    lines = (out / "SHA256SUMS").read_text().splitlines()
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}
    assert set(listed) == set(CONTRACT_FILES)
    for name, digest in listed.items():
        assert _sha(out / name) == digest
    prov = (out / "SHA256SUMS.provenance").read_text().split("  ")
    assert prov[0] == _sha(out / "provenance.json")
    assert verify_manifest(out) == []
    (out / "assignments.csv").write_text("tampered\n")
    assert verify_manifest(out) == ["assignments.csv"]


def test_meta_has_no_clock_and_carries_contract_ids(tmp_path, result):
    out = tmp_path / "m"
    write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["class_map_version"] == "aihub71447-cmap-v0" and len(meta["class_map_digest"]) == 64
    assert meta["groups_statement"] == GROUP_STATEMENT
    assert meta["stage"] == "provisional" and meta["split_seed"] == 20261024
    text = json.dumps(meta)
    assert "2026-01-01" not in text and "generated_at" not in text and "code_commit" not in text


def test_images_csv_columns_and_capture_source(tmp_path, result):
    out = tmp_path / "m"
    write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    with open(out / "images.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == IMAGE_COLUMNS
    assert {r["capture_source"] for r in rows} == {"aihub71447"}
    assert [r["image_key"] for r in rows] == sorted(r["image_key"] for r in rows)
    assert all(r["group_id"].startswith("g_") for r in rows)


def test_refuses_overwrite_and_non_ok(tmp_path, result):
    out = tmp_path / "m"
    write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    with pytest.raises(FileExistsError):
        write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    with pytest.raises(ValueError):
        write_manifest(replace(result, status="NEEDS_APPROVAL"), tmp_path / "n",
                       now=datetime(2026, 1, 1), code_commit="x")


def test_key_lists_roundtrip(tmp_path, result):
    out = tmp_path / "m"
    write_manifest(result, out, now=datetime(2026, 1, 1), code_commit="x")
    hk = holdout_keys(out)
    assert hk == {k for k, sch, b, _ in result.assignments if b == "holdout"}
    write_key_list(tmp_path / "exposure.csv", sorted(hk)[:5])
    assert read_key_list(tmp_path / "exposure.csv") == set(sorted(hk)[:5])


def test_end_to_end_from_fixture_zips(tmp_path):
    # 클래스당 묶음 40개(크기 2~5). 20개면 holdout 클래스 비율이 7~13 % 띠를 벗어날 수 있고, 그때는
    # holdout_ratio_drift 승인 요구가 맞는 동작이다.
    led = make_synthetic_dataset(tmp_path / "fx", FixtureSpec(n_ships=80, sessions_per_ship=10),
                                 seed=13)
    audit = run_label_audit(sorted((tmp_path / "fx" / "labels").glob("*.zip")))
    assert audit.summary["quarantine"]["total"] == 0
    res = build_split(audit.images, load_split_config(), audit_summary=audit.summary)
    assert res.status == "OK", res.codes
    assert check_no_leakage(res) == []
    session = {r["image_key"]: r["session_id"] for r in led.images}
    by_group = defaultdict(set)
    for key, gid in res.groups.items():
        by_group[gid].add(session[key])
    assert all(len(v) == 1 for v in by_group.values())  # R2 가 숨은 세션을 쪼개지 않음
    write_manifest(res, tmp_path / "m", now=datetime(2026, 1, 1), code_commit="x")
    assert verify_manifest(tmp_path / "m") == []

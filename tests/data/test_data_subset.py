"""서브셋 선정 시험 — manifest 의 필터일 뿐, E01 은 train · val 만(test · holdout 접근 0)."""

from dataclasses import replace
from datetime import datetime

import pytest

from data.fixtures import make_audit_rows
from data.manifest import read_assignments, write_manifest
from data.split import build_split, load_split_config
from data.subset import SubsetConfig, select_subset

# 정상(101)은 실데이터처럼 많게(묶음 100개) — val 정상 10장을 부위별로 채울 수 있도록.
GPC = {c: 20 for c in (201, 202, 203, 204, 205, 206, 207, 301, 302, 303)} | {101: 100}
DET = (202, 203, 204, 205, 206, 301, 302, 303)


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    rows, _ = make_audit_rows(GPC)
    res = build_split(rows, load_split_config())
    out = tmp_path_factory.mktemp("m") / "manifest"
    write_manifest(res, out, now=datetime(2026, 1, 1), code_commit="x")
    return out


def _cells(manifest_dir, scheme):
    return {r["image_key"]: (r["bucket"], r["split"]) for r in read_assignments(manifest_dir)
            if r["scheme"] == scheme}


def test_only_train_and_val_of_the_scheme(manifest):
    sel = select_subset(manifest, SubsetConfig(det_train_per_class=10))
    cells = _cells(manifest, "noniid")
    for row in sel.rows:
        assert cells[row["image_key"]] == (row["bucket"], row["split"])
        assert row["split"] in ("train", "val") and row["bucket"] != "holdout"


@pytest.mark.parametrize("splits", [("train", "test"), ("val", "holdout")])
def test_eval_splits_are_refused(manifest, splits):
    with pytest.raises(ValueError):
        select_subset(manifest, SubsetConfig(splits=splits))


def test_per_class_counts_and_shortfall(manifest):
    sel = select_subset(manifest, SubsetConfig(det_train_per_class=10))
    rep = sel.report["det"]
    for c in DET:
        assert rep["train"][str(c)]["selected"] == 10
        assert rep["val"][str(c)]["requested"] == round(10 * 0.15 / 0.70)
    big = select_subset(manifest, SubsetConfig(det_train_per_class=300))
    for c in DET:
        cell = big.report["det"]["train"][str(c)]
        assert cell["selected"] < 300 and cell["shortfall"] == 300 - cell["selected"]


def test_max_per_group(manifest):
    sel = select_subset(manifest, SubsetConfig(det_train_per_class=300, max_per_group=1))
    groups = [r["group_id"] for r in sel.rows]
    assert len(groups) == len(set(groups))


def test_normal_background_share_and_val_normals(manifest):
    sel = select_subset(manifest, SubsetConfig(det_train_per_class=10, normal_val_per_split=10))
    train = [r for r in sel.rows if r["split"] == "train"]
    det_train = sum(1 for r in train if r["category_ids"] != "101")
    normal_train = sum(1 for r in train if r["category_ids"] == "101")
    assert normal_train == round(0.10 * det_train)
    normal_val = [r for r in sel.rows if r["split"] == "val" and r["category_ids"] == "101"]
    assert len(normal_val) == 10
    assert not [r for r in sel.rows if r["category_ids"] in ("201", "207")]


def test_calib_and_exposure(manifest):
    sel = select_subset(manifest, SubsetConfig(det_train_per_class=10, calib_n=7))
    train = {r["image_key"] for r in sel.rows if r["split"] == "train"}
    val = {r["image_key"] for r in sel.rows if r["split"] == "val"}
    assert len(sel.calib) == 7 and set(sel.calib) <= train
    assert set(sel.exposure) == train | val


def test_deterministic_and_seeded(manifest):
    cfg = SubsetConfig(det_train_per_class=10)
    a, b = select_subset(manifest, cfg), select_subset(manifest, cfg)
    assert a.rows == b.rows and a.calib == b.calib
    c = select_subset(manifest, replace(cfg, seed=99))
    assert {r["image_key"] for r in c.rows} != {r["image_key"] for r in a.rows}


def test_refuses_tampered_manifest(manifest, tmp_path):
    import shutil

    copy = tmp_path / "m"
    shutil.copytree(manifest, copy)
    with open(copy / "assignments.csv", "a", encoding="utf-8") as fh:
        fh.write("x,iid,s1,train\n")
    with pytest.raises(ValueError):
        select_subset(copy, SubsetConfig())


def test_single_class_selection(manifest):
    sel = select_subset(manifest, SubsetConfig(det_classes=(302,), det_train_per_class=10,
                                               normal_train_count=7, normal_val_per_split=5))
    assert set(sel.report["det"]["train"]) == {"302"}
    cats = {r["category_ids"] for r in sel.rows}
    assert cats <= {"302", "101"}
    train = [r for r in sel.rows if r["split"] == "train"]
    assert sum(1 for r in train if r["category_ids"] == "302") == 10
    assert sum(1 for r in train if r["category_ids"] == "101") == 7
    assert sel.report["excluded_other_classes"]["train"] > 0


def test_det_classes_must_be_detection_classes(manifest):
    for bad in ((101,), (201,), (999,), ()):
        with pytest.raises(ValueError):
            select_subset(manifest, SubsetConfig(det_classes=bad))


def test_scratch_e01_config_loads():
    from pathlib import Path

    from data.subset import load_subset_config, task_classes

    path = Path(__file__).resolve().parents[2] / "configs" / "data" / "subset_scratch_e01.yaml"
    cfg = load_subset_config(path)
    assert cfg.det_classes == (302,) and cfg.splits == ("train", "val")
    assert (cfg.det_train_per_class, cfg.normal_train_count, cfg.normal_val_per_split,
            cfg.calib_n) == (400, 150, 50, 100)
    assert task_classes(cfg) == (302,)
    with pytest.raises(ValueError):
        load_subset_config(path, overrides={"foo": 1})

"""스크래치 우선 pool v1(검토 책임자 보충 1024e-1 정의) 시험 — 합성 감사 행만."""

import json
from dataclasses import replace

import pytest

from data.fixtures import make_audit_rows
from data.scratch_pool import ScratchPoolConfig, build_pools, load_pool_config, write_pools
from data.split import load_split_config

W, H = 96, 43
BIG = (6, 10.0, 10.0, 20.0, 10.0)   # 면적비 200/4128 ≈ 4.8 %
SMALL = (6, 1.0, 1.0, 2.0, 2.0)     # ≈ 0.1 %


def _rows():
    rows, sessions = make_audit_rows({302: 30, 101: 20, 303: 10}, images_per_group=3, seed=1)
    out = []
    for r in rows:
        if r.category_ids == (302,):
            r = replace(r, det_boxes=(BIG,))
        out.append(r)
    return out, sessions


def _arch(rows, part_to_archive):
    return [replace(r, archive=part_to_archive.get(r.part, r.archive)) if r.category_ids == (101,)
            else r for r in rows]


def test_config_defaults_match_cto_definition():
    cfg = load_pool_config()
    assert cfg.target_class == 302 and cfg.exclude_parts == ("파이프",)
    assert cfg.min_max_area_ratio == 0.02
    assert set(cfg.flat_parts) == {"외판", "갑판", "선수", "선미", "해치커버"}
    assert cfg.normal_archives == ("VL_양품_외판.zip", "VL_양품_갑판.zip", "VL_양품_선실.zip")


def test_scratch_filters_and_tiers():
    rows, _ = _rows()
    pipe = next(r for r in rows if r.category_ids == (302,) and r.part == "파이프")
    small = next(r for r in rows if r.category_ids == (302,) and r.part not in ("파이프",)
                 and r.image_key != pipe.image_key)
    rows = [replace(r, det_boxes=(SMALL,)) if r.image_key == small.image_key else r for r in rows]
    pools = build_pools(rows, load_pool_config(), load_split_config())
    keys = {p["image_key"] for p in pools.scratch}
    assert pipe.image_key not in keys and small.image_key not in keys
    for p in pools.scratch:
        assert p["part"] != "파이프" and p["max_area_ratio"] >= 0.02
        assert p["part_tier"] == ("flat_hull" if p["part"] in load_pool_config().flat_parts
                                  else "cabin_engine")
        assert p["n_scratch_boxes"] == len(p["scratch_boxes"]) == 1
    st = pools.summary["scratch"]
    assert st["excluded"]["part"] >= 1 and st["excluded"]["area"] == 1


def test_mixed_class_images_are_kept_with_flag():
    rows, _ = _rows()
    target = next(r for r in rows if r.category_ids == (302,) and r.part != "파이프")
    rows = [replace(r, category_ids=(302, 303), det_boxes=(BIG, (7, 1.0, 1.0, 3.0, 3.0)))
            if r.image_key == target.image_key else r for r in rows]
    pools = build_pools(rows, load_pool_config(), load_split_config())
    rec = next(p for p in pools.scratch if p["image_key"] == target.image_key)
    assert rec["other_class_ids"] == [303] and rec["n_scratch_boxes"] == 1


def test_groups_use_full_population_bridges():
    # 302 · 303 · 302 가 4분 간격 — 302 끼리는 8분이라 스크래치만으로 묶으면 갈라진다.
    rows, _ = make_audit_rows({302: 2, 303: 1}, images_per_group=1, seed=2)
    a, b = [r for r in rows if r.category_ids == (302,)]
    m = next(r for r in rows if r.category_ids == (303,))
    day, part, tok = "2000-01-05", "선실", "12"
    fix = {a.image_key: "09:00:00", m.image_key: "09:04:00", b.image_key: "09:08:00"}
    rows = [replace(r, date_captured=f"{day} {fix[r.image_key]}", part=part, fname_token2=tok,
                    det_boxes=(BIG,) if 302 in r.category_ids else r.det_boxes) for r in rows]
    pools = build_pools(rows, load_pool_config(), load_split_config())
    gid = {p["image_key"]: p["group_id"] for p in pools.scratch}
    assert gid[a.image_key] == gid[b.image_key]
    assert pools.summary["group_rule_version"] == "g1:R2(5m,day)+R4"


def test_test_candidates_are_flat_groups():
    rows, _ = _rows()
    pools = build_pools(rows, load_pool_config(), load_split_config())
    flat = {p["group_id"] for p in pools.scratch if p["part_tier"] == "flat_hull"}
    assert flat
    for p in pools.scratch:
        assert p["test_candidate"] is (p["group_id"] in flat)


def test_normal_pool_only_from_named_archives():
    rows, _ = _rows()
    rows = _arch(rows, {"외판": "VL_양품_외판.zip", "갑판": "VL_양품_갑판.zip",
                        "선실": "VL_양품_선실.zip", "선미": "VL_양품_선미.zip"})
    pools = build_pools(rows, load_pool_config(), load_split_config())
    assert pools.normal
    assert {p["label_archive"] for p in pools.normal} <= set(load_pool_config().normal_archives)
    assert {p["part_tier"] for p in pools.normal} <= {"flat_hull", "cabin_engine"}


def test_write_is_deterministic_and_refuses_overwrite(tmp_path):
    rows, _ = _rows()
    pools = build_pools(rows, load_pool_config(), load_split_config())
    write_pools(pools, tmp_path / "a")
    write_pools(build_pools(list(reversed(rows)), load_pool_config(), load_split_config()),
                tmp_path / "b")
    for name in ("scratch_pool_v1.jsonl", "normal_pool_v1.jsonl", "pool_summary.json",
                 "SHA256SUMS"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    with pytest.raises(FileExistsError):
        write_pools(pools, tmp_path / "a")
    text = (tmp_path / "a" / "pool_summary.json").read_text()
    assert not any(r.image_key in text for r in rows)
    json.loads(text)


def test_config_is_frozen_dataclass():
    cfg = load_pool_config()
    assert isinstance(cfg, ScratchPoolConfig)
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        cfg.target_class = 1  # type: ignore[misc]

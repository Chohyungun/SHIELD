"""E01 v1 · lite 선택 목록 — 합성 모집단(실데이터 0)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import pytest
from PIL import Image

from data.audit import ImageAudit
from data.e01_subset import (
    E01Config,
    check,
    check_selection_out,
    collection_targets,
    load_collected,
    normal_listing,
    plan_e01,
    table,
    write_plan,
)
from data.fixtures import SYNTHETIC_DESCRIPTION

PART_CODE = {"선실": "12", "외판": "17", "갑판": "13", "기관실": "14", "엔진커버": "19"}


def _img(key, part, when, cats, boxes=()):
    return ImageAudit(
        image_key=key, doc_ref=f"L.zip::/{key}.json", archive="L.zip", member=f"/{key}.json",
        label_member_sha256=hashlib.sha256(key.encode()).hexdigest(), official_split="Training",
        width=4000, height=3000, license=1, date_captured=when.strftime("%Y-%m-%d %H:%M:%S"),
        fname_prefix=str(cats[0]), fname_token2=PART_CODE[part], fname_uuid=key, category_ids=cats,
        n_annotations=max(1, len(boxes)), part=part, quality="양" if cats == (101,) else "불",
        task_det=1, task_cls=1, quarantine="", det_boxes=tuple(boxes), poly_sig="")


def jpeg_bytes(key: str, size: tuple[int, int], orientation: int | None = None) -> bytes:
    n = int(hashlib.sha256(key.encode()).hexdigest()[:6], 16)
    im = Image.new("RGB", size, ((n >> 16) & 255, (n >> 8) & 255, n & 255))
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    im.save(buf, "JPEG", quality=80, exif=exif.tobytes())
    return buf.getvalue()


def label_bytes(key: str) -> bytes:
    return json.dumps({"info": {"description": SYNTHETIC_DESCRIPTION}, "images": [{"file_name": key}]},
                      sort_keys=True).encode()


def population(blobs: dict | None = None, unc_index: int = 10, engine_normals: int = 0):
    """스크래치 묶음(선실 30 · 그 밖 10), 정상 묶음(외판 12 · 선실 15), 결함과 섞인 정상 묶음 2.

    blobs 를 주면 작은 실제 JPEG · 라벨 바이트를 만들어 blobs["images"] · blobs["labels"] 에 넣고, 해시 · CRC 를
    그 바이트로 맞춘다(조립 시험용). 스크래치 64×48, 정상 48×64.
    """
    images, scratch_pool, normal_pool, collected = [], [], [], []
    small = blobs is not None
    if small:
        blobs.setdefault("images", {})
        blobs.setdefault("labels", {})
    sw, sh = (64, 48) if small else (4000, 3000)
    nw, nh = (48, 64) if small else (3024, 4032)
    sbox = [1.0, 1.0, 20.0, 10.0] if small else [10.0, 10.0, 800.0, 400.0]

    def img_sha(key, size):
        if not small:
            return hashlib.sha256(b"img" + key.encode()).hexdigest()
        blobs["images"][key] = jpeg_bytes(key, size)
        return hashlib.sha256(blobs["images"][key]).hexdigest()

    def lab_sha(arc, key, default):
        if not small:
            return default
        blobs["labels"][(arc, f"/{key}.json")] = label_bytes(key)
        return hashlib.sha256(label_bytes(key)).hexdigest()
    day = datetime(2022, 1, 1, 9)
    n = 0

    def burst(part, size, cats, start):
        nonlocal n
        out = []
        for i in range(size):
            n += 1
            key = f"{cats[0]}_{PART_CODE[part]}_{n:06d}.JPG"
            out.append((key, start + timedelta(minutes=i)))
        return out

    sizes = [5, 90, 12, 40, 70, 8, 25, 61, 3, 33] * 3
    parts = ["선실"] * 30 + ["외판", "갑판", "기관실", "외판", "갑판", "외판", "기관실", "외판", "갑판", "외판"]
    sizes += [3, 30, 7, 12, 4, 9, 15, 6, 20, 11]
    for gi, (part, size) in enumerate(zip(parts, sizes, strict=True)):
        start = day + timedelta(days=gi)
        for key, when in burst(part, size, (302,), start):
            box = (6, *sbox)
            images.append(_img(key, part, when, (302,), [box]))
            row = {"image_key": key, "official_split": "Training", "label_archive": "L.zip",
                   "label_member": f"/{key}.json",
                   "label_member_sha256": lab_sha("L.zip", key,
                                                  hashlib.sha256(key.encode()).hexdigest()),
                   "width": sw, "height": sh, "part": part,
                   "part_tier": "cabin_engine" if part in ("선실", "기관실") else "flat_hull",
                   "date_captured": when.strftime("%Y-%m-%d %H:%M:%S"),
                   "scratch_boxes": [list(sbox)], "other_class_ids": [],
                   "max_area_ratio": 0.027}
            scratch_pool.append(row)
            collected.append({"image_key": key,
                              "image_sha256": img_sha(key, (sw, sh)),
                              "image_source": f"raw-candidates-a-x-{gi:05d}.zip",
                              "image_member": f"raw/{key}", "collect_source": "a-collect-v1",
                              "order": (0, len(collected))})
    # 같은 바이트(이름만 다름) 하나, 다른 결함 동반 하나, 수집 안 된 pool 하나(c156 후보)
    collected.append({**collected[1], "image_key": scratch_pool[2]["image_key"],
                      "order": (0, 10**6)})
    collected[2]["image_sha256"] = collected[1]["image_sha256"]
    collected.pop()
    scratch_pool[3]["other_class_ids"] = [303]
    uncollected = collected.pop(unc_index)
    listed = {}
    hull = [("외판", s) for s in (8, 15, 23, 31, 40, 12, 27, 19) * 3 + (5, 30, 22, 14)]
    cabin = [("선실", s) for s in (10, 22, 35, 48, 28, 17, 41, 30, 25, 33, 20) * 3]
    engine = [("엔진커버", 20)] * engine_normals
    for gi, (part, size) in enumerate(hull + cabin + engine):
        start = day + timedelta(days=100 + gi)
        for key, when in burst(part, size, (101,), start):
            images.append(_img(key, part, when, (101,)))
            normal_pool.append({"image_key": key, "official_split": "Validation",
                                "label_archive": "VL.zip", "label_member": f"/{key}.json",
                                "label_member_sha256": lab_sha("VL.zip", key, "0" * 64),
                                "width": nw, "height": nh, "part": part, "part_tier": "x",
                                "date_captured": when.strftime("%Y-%m-%d %H:%M:%S")})
            crc = f"{zlib.crc32(blobs['images'][key]):08x}" if small and img_sha(key, (nw, nh)) \
                else "00000000"
            listed[key.casefold()] = (f"VS_양품_{part}.zip", f"/{key}", crc)
    # 결함과 같은 묶음의 정상: 스크래치 묶음 0(선실) 직후 같은 부위 · 같은 날
    first = scratch_pool[0]
    t0 = datetime.strptime(first["date_captured"], "%Y-%m-%d %H:%M:%S") + timedelta(minutes=10)
    for key, when in burst("선실", 4, (101,), t0):
        images.append(_img(key, "선실", when, (101,)))
        normal_pool.append({"image_key": key, "official_split": "Validation", "part": "선실",
                            "label_archive": "VL.zip", "label_member": f"/{key}.json",
                            "label_member_sha256": lab_sha("VL.zip", key, "0" * 64),
                            "width": nw, "height": nh,
                            "part_tier": "x", "date_captured": when.strftime("%Y-%m-%d %H:%M:%S")})
        crc = f"{zlib.crc32(blobs['images'][key]):08x}" if small and img_sha(key, (nw, nh)) \
            else "00000000"
        listed[key.casefold()] = ("VS_양품_선실.zip", f"/{key}", crc)
    return images, scratch_pool, normal_pool, collected, listed, uncollected


@pytest.fixture(scope="module")
def plan():
    images, sp, npool, col, listed, unc = population()
    return plan_e01(images, sp, npool, col, listed), unc


def test_v1_cells_filled_and_no_leakage(plan):
    p, _ = plan
    v1 = p.variants["e01_v1"]
    assert check(v1, holdout=True) == []
    assert p.report["excluded"]["scratch_same_bytes"] == 1
    assert p.report["excluded"]["scratch_other_class"] == 1
    assert p.report["excluded"]["normal_defect_group"] == 4
    assert all(r["group_rank"] < 60 for r in v1 if r["role"] == "scratch")
    assert p.report["holdout_groups"] == 4  # 선실 30 → 3, 그 밖 10 → 1
    normals = Counter(r["split"] for r in v1 if r["role"] == "normal")
    assert normals == {"train": 600, "val": 150, "test": 150, "holdout": 150}


def test_silos_follow_part_and_time(plan):
    p, _ = plan
    v1 = [r for r in p.variants["e01_v1"] if r["role"] == "scratch" and r["bucket"] != "holdout"]
    assert {r["part"] for r in v1 if r["bucket"] == "s3"} <= {"외판", "갑판", "기관실"}
    assert {r["part"] for r in v1 if r["bucket"] in ("s1", "s2")} == {"선실"}
    last_s1 = max(r["date_captured"] for r in v1 if r["bucket"] == "s1")
    first_s2 = min(r["date_captured"] for r in v1 if r["bucket"] == "s2")
    assert last_s1 < first_s2


def test_normal_hull_share_per_cell(plan):
    p, _ = plan
    t = table(p.variants["e01_v1"])
    for cell, roles in t.items():
        n = roles["normal"]["images"]
        assert roles["normal"]["by_part"].get("외판", 0) >= round(0.2 * n), cell
    s3_train = t["s3/train"]["normal"]["by_part"]
    assert s3_train.get("외판", 0) >= s3_train.get("선실", 0)  # s3 스크래치는 선실 밖 → 외판 위주


def test_lite_nested_in_v1_without_holdout_groups(plan):
    p, _ = plan
    v1, lite = p.variants["e01_v1"], p.variants["e01_lite"]
    assert check(lite, holdout=False) == []
    v1_cell = {r["image_key"]: (r["bucket"], r["split"]) for r in v1}
    assert all(v1_cell[r["image_key"]] == (r["bucket"], r["split"]) for r in lite)
    hold_groups = {r["group_id"] for r in v1 if r["bucket"] == "holdout"}
    assert not hold_groups & {r["group_id"] for r in lite}
    assert all(r["group_rank"] < 30 for r in lite if r["role"] == "scratch")
    per_group = Counter(r["group_id"] for r in lite if r["role"] == "scratch")
    assert max(per_group.values()) == 30
    assert Counter(r["split"] for r in lite if r["role"] == "normal") == {
        "train": 300, "val": 75, "test": 75}


def test_deterministic_and_seed_sensitive():
    images, sp, npool, col, listed, _ = population()
    a = plan_e01(images, sp, npool, col, listed)
    b = plan_e01(images, sp, npool, list(reversed(col)), listed)
    assert a.variants == b.variants
    c = plan_e01(images, sp, npool, col, listed, E01Config(seed=1))
    assert c.variants["e01_v1"] != a.variants["e01_v1"]


def test_c156_candidates_carry_group_cell(plan):
    p, unc = plan
    row = next(r for r in p.c156 if r["image_key"] == unc["image_key"])
    assert row["collect_source"] == "resolve_in_colab"
    assert (row["bucket"], row["split"]) == tuple(p.groups[row["group_id"]].values())


def test_write_plan_files_and_b_metadata(plan, tmp_path):
    p, _ = plan
    summary = write_plan(p, tmp_path / "out", {"x": "y"})
    assert summary["e01_v1"]["checks"] == [] and summary["e01_lite"]["checks"] == []
    d = tmp_path / "out" / "e01_v1"
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == digest
    rows = [json.loads(x) for x in (d / "annotations.jsonl").read_text().splitlines()]
    assert {(r["det_index"], r["aihub_id"]) for r in rows} == {(0, 302)}
    normals = {r["image_key"] for r in p.variants["e01_v1"] if r["role"] == "normal"}
    assert not normals & {r["image_key"] for r in rows}
    assert "det_index: 0" in (d / "classes.yaml").read_text()
    with pytest.raises(FileExistsError):
        write_plan(p, tmp_path / "out", {})


def test_load_collected_and_normal_listing(tmp_path):
    items = [{"image_key": f"302_12_{i}.JPG", "image_sha256": f"{i:064x}",
              "member": f"/302_12_{i}.JPG"} for i in range(5)]
    plan = {"plan_sha256": "ab" * 32, "items": items}
    (tmp_path / f"a-collect-v1-plan-{'ab' * 8}.json").write_text(json.dumps(plan))
    ck = {"plan_sha256": "ab" * 32, "next_index": 5, "counts": {"saved": 4},
          "excluded": [{"index": 2}],
          "parts": [{"name": "pa0", "first_index": 0, "end_index": 3},
                    {"name": "pa1", "first_index": 3, "end_index": 5}]}
    (tmp_path / f"a-collect-v1-ckpt-{'ab' * 8}-000002.json").write_text(json.dumps(ck))
    for v, recs in (("v1", 1), ("v2", 2)):
        state = {"new_parts": [{"name": f"raw-candidates-{v}", "records": [
            {"image_name_candidate": f"302_12_{v}{j}.JPG", "image_sha256": f"{v}{j}",
             "raw_path": f"raw/302_12_{v}{j}.JPG", "local_header_offset": j}
            for j in range(recs)]}]}
        with zipfile.ZipFile(tmp_path / f"scratch-indexed-collection-{v}-000003-complete.zip",
                             "w") as zf:
            zf.writestr("checkpoint.json", json.dumps({"state": state}))
    rows, info = load_collected(tmp_path)
    assert [r["image_source"] for r in rows] == ["pa0", "pa0", "pa1", "pa1"] + ["raw-candidates-v1"] \
        + ["raw-candidates-v2"] * 2
    assert info["collector_ledger_parts"] == ["raw-candidates-v1", "raw-candidates-v2"]
    ck["counts"]["saved"] = 5
    (tmp_path / f"a-collect-v1-ckpt-{'ab' * 8}-000003.json").write_text(json.dumps(ck))
    with pytest.raises(ValueError):
        load_collected(tmp_path)
    zp = tmp_path / "VS_양품_외판.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("/101_17_A.JPG", b"x")
    assert normal_listing([zp]) == {"101_17_a.jpg": ("VS_양품_외판.zip", "/101_17_A.JPG",
                                                     "8cdc1683")}


def test_cell_groups_are_whole(plan):
    p, _ = plan
    cells = defaultdict(set)
    for r in p.variants["e01_v1"]:
        cells[r["group_id"]].add((r["bucket"], r["split"]))
    assert all(len(c) == 1 for c in cells.values())


def test_collection_targets_priority_status_and_new_groups(plan):
    p, _ = plan
    _, sp, _, col, _, unc = population()
    sp = [dict(r) for r in sp]
    eng = dict(sp[-1], image_key="302_19_eng.JPG", part="엔진커버", label_archive="VL_x.zip")
    hull_tail = dict(sp[-2], image_key="302_17_tail.JPG", part="외판",
                     label_archive="TL_도막 손상_스크래치.zip")
    dup = dict(sp[-3], image_key="302_17_dup.JPG")
    rejected = dict(sp[-4], image_key="302_17_rej.JPG")
    group_of = dict(p.group_of, **{r["image_key"]: f"g_new_{i}" for i, r in
                                   enumerate((eng, hull_tail, dup, rejected))})
    collected = col[:12]  # 묶음 0 전부 + 묶음 1 일부(unc 의 묶음)
    known = {c["image_key"] for c in collected}
    pool = [r for r in sp if r["image_key"] in known or r["image_key"] == unc["image_key"]]
    pool += [eng, hull_tail, dup, rejected]
    index = {unc["image_key"].casefold(): {"image_sha256": "u" * 64, "local_header_offset": 7},
             "302_17_dup.jpg": {"image_sha256": collected[0]["image_sha256"],
                                "local_header_offset": 8},
             "302_17_rej.jpg": {"image_sha256": "r" * 64, "local_header_offset": 9}}
    rows, summary = collection_targets(pool, collected, index,
                                       {"r" * 64: "decoded_dimensions_mismatch"}, group_of)
    inferred, _ = collection_targets(pool, collected, index, {}, group_of, planned=["other.JPG"])
    assert {r["status"] for r in inferred if r["image_key"] == unc["image_key"]} == {
        "indexed_collector_initial_inferred"}
    by_key = {r["image_key"]: r for r in rows}
    assert rows[0]["image_key"] == "302_19_eng.JPG" and rows[0]["priority"] == 1
    assert by_key["302_19_eng.JPG"]["status"] == "unindexed_other_source:VL_x.zip"
    assert by_key["302_17_tail.JPG"]["status"] == "unindexed_ts_tail"
    assert by_key["302_17_rej.JPG"]["status"] == "indexed_previously_excluded:decoded_dimensions_mismatch"
    assert by_key[unc["image_key"]]["status"] == "indexed"
    assert "302_17_dup.JPG" not in by_key
    assert summary["skipped"] == {"collected_name": 12, "collected_same_bytes": 1}
    assert rows[-1]["new_groups_cumulative"] == sum(r["adds_new_group"] for r in rows)
    assert by_key[unc["image_key"]]["group_collected"] is True


def test_selection_out_guard(tmp_path):
    work = tmp_path / "nova508_work" / "selections" / "e01"
    assert check_selection_out(work) == work.resolve()
    work.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        check_selection_out(work)
    with pytest.raises(PermissionError):
        check_selection_out(tmp_path / "elsewhere")


def test_normal_pairs_follow_positive_parts():
    images, sp, npool, col, listed, _ = population()
    base = plan_e01(images, sp, npool, col, listed)
    assert base.report["normal_pair_fallback"]  # 기관실 → 엔진커버 짝이 없어 외판으로 대신
    images, sp, npool, col, listed, _ = population(engine_normals=4)
    paired = plan_e01(images, sp, npool, col, listed)
    assert paired.report["normal_pair_fallback"] == {}
    v1 = paired.variants["e01_v1"]
    engine_cells = {(r["bucket"], r["split"]) for r in v1 if r["role"] == "scratch"
                    and r["part"] == "기관실"}
    got = {(r["bucket"], r["split"]) for r in v1 if r["role"] == "normal" and r["part"] == "엔진커버"}
    assert engine_cells and got and got <= engine_cells
    assert check(v1, holdout=True) == []


# --------------------------------------------------------------------------- 증분 묶음(1103a-2, 구현 규약)

def _increment_inputs(tmp_path, *, engine_groups=(30, 12, 80, 7, 25, 18, 9, 40, 14, 22)):
    from data.e01_subset import read_selection

    images, sp, npool, col, listed, _ = population()
    add, normals = {}, dict(listed)
    day = datetime(2023, 1, 1, 9)
    n = 0

    def add_img(part, when, cats, src):
        nonlocal n
        n += 1
        key = f"{cats[0]}_{PART_CODE[part]}_9{n:05d}.JPG"
        box = [10.0, 10.0, 800.0, 400.0]
        images.append(_img(key, part, when, cats, [(6, *box)] if cats != (101,) else ()))
        if cats != (101,):
            sp.append({"image_key": key, "official_split": "Validation", "label_archive": "VL_s.zip",
                       "label_member": f"/{key}.json", "label_member_sha256": "1" * 64,
                       "width": 4000, "height": 3000, "part": part, "part_tier": "cabin_engine",
                       "date_captured": when.strftime("%Y-%m-%d %H:%M:%S"),
                       "scratch_boxes": [box], "other_class_ids": [303] if len(cats) > 1 else [],
                       "max_area_ratio": 0.03})
        src[key.casefold()] = ("VS_new.zip" if src is add else "VS_양품_엔진커버.zip", f"/{key}",
                               "0000abcd")
        return key
    for gi, size in enumerate(engine_groups):
        for i in range(size):
            add_img("엔진커버", day + timedelta(days=gi, minutes=i), (302,), add)
    add_img("엔진커버", day + timedelta(days=50), (302, 303), add)  # 다른 결함 동반
    # v1 묶음(스크래치 묶음 0, 선실) 안으로 들어가는 새 이미지 — 넣지 않아야 한다
    t0 = datetime.strptime(sp[0]["date_captured"], "%Y-%m-%d %H:%M:%S") + timedelta(minutes=1)
    frozen_key = add_img("선실", t0, (302,), add)
    for gi in range(25):  # 엔진커버 정상 묶음
        for i in range(15):
            add_img("엔진커버", day + timedelta(days=200 + gi, minutes=i), (101,), normals)
    # 새 이미지도 감사 모집단에는 처음부터 있다(실데이터와 같음) — v1 은 그 위에서 만든다
    base = plan_e01(images, sp, npool, col, listed)
    write_plan(base, tmp_path / "v1", {})
    v1_dir = tmp_path / "v1" / "e01_v1"
    v1_rows, v1_body = read_selection(v1_dir / "selection.csv")
    v1_groups = json.loads((v1_dir / "groups.json").read_bytes())
    v1_ann = [json.loads(x) for x in (v1_dir / "annotations.jsonl").read_text().splitlines()]
    return {"v1_rows": v1_rows, "v1_body": v1_body, "v1_groups": v1_groups, "v1_ann": v1_ann,
            "images": images, "sp": sp, "add": add, "normals": normals, "frozen_key": frozen_key}


def test_increment_keeps_v1_and_places_new_groups(tmp_path):
    from data.e01_subset import plan_increment, write_increment

    d = _increment_inputs(tmp_path)
    inc = plan_increment(d["v1_rows"], d["v1_groups"], d["images"], d["sp"], d["add"], d["normals"])
    rep = inc["report"]
    assert rep["excluded"]["v1_group_frozen"] == 1 and rep["excluded"]["scratch_other_class"] == 1
    assert rep["excluded"]["scratch_group_cap"] == 80 - 60
    new = inc["new_rows"]
    assert d["frozen_key"] not in {r["image_key"] for r in new}
    assert not {r["group_id"] for r in new} & set(d["v1_groups"])
    sc = [r for r in new if r["role"] == "scratch"]
    assert len(sc) == sum((30, 12, 60, 7, 25, 18, 9, 40, 14, 22))
    assert {r["bucket"] for r in sc} <= {"holdout", "s3"} and any(r["bucket"] == "holdout" for r in sc)
    # 정상: 칸마다 floor(n·0.4/0.6) 이하, 엔진커버 짝, 부족 0
    for c in {(r["bucket"], r["split"]) for r in sc}:
        n_sc = sum((r["bucket"], r["split"]) == c for r in sc)
        n_no = [r for r in new if r["role"] == "normal" and (r["bucket"], r["split"]) == c]
        assert len(n_no) == int(n_sc * 0.4 / 0.6) and {r["part"] for r in n_no} <= {"엔진커버"}
    assert rep["normal_shortfall"] == {}
    # v1 행 · 칸 불변(바이트), 보류 증감
    summary = write_increment(inc, tmp_path / "out", d["v1_body"], d["v1_ann"], {"x": 1})
    assert summary["checks"] == []
    out = tmp_path / "out" / "e01_v1_1"
    meta = json.loads((out / "meta.json").read_bytes())
    assert meta["v1_rows_unchanged"] is True
    h = json.loads((out / "holdout_v2.json").read_bytes())
    added = sum(r["bucket"] == "holdout" for r in new)
    assert h["v2"]["scratch"]["images"] + h["v2"]["normal"]["images"] == \
        sum(r["bucket"] == "holdout" for r in d["v1_rows"]) + added
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        write_increment(inc, tmp_path / "out", d["v1_body"], d["v1_ann"], {})


def test_increment_deterministic_and_rejects_group_drift(tmp_path):
    from data.e01_subset import plan_increment

    d = _increment_inputs(tmp_path)
    args = (d["v1_rows"], d["v1_groups"], d["images"], d["sp"], d["add"], d["normals"])
    a, b = plan_increment(*args), plan_increment(*args)
    assert [(r["image_key"], r["bucket"], r["split"]) for r in a["new_rows"]] == \
        [(r["image_key"], r["bucket"], r["split"]) for r in b["new_rows"]]
    bad = [dict(r) for r in d["v1_rows"]]
    bad[0]["group_id"] = "g_000000000000"
    with pytest.raises(ValueError, match="group ids differ"):
        plan_increment(bad, *args[1:])

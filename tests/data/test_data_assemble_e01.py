"""E01 조립(Colab 절차)의 합성 전 경로 — 작은 JPEG · 라벨, 실데이터 · 네트워크 0."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import defaultdict

import pytest
from test_data_e01_subset import jpeg_bytes, population

from data.assemble_e01 import AssembleError, assemble
from data.e01_subset import E01Config, nkey, plan_e01, write_plan
from data.importer import verify_subset

CFG = E01Config(group_cap=5, lite_cap=3,
                normal_targets={"train": 12, "val": 4, "test": 4, "holdout": 4},
                lite_normal={"train": 6, "val": 3, "test": 3})
COLLECTOR_PART = "raw-candidates-" + "c" * 32 + ".zip"


def _zip(path, members):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e01")
    blobs = {}
    images, sp, npool, col, listed, unc = population(blobs, unc_index=311)  # 묶음 8(3장)의 첫 장
    first = plan_e01(images, sp, npool, col, listed, CFG)
    v1 = first.variants["e01_v1"]
    rotated = next(r["image_key"] for r in v1 if r["role"] == "scratch" and r["split"] == "train")
    blobs["images"][rotated] = jpeg_bytes(rotated, (48, 64), orientation=6)  # 저장 48×64 + EXIF 6 → 적용 뒤 64×48 = 라벨
    for c in col:
        if c["image_key"] == rotated:
            c["image_sha256"] = hashlib.sha256(blobs["images"][rotated]).hexdigest()
    wrong = next(r["image_key"] for r in v1 if r["role"] == "normal" and r["split"] == "val")
    blobs["images"][wrong] = jpeg_bytes(wrong, (40, 40))
    import zlib
    listed[nkey(wrong)] = (*listed[nkey(wrong)][:2], f"{zlib.crc32(blobs['images'][wrong]):08x}")
    plan = plan_e01(images, sp, npool, col, listed, CFG)
    write_plan(plan, root / "sel", {"synthetic": True})
    parts, normals, labels = root / "parts", root / "normal", root / "labels"
    for d in (parts, normals, labels):
        d.mkdir()
    by_part = defaultdict(dict)
    for c in col:
        by_part[c["image_source"]][c["image_member"]] = blobs["images"][c["image_key"]]
    for name, members in by_part.items():
        _zip(parts / name, members)
    manifest = {"image_name_candidate": unc["image_key"], "image_sha256": unc["image_sha256"],
                "raw_path": f"raw/{unc['image_key']}"}
    _zip(parts / COLLECTOR_PART, {"manifest.jsonl": json.dumps(manifest) + "\n",
                              manifest["raw_path"]: blobs["images"][unc["image_key"]]})
    by_zip = defaultdict(dict)
    for name, member, _ in listed.values():
        key = member.lstrip("/")
        by_zip[name][member] = blobs["images"][key]
    for name, members in by_zip.items():
        _zip(normals / name, members)
    by_label = defaultdict(dict)
    for (arc, member), data in blobs["labels"].items():
        by_label[arc][member] = data
    for arc, members in by_label.items():
        _zip(labels / arc, members)
    return {"root": root, "plan": plan, "rotated": rotated, "wrong": wrong, "unc": unc,
            "dirs": {"parts_dir": parts, "label_dirs": [labels], "normal_dir": normals}}


def _assemble(world, variant, name, **kw):
    out = world["root"] / "work" / "subsets" / variant / f"{name}.zip"
    return out, assemble(world["root"] / "sel" / variant, out_zip=out, synthetic=True,
                         group_cap=5, staging_root=world["root"] / f"stage-{name}",
                         **world["dirs"], **kw)


def test_v1_assembles_to_b_format_zip(world, tmp_path):
    out, res = _assemble(world, "e01_v1", "e01_v1_syn", resolve_collector_initial=True)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    assert res["sha256"] == digest
    assert (out.parent / f"{out.name}.sha256").read_text() == f"{digest}  {out.name}\n"
    # D19: EXIF 적용 프레임 = 라벨 프레임 — 회전 표지 상자 이미지(rotated)는 남고, 적용 뒤에도 크기가 다른 정상(wrong)은 제외
    assert res["excluded_counts"] == {"A10.size_mismatch_exif_applied": 1}
    assert res["frame_notes"]["scratch:exif_applied:6"] == 1
    assert res["golden_frame"]["image_key"] == world["rotated"]
    assert res["golden_frame"]["exif_orientation"] == 6
    assert res["collector_initial"]["added"] == 1
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path)
    b = tmp_path / out.stem
    meta = verify_subset(b)
    assert meta["b_adapter"]["index_space"] == "task"
    rows = list(csv.DictReader((b / "subset_images.csv").open(encoding="utf-8")))
    keys = {r["image_key"] for r in rows}
    assert world["unc"]["image_key"] in keys
    assert world["rotated"] in keys and world["wrong"] not in keys
    rot = next(r for r in rows if r["image_key"] == world["rotated"])
    assert (rot["frame_note"], rot["width_actual"], rot["height_actual"], rot["width"]) == \
        ("exif_applied:6", "48", "64", "64")  # 바이트 · 라벨 크기 · 상자는 그대로
    assert {r["bucket"] for r in rows} == {"holdout", "s1", "s2", "s3"}
    boxes = [json.loads(x) for x in (b / "annotations.jsonl").read_text().splitlines()]
    assert {(x["det_index"], x["aihub_id"]) for x in boxes} == {(0, 302)}
    normals = {r["image_key"] for r in rows if r["category_ids"] == "101"}
    assert normals and not normals & {x["image_key"] for x in boxes}
    with pytest.raises(FileExistsError):
        _assemble(world, "e01_v1", "e01_v1_syn", resolve_collector_initial=True)


def test_lite_assembles_without_holdout(world, tmp_path):
    out, res = _assemble(world, "e01_lite", "e01_lite_syn")
    assert res["collector_initial"] is None
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path)
    rows = list(csv.DictReader((tmp_path / out.stem / "subset_images.csv").open(encoding="utf-8")))
    assert "holdout" not in {r["bucket"] for r in rows}


def test_real_mode_needs_data_paths_and_tamper_is_refused(world, tmp_path):
    with pytest.raises(AssembleError):
        assemble(world["root"] / "sel" / "e01_lite", out_zip=tmp_path / "x.zip",
                 staging_root=tmp_path / "s1", **world["dirs"])
    sel = tmp_path / "sel"
    sel.mkdir()
    for p in (world["root"] / "sel" / "e01_lite").iterdir():
        (sel / p.name).write_bytes(p.read_bytes())
    (sel / "selection.csv").write_bytes((sel / "selection.csv").read_bytes() + b"x\n")
    with pytest.raises(AssembleError):
        assemble(sel, out_zip=tmp_path / "y.zip", synthetic=True, staging_root=tmp_path / "s2",
                 **world["dirs"])
    assert not (tmp_path / "y.zip").exists()


def test_notebook_cells_parse_and_carry_no_ids():
    import ast
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[2] / "notebooks"
                     / "assemble_e01.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    for line in ('CODE_COMMIT = ""', 'STAMP = ""', 'APPROVAL = {"by": "", "at": "", "ref": ""}'):
        assert line in code[0]
    assert "/Users/" not in json.dumps(nb, ensure_ascii=False)


def test_mac_real_mode_paths_cap_and_layout(world, tmp_path, monkeypatch):
    """1102d: runtime=mac 승인 · image_root 아래 입력 · ~/nova508_data/subsets 아래 출력 · 용량 상한(합성)."""
    import shutil

    from data.paths import DataPaths, RealDataAccessDenied

    root = tmp_path / "nova508_data"
    monkeypatch.setattr("data.paths.NOVA_DATA_ROOT", root)
    monkeypatch.setattr("data.assemble_e01.NOVA_DATA_ROOT", root)
    ds = tmp_path / "drive" / "194.선박 도장 품질 측정 데이터"
    dirs = {"parts_dir": ds / "parts", "normal_dir": ds / "normal", "label_dirs": [ds / "labels"]}
    for k, d in (("parts_dir", "parts"), ("normal_dir", "normal")):
        shutil.copytree(world["dirs"][k], ds / d)
    shutil.copytree(world["dirs"]["label_dirs"][0], ds / "labels")
    paths = DataPaths(mode="real", runtime="mac",
                      approval={"by": "사용자", "at": "2026-11-02", "ref": "D16 · 1102d"},
                      label_root=ds / "labels", image_root=ds, work_root=root)
    sub = root / "subsets"
    kw = {"data_paths": paths, "env": {}, "content_dir": tmp_path / "none", **dirs}
    sel = world["root"] / "sel" / "e01_lite"
    with pytest.raises(RealDataAccessDenied):  # 입력이 image_root 밖
        assemble(sel, out_zip=sub / "e01_lite" / "a.zip", staging_root=sub / "_st", b_out=sub / "a",
                 **{**kw, "parts_dir": world["dirs"]["parts_dir"]})
    with pytest.raises(RealDataAccessDenied):  # 출력이 subsets 밖
        assemble(sel, out_zip=tmp_path / "a.zip", staging_root=sub / "_st", b_out=sub / "a", **kw)
    monkeypatch.setattr("data.assemble_e01.nova_data_cap", lambda: 10)
    with pytest.raises(RealDataAccessDenied):  # 용량 상한
        assemble(sel, out_zip=sub / "e01_lite" / "a.zip", staging_root=sub / "_st", b_out=sub / "a", **kw)
    monkeypatch.setattr("data.assemble_e01.nova_data_cap", lambda: 1 << 40)
    out = sub / "e01_lite" / "e01_lite_x.zip"
    res = assemble(sel, out_zip=out, staging_root=sub / "_stage", b_out=sub / "e01_lite_x", **kw)
    assert res["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert not (sub / "_stage").exists()  # staging(데이터 서브셋 · 임시 ZIP) 은 지워진다
    meta = verify_subset(sub / "e01_lite_x")  # 학습 폴더는 승인 경로에 남는다(하드링크 shard)
    assert meta["b_adapter"]["index_space"] == "task"
    drive = tmp_path / "drive" / "nova508_work" / "subsets" / "e01_v1" / "v.zip"  # ZIP 은 Drive 로 바로
    res = assemble(world["root"] / "sel" / "e01_v1", out_zip=drive, staging_root=sub / "_st2",
                   b_out=sub / "_st2" / "b", **kw)
    assert res["sha256"] == hashlib.sha256(drive.read_bytes()).hexdigest() and not (sub / "_st2").exists()


def _source_selection(world, tmp_path, *, bad_crc=False):
    """lite 의 스크래치 몇 장을 증분 모드 꼴(collect_source 'source:', 원천 ZIP · crc32, sha 빈칸)로 바꾼 선택 폴더."""
    import zlib

    src = world["root"] / "sel" / "e01_lite"
    sel = tmp_path / "sel_src"
    sel.mkdir()
    for p in src.iterdir():
        (sel / p.name).write_bytes(p.read_bytes())
    rows = list(csv.DictReader((sel / "selection.csv").open(encoding="utf-8")))
    moved, members = [], {}
    for r in rows:
        if r["role"] == "scratch" and len(moved) < 4 and r["image_key"] != world["rotated"]:
            data = _blob(world, r)
            crc = f"{zlib.crc32(data):08x}"
            r.update(collect_source="source:VS_src.zip", image_source="VS_src.zip",
                     image_member=f"/{r['image_key']}", image_sha256="",
                     image_crc32="00000000" if bad_crc and not moved else crc)
            members[f"/{r['image_key']}"] = data
            moved.append(r["image_key"])
    with (sel / "selection.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    srcdir = tmp_path / "source"
    srcdir.mkdir()
    _zip(srcdir / "VS_src.zip", members)
    sums = "".join(f"{hashlib.sha256((sel / n).read_bytes()).hexdigest()}  {n}\n"
                   for n in sorted(p.name for p in sel.iterdir() if p.name != "SHA256SUMS"))
    (sel / "SHA256SUMS").write_text(sums, encoding="utf-8")
    return sel, srcdir, moved


def _blob(world, r):
    with zipfile.ZipFile(world["dirs"]["parts_dir"] / r["image_source"]) as zf:
        return zf.read(r["image_member"])


def test_source_zip_scratch_rows_read_from_source_dir(world, tmp_path):
    sel, srcdir, moved = _source_selection(world, tmp_path)
    out = tmp_path / "work" / "subsets" / "src.zip"
    res = assemble(sel, out_zip=out, synthetic=True, staging_root=tmp_path / "st",
                   source_dir=srcdir, **world["dirs"])
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "x")
    rows = {r["image_key"]: r for r in csv.DictReader(
        (tmp_path / "x" / out.stem / "subset_images.csv").open(encoding="utf-8"))}
    for k in moved:
        assert rows[k]["image_archive"] == "VS_src.zip" and len(rows[k]["image_sha256"]) == 64
    assert res["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    # 원천 폴더를 주지 않으면 normal_dir 에서 찾는다 — 거기 없으면 실패(부분 조립 0)
    with pytest.raises(FileNotFoundError):
        assemble(sel, out_zip=tmp_path / "work" / "subsets" / "n.zip", synthetic=True,
                 staging_root=tmp_path / "st2", **world["dirs"])


def test_source_zip_crc_mismatch_refused(world, tmp_path):
    sel, srcdir, _ = _source_selection(world, tmp_path, bad_crc=True)
    with pytest.raises(AssembleError, match="crc32"):
        assemble(sel, out_zip=tmp_path / "work" / "subsets" / "bad.zip", synthetic=True,
                 staging_root=tmp_path / "st", source_dir=srcdir, **world["dirs"])
    assert not (tmp_path / "work" / "subsets" / "bad.zip").exists()


def test_normal_ratio_trim_removes_only_unprotected_from_rank_tail(world, tmp_path):
    from data.assemble_e01 import trim_normals
    from data.e01_subset import rank

    sel_rows = list(csv.DictReader((world["root"] / "sel" / "e01_lite" / "selection.csv")
                                   .open(encoding="utf-8")))
    kept = {r["image_key"]: ({**r, "image_sha256": "x" * 64}, b"") for r in sel_rows}
    normals = sorted(k for k, (r, _) in kept.items() if r["role"] == "normal")
    protect = {nkey(k) for k in normals[::2]}  # 절반을 보호(v1 몫)
    res = trim_normals(dict(kept), 0.2, protect, 20261024, splits=("train", "val", "test"))
    removed = {x["image_key"] for x in res["removed"]}
    assert removed and not {nkey(k) for k in removed} & protect
    after = {k: v for k, v in kept.items() if k not in removed}
    cells = defaultdict(lambda: [0, 0])
    for r, _ in after.values():
        cells[f"{r['bucket']}/{r['split']}"][r["role"] == "normal"] += 1
    for c, (n_s, n_n) in cells.items():
        assert n_n / (n_s + n_n) <= 0.2 + 1e-9 or c in res["shortfall"]
    for c in {x["cell"] for x in res["removed"]}:  # 칸 안에서 남은 보호 밖 정상은 뺀 것보다 순위가 앞
        left = [k for k, (r, _) in after.items() if r["role"] == "normal"
                and f"{r['bucket']}/{r['split']}" == c and nkey(k) not in protect]
        gone = [x["image_key"] for x in res["removed"] if x["cell"] == c]
        assert all(rank(20261024, a) < rank(20261024, b) for a in left for b in gone)
    assert trim_normals(dict(kept), 0.2, protect, 20261024, splits=("train", "val", "test"))[
        "removed_sha256"] == res["removed_sha256"]


def test_normal_ratio_trim_default_spares_holdout_and_test(world):
    """1103a-6: 기본 적용 칸은 train · val — 공통 보류 · 사일로 test 정상은 빼지 않는다."""
    from data.assemble_e01 import trim_normals

    sel_rows = list(csv.DictReader((world["root"] / "sel" / "e01_v1" / "selection.csv")
                                   .open(encoding="utf-8")))
    kept = {r["image_key"]: ({**r, "image_sha256": "x" * 64}, b"") for r in sel_rows}
    res = trim_normals(dict(kept), 0.05, set(), 20261024)
    cells = {x["cell"] for x in res["removed"]}
    assert res["removed"] and res["splits"] == ["train", "val"]
    assert all(c.split("/")[1] in ("train", "val") for c in cells)

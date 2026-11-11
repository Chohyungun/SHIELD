"""서브셋 생성(Colab 절차의 합성 시험) · 공통 importer(B2) · YOLO 변환(A-Q8).

Mac 에서는 합성 ZIP 만 쓴다. 실제 Drive 마운트 · Colab 은 호출하지 않는다.
"""

import csv
import hashlib
import io
import json
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from data.audit import run_label_audit
from data.build_subset import SubsetBuildError, build_subset, measure_archive_throughput
from data.export_yolo import export_yolo, yolo_lines
from data.fixtures import FixtureSpec, make_synthetic_dataset, write_zip
from data.importer import SubsetVerificationError, safe_extract, verify_subset
from data.manifest import write_manifest
from data.paths import RealDataAccessDenied
from data.split import build_split, load_split_config
from data.subset import SubsetConfig

CFG = SubsetConfig(det_train_per_class=20, normal_val_per_split=10, calib_n=10,
                   shard_max_bytes=64 * 1024)
NOW = datetime(2026, 1, 1)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    make_synthetic_dataset(root / "fx", FixtureSpec(n_ships=80, sessions_per_ship=10,
                                                    make_images=True), seed=13)
    audit = run_label_audit(sorted((root / "fx" / "labels").glob("*.zip")))
    res = build_split(audit.images, load_split_config(), audit_summary=audit.summary)
    assert res.status == "OK"
    write_manifest(res, root / "manifest", now=NOW, code_commit="x")
    return {"root": root, "labels": root / "fx" / "labels", "images": root / "fx" / "images",
            "manifest": root / "manifest", "audit": audit}


def _build(world, out, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("staging_root", out.parent / f"{out.name}-staging")
    return build_subset(world["manifest"], world["labels"], world["images"], out, CFG, **kw)


def _contract(out):
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())
            if p.name not in ("provenance.json", "SHA256SUMS.provenance")}


def test_build_writes_expected_files_and_verifies(world, tmp_path):
    out = tmp_path / "s1"
    _build(world, out)
    names = sorted(p.name for p in out.iterdir())
    shards = [n for n in names if n.startswith("images-")]
    assert len(shards) > 1  # 작은 shard 상한으로 여러 개
    assert set(names) - set(shards) == {
        "COMPLETE", "SHA256SUMS", "SHA256SUMS.provenance", "annotations.jsonl", "calib.csv",
        "class_map_v0.yaml", "exposure.csv", "labels-0000.tar", "meta.json", "provenance.json",
        "subset_images.csv", "task_classes.yaml"}
    meta = verify_subset(out)
    assert meta["class_map_version"] == "aihub71447-cmap-v0"
    assert not (tmp_path / "s1-staging").exists()


def test_build_is_byte_deterministic_and_mode_independent(world, tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _build(world, a)
    _build(world, b, now=datetime(2027, 1, 1), code_commit="other")
    _build(world, c, read_mode="copy_then_read")
    assert _contract(a) == _contract(b) == _contract(c)
    pa = json.loads((a / "provenance.json").read_text())
    pc = json.loads((c / "provenance.json").read_text())
    assert pa["read_mode"] == "mount" and pc["read_mode"] == "copy_then_read"


def test_auto_mode_switches_on_slow_mount(world, tmp_path):
    out = tmp_path / "auto"
    _build(world, out, read_mode="auto", min_mount_mib_per_s=1e12)
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["read_mode"] == "copy_then_read"
    assert prov["throughput"]["bytes"] > 0 and prov["throughput"]["seconds"] >= 0


def test_measure_throughput(world):
    zips = sorted(world["labels"].glob("*.zip"), key=lambda p: p.stat().st_size)
    m = measure_archive_throughput(zips[0])
    assert m["bytes"] > 0 and m["mib_per_s"] > 0 and m["members"] > 0


def test_tar_members_match_csv_and_source_zip(world, tmp_path):
    out = tmp_path / "s"
    _build(world, out)
    with open(out / "subset_images.csv", encoding="utf-8", newline="") as fh:
        rows = {r["image_key"]: r for r in csv.DictReader(fh)}
    seen = {}
    for shard in sorted(out.glob("images-*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf.getmembers():
                data = tf.extractfile(m).read()
                seen[m.name] = hashlib.sha256(data).hexdigest()
                assert Image.open(io.BytesIO(data)).size == (96, 43)
    for r in rows.values():
        assert seen[r["tar_member"]] == r["image_sha256"]
        with zipfile.ZipFile(world["images"] / r["image_archive"]) as zf:
            assert hashlib.sha256(zf.read(r["image_member"])).hexdigest() == r["image_sha256"]


def test_annotations_match_audit_boxes(world, tmp_path):
    out = tmp_path / "s"
    _build(world, out)
    boxes = {r.image_key: [list(b) for b in r.det_boxes] for r in world["audit"].images}
    lines = (out / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        rec = json.loads(line)
        assert rec["boxes"] == boxes[rec["image_key"]]


def test_exposure_is_train_and_val(world, tmp_path):
    out = tmp_path / "s"
    _build(world, out)
    with open(out / "subset_images.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["split"] for r in rows} == {"train", "val"}
    exposure = (out / "exposure.csv").read_text().splitlines()[1:]
    assert exposure == sorted(r["image_key"] for r in rows)


def test_refuses_existing_output(world, tmp_path):
    out = tmp_path / "s"
    out.mkdir()
    with pytest.raises(FileExistsError):
        _build(world, out)


def test_refuses_cloudstorage_paths(world, tmp_path):
    fake = Path.home() / "Library" / "CloudStorage" / "GoogleDrive-x" / "labels"
    with pytest.raises(RealDataAccessDenied):
        build_subset(world["manifest"], fake, world["images"], tmp_path / "s", CFG, now=NOW,
                     env={}, content_dir=tmp_path / "no")


def test_refuses_real_mode_without_approval(world, tmp_path):
    from data.paths import DataPaths

    paths = DataPaths(mode="real", runtime="colab", approval={}, label_root=world["labels"],
                      image_root=world["images"], work_root=tmp_path)
    with pytest.raises(RealDataAccessDenied):
        _build(world, tmp_path / "subsets" / "s", data_paths=paths)


def _copy_world_with(world, tmp_path, mutate):
    import shutil

    images = tmp_path / "images"
    shutil.copytree(world["images"], images)
    labels = tmp_path / "labels"
    shutil.copytree(world["labels"], labels)
    mutate(labels, images)
    return labels, images


def _rewrite_member(zip_path, member, data):
    with zipfile.ZipFile(zip_path) as zf:
        items = [(i.filename, zf.read(i.filename)) for i in zf.infolist()]
    write_zip(zip_path, [(n, data if n == member else d, True) for n, d in items])


def _subset_rows(world, tmp_path):
    out = tmp_path / "probe"
    _build(world, out)
    with open(out / "subset_images.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_crc_corruption_fails_without_output(world, tmp_path):
    from data.fixtures import corrupt_member

    row = _subset_rows(world, tmp_path)[0]
    # fixture 원천 멤버는 stored 라 첫 바이트를 뒤집으면 CRC 가 깨진다.
    labels, images = _copy_world_with(
        world, tmp_path,
        lambda lab, img: corrupt_member(img / row["image_archive"], row["image_member"]))
    out = tmp_path / "bad"
    with pytest.raises(SubsetBuildError):
        build_subset(world["manifest"], labels, images, out, CFG, now=NOW,
                     staging_root=tmp_path / "bad-staging")
    assert not out.exists() and not (tmp_path / "bad-staging").exists()


def test_label_bytes_must_match_manifest(world, tmp_path):
    row = _subset_rows(world, tmp_path)[0]

    def mutate(lab, img):
        with zipfile.ZipFile(lab / row["label_archive"]) as zf:
            data = zf.read(row["label_member"])
        _rewrite_member(lab / row["label_archive"], row["label_member"], data + b" ")
    labels, images = _copy_world_with(world, tmp_path, mutate)
    with pytest.raises(SubsetBuildError):
        build_subset(world["manifest"], labels, images, tmp_path / "bad", CFG, now=NOW,
                     staging_root=tmp_path / "bad-staging")


def test_declared_size_mismatch_excludes_image(world, tmp_path):
    row = _subset_rows(world, tmp_path)[0]
    buf = io.BytesIO()
    Image.new("RGB", (50, 20)).save(buf, format="JPEG")
    labels, images = _copy_world_with(
        world, tmp_path, lambda lab, img: _rewrite_member(img / row["image_archive"],
                                                          row["image_member"], buf.getvalue()))
    out = tmp_path / "s"
    build_subset(world["manifest"], labels, images, out, CFG, now=NOW,
                 staging_root=tmp_path / "s-staging")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["excluded"] == {row["image_key"]: "A10.size_mismatch"}
    keys = (out / "exposure.csv").read_text().splitlines()
    assert row["image_key"] not in keys


# --------------------------------------------------------------------------- importer(B2)


def test_verify_subset_detects_problems(world, tmp_path):
    import shutil

    out = tmp_path / "s"
    _build(world, out)
    for breaker in ("missing_complete", "wrong_complete", "tampered_shard", "missing_shard"):
        copy = tmp_path / breaker
        shutil.copytree(out, copy)
        shard = min(copy.glob("images-*.tar"))
        if breaker == "missing_complete":
            (copy / "COMPLETE").unlink()
        elif breaker == "wrong_complete":
            (copy / "COMPLETE").write_text("0" * 64 + "\n")
        elif breaker == "tampered_shard":
            with open(shard, "r+b") as fh:
                fh.seek(1000)
                fh.write(b"X")
        else:
            shard.unlink()
        with pytest.raises(SubsetVerificationError):
            verify_subset(copy)
    with pytest.raises(SubsetVerificationError):
        verify_subset(out, shards=["images-9999.tar"])


def _tar(path, entries):
    with tarfile.open(path, "w") as tf:
        for name, kind, data in entries:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            elif kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, data
                tf.addfile(info)
            elif kind == "hardlink":
                info.type, info.linkname = tarfile.LNKTYPE, data
                tf.addfile(info)
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                tf.addfile(info)


def test_safe_extract_accepts_regular_files(tmp_path):
    shard = tmp_path / "ok.tar"
    _tar(shard, [("images", "dir", None), ("images/a.jpg", "file", b"a"),
                 ("images/b.jpg", "file", b"bb")])
    names = safe_extract(shard, tmp_path / "dest")
    assert names == ["images/a.jpg", "images/b.jpg"]
    assert (tmp_path / "dest" / "images" / "b.jpg").read_bytes() == b"bb"


@pytest.mark.parametrize("entry", [
    ("/abs/evil.jpg", "file", b"x"),
    ("images/../../evil.jpg", "file", b"x"),
    ("images/link.jpg", "symlink", "/etc/passwd"),
    ("images/hard.jpg", "hardlink", "images/a.jpg"),
])
def test_safe_extract_rejects_dangerous_entries(tmp_path, entry):
    shard = tmp_path / "bad.tar"
    _tar(shard, [("images/a.jpg", "file", b"a"), entry])
    with pytest.raises(SubsetVerificationError):
        safe_extract(shard, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()  # 검사가 끝나기 전에는 아무것도 꺼내지 않는다


# --------------------------------------------------------------------------- YOLO(A-Q8)


def test_yolo_lines_math():
    assert yolo_lines([(0, 10.0, 10.0, 20.0, 10.0)], 100, 50) == [
        "0 0.200000 0.300000 0.200000 0.200000"]
    assert yolo_lines([], 100, 50) == []


def test_export_yolo_from_subset(world, tmp_path):
    out = tmp_path / "s"
    _build(world, out)
    dest = tmp_path / "yolo"
    counts = export_yolo(out, dest)
    recs = [json.loads(x) for x in (out / "annotations.jsonl").read_text().splitlines()]
    assert counts["files"] == len(recs)
    for rec in recs:
        txt = dest / "labels" / rec["split"] / (rec["image_key"].rsplit(".", 1)[0] + ".txt")
        lines = txt.read_text().splitlines()
        assert len(lines) == len(rec["boxes"])
        for line in lines:
            cls, *vals = line.split()
            assert 0 <= int(cls) <= 7 and all(0.0 <= float(v) <= 1.0 for v in vals)
    data_yaml = (dest / "data.yaml").read_text(encoding="utf-8")
    assert "aihub71447-cmap-v0" in data_yaml and "peeling" in data_yaml


def test_rooted_member_names_give_clean_tar_paths(tmp_path):
    root = tmp_path / "w"
    make_synthetic_dataset(root / "fx", FixtureSpec(n_ships=80, sessions_per_ship=10,
                                                    make_images=True, member_layout="rooted"),
                           seed=13)
    audit = run_label_audit(sorted((root / "fx" / "labels").glob("*.zip")))
    res = build_split(audit.images, load_split_config(), audit_summary=audit.summary)
    write_manifest(res, root / "m", now=NOW, code_commit="x")
    out = build_subset(root / "m", root / "fx" / "labels", root / "fx" / "images", root / "s",
                       CFG, now=NOW, staging_root=root / "st")
    with tarfile.open(out / "labels-0000.tar") as tf:
        names = tf.getnames()
    assert names and not any("//" in n for n in names)
    safe_extract(out / "labels-0000.tar", root / "x")


SINGLE = SubsetConfig(det_classes=(302,), det_train_per_class=20, normal_train_count=8,
                      normal_val_per_split=4, calib_n=5, shard_max_bytes=64 * 1024)


def test_single_class_subset_and_yolo(world, tmp_path):
    import yaml

    out = build_subset(world["manifest"], world["labels"], world["images"], tmp_path / "s",
                       SINGLE, now=NOW, staging_root=tmp_path / "st")
    meta = verify_subset(out)
    assert meta["task_classes"] == [302]
    tc = yaml.safe_load((out / "task_classes.yaml").read_text(encoding="utf-8"))
    assert tc["task_classes"] == [302] and tc["index_map"] == {302: 0}
    assert tc["names"] == ["scratch"] and tc["class_map_version"] == "aihub71447-cmap-v0"
    recs = [json.loads(x) for x in (out / "annotations.jsonl").read_text().splitlines()]
    assert {b[0] for r in recs for b in r["boxes"]} == {6}  # v0 det_index 는 그대로
    dest = tmp_path / "yolo"
    export_yolo(out, dest)  # task_classes 는 서브셋 meta 를 따른다
    data = yaml.safe_load((dest / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 1 and data["names"] == ["scratch"] and data["index_map"] == {302: 0}
    for txt in (dest / "labels").rglob("*.txt"):
        assert all(line.split()[0] == "0" for line in txt.read_text().splitlines())


def test_export_refuses_classes_outside_task(world, tmp_path):
    out = tmp_path / "s"
    _build(world, out)  # 8종 서브셋
    with pytest.raises(ValueError):
        export_yolo(out, tmp_path / "y", task_classes=(302,))


def test_default_export_keeps_eight_classes(world, tmp_path):
    import yaml

    out = tmp_path / "s"
    _build(world, out)
    export_yolo(out, tmp_path / "y")
    data = yaml.safe_load((tmp_path / "y" / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 8 and data["index_map"] == {c: i for i, c in enumerate(
        (202, 203, 204, 205, 206, 301, 302, 303))}

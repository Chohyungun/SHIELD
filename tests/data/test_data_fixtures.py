"""합성 fixture 생성기 시험 — 실데이터 0, 공개 스키마 구조만."""

import io
import json
import zipfile
from collections import Counter

import pytest
from PIL import Image

from data.archives import expected_inventory, load_archive_rules, parse_archive_name
from data.fixtures import FAULT_KINDS, FixtureSpec, FixtureTooLarge, make_synthetic_dataset
from data.zipio import list_members, read_member


def _strict_issues(docs):
    return [i for d in docs for i in d.issues if i.severity in ("E", "W")]


def _records(docs):
    out = set()
    for d in docs:
        cats = {}
        for a in d.annotations:
            cats.setdefault(a.image_key, set()).add(a.category_id)
        parts = {a.image_key: a.part for a in d.annotations}
        for img in d.images:
            out.add((img.image_key, img.official_split, d.archive,
                     tuple(sorted(cats[img.image_key])), parts[img.image_key]))
    return out


def test_clean_fixture_parses_without_issues(tmp_path, parse_labels):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(), seed=7)
    docs = parse_labels(tmp_path / "labels")
    assert _strict_issues(docs) == []
    keys = sorted(img.image_key for d in docs for img in d.images)
    assert keys == sorted(r["image_key"] for r in led.images)
    present = sorted(p.name for p in (tmp_path / "labels").glob("*.zip"))
    assert present == sorted(expected_inventory(load_archive_rules(), "label"))


def test_every_class_present_and_in_its_archive(tmp_path, parse_labels):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(), seed=7)
    rules = load_archive_rules()
    seen = Counter()
    for r in led.images:
        arc = parse_archive_name(r["archive"], rules)
        assert r["class_ids"] == [arc.expected_class]
        if arc.expected_part is not None:
            assert r["part"] == arc.expected_part
        seen[arc.expected_class] += 1
    assert set(seen) == {101, 201, 202, 203, 204, 205, 206, 207, 301, 302, 303}


@pytest.mark.parametrize(
    "variant",
    [
        {"doc_form": "per_class"},
        {"member_layout": "nested"},
        {"doc_form": "per_class", "member_layout": "nested", "member_name_encoding": "cp949"},
        {"member_name_encoding": "nfd", "archive_name_nfd": True},
        {"image_level_geom": "absent"},
        {"image_level_geom": "full"},
        {"member_layout": "rooted"},  # 실데이터 관측: 멤버 이름이 "/" 로 시작
    ],
)
def test_variants_parse_to_same_records(tmp_path, parse_labels, variant):
    base = tmp_path / "base"
    other = tmp_path / "other"
    make_synthetic_dataset(base, FixtureSpec(), seed=11)
    make_synthetic_dataset(other, FixtureSpec(**variant), seed=11)
    a, b = parse_labels(base / "labels"), parse_labels(other / "labels")
    assert _strict_issues(b) == []
    assert _records(a) == _records(b)


def test_per_class_form_has_one_doc_per_archive(tmp_path, parse_labels):
    make_synthetic_dataset(tmp_path, FixtureSpec(doc_form="per_class"), seed=3)
    docs = parse_labels(tmp_path / "labels")
    assert len(docs) == 40
    assert max(len(d.images) for d in docs) > 1


def test_bytes_are_deterministic(tmp_path):
    spec = FixtureSpec(make_images=True, faults=(("bbox_mismatch", 1), ("crc_corrupt", 1)))
    make_synthetic_dataset(tmp_path / "1", spec, seed=5)
    make_synthetic_dataset(tmp_path / "2", spec, seed=5)
    files1 = sorted(p.relative_to(tmp_path / "1") for p in (tmp_path / "1").rglob("*") if p.is_file())
    files2 = sorted(p.relative_to(tmp_path / "2") for p in (tmp_path / "2").rglob("*") if p.is_file())
    assert files1 == files2
    for rel in files1:
        assert (tmp_path / "1" / rel).read_bytes() == (tmp_path / "2" / rel).read_bytes(), rel


def test_seed_changes_output(tmp_path):
    a = make_synthetic_dataset(tmp_path / "a", FixtureSpec(), seed=1)
    b = make_synthetic_dataset(tmp_path / "b", FixtureSpec(), seed=2)
    assert {r["image_key"] for r in a.images} != {r["image_key"] for r in b.images}


def test_omit_archive_mimics_drive_listing(tmp_path):
    make_synthetic_dataset(tmp_path, FixtureSpec(omit_archives=("VL_양품_해치커버.zip",)), seed=7)
    names = {p.name for p in (tmp_path / "labels").glob("*.zip")}
    assert "VL_양품_해치커버.zip" not in names and len(names) == 39


def test_every_doc_is_marked_synthetic(tmp_path):
    make_synthetic_dataset(tmp_path, FixtureSpec(), seed=7)
    for path in (tmp_path / "labels").glob("*.zip"):
        with zipfile.ZipFile(path) as zf:
            for e in list_members(zf):
                data, _ = read_member(zf, e)
                assert "SYNTHETIC" in json.loads(data)["info"]["description"]


def test_latent_sessions(tmp_path):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(), seed=7)
    by_session = {}
    for r in led.images:
        by_session.setdefault(r["session_id"], []).append(r)
    assert len(by_session) == 24
    for rows in by_session.values():
        assert len({(r["ship_id"], r["token2"], r["part"], tuple(r["class_ids"])) for r in rows}) == 1


@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_each_fault_kind_is_injected_and_ledgered(tmp_path, kind):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(faults=((kind, 1),)), seed=9)
    entries = [f for f in led.faults if f["fault"] == kind]
    assert len(entries) == 1
    assert entries[0]["ref"] and entries[0]["scope"] in ("image", "doc", "archive")
    assert isinstance(entries[0]["expect"], list)


def test_fault_counts_and_distinct_targets(tmp_path):
    faults = (("poly_odd_length", 3), ("oob_beyond_tol", 2), ("date_invalid", 2))
    led = make_synthetic_dataset(tmp_path, FixtureSpec(faults=faults), seed=9)
    image_refs = [f["ref"] for f in led.faults if f["scope"] == "image"]
    assert len(image_refs) == 7 and len(set(image_refs)) == 7


def test_unknown_fault_kind_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_synthetic_dataset(tmp_path, FixtureSpec(faults=(("no_such_fault", 1),)), seed=1)


def test_image_archives(tmp_path):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(make_images=True), seed=7)
    found = {}
    for path in sorted((tmp_path / "images").glob("*.zip")):
        arc = parse_archive_name(path.name, load_archive_rules())
        assert arc.parsed and arc.kind == "image"
        with zipfile.ZipFile(path) as zf:
            for e in list_members(zf):
                data, _ = read_member(zf, e)
                found[e.name.rsplit("/", 1)[-1]] = Image.open(io.BytesIO(data)).size
    assert set(found) == {r["image_key"] for r in led.images}
    assert set(found.values()) == {(96, 43)}


def test_size_guard(tmp_path):
    with pytest.raises(FixtureTooLarge):
        make_synthetic_dataset(tmp_path, FixtureSpec(n_ships=2000), seed=1, max_bytes=1_000_000)

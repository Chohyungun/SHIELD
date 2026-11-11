"""라벨 단계 감사기 시험 — "감사가 찾은 (scope, ref, code) 집합 == fixture ledger"."""

import json
import zipfile

import pytest

from data.audit import (
    CODES,
    AuditConfig,
    check_polygon_annotation,
    list_image_keys,
    run_label_audit,
)
from data.fixtures import FAULT_KINDS, FixtureSpec, make_synthetic_dataset
from data.schema import AnnotationRecord

ALL_FAULTS = tuple((k, 1) for k in FAULT_KINDS)
DOC_CATEGORY_ERRORS = {"cat_name_mismatch", "cat_def_unknown_id"}


def _labels(root):
    return sorted((root / "labels").glob("*.zip"))


def _expected(ledger):
    out = set()
    for f in ledger.faults:
        out |= {(f["scope"], f["ref"], c) for c in f["expect"]}
        for a in f["also"]:
            out |= {(a["scope"], a["ref"], c) for c in a["expect"]}
    return out


def _actual(result):
    return {(i.scope, i.ref, i.code) for i in result.issues}


def _expected_quarantine(ledger):
    keys = set()
    for f in ledger.faults:
        if f["scope"] == "image" and any(CODES[c] == "E" for c in f["expect"]):
            keys.add(f["ref"])
        for a in f["also"]:
            if any(CODES[c] == "E" for c in a["expect"]):
                keys.add(a["ref"])
        if f["fault"] in DOC_CATEGORY_ERRORS:
            archive, member = f["ref"].split("::")
            keys |= {r["image_key"] for r in ledger.images
                     if r["decoy"] and r["archive"] == archive and r["member"] == member}
    return keys


@pytest.fixture(scope="module", params=["per_image", "per_class"])
def faulted(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    spec = FixtureSpec(doc_form=request.param, faults=ALL_FAULTS,
                       omit_archives=("VL_양품_해치커버.zip",))
    ledger = make_synthetic_dataset(root, spec, seed=21)
    return ledger, run_label_audit(_labels(root))


def test_clean_fixture_has_no_findings(tmp_path):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(), seed=4)
    res = run_label_audit(_labels(tmp_path))
    assert _actual(res) == set()
    assert {r.image_key for r in res.images} == {r["image_key"] for r in led.images}
    assert all(r.quarantine == "" for r in res.images)
    for r in res.images:
        cls = r.category_ids
        if cls == (101,):
            assert (r.task_det, r.task_cls, r.det_boxes) == (1, 1, ())
        elif cls in ((201,), (207,)):
            assert (r.task_det, r.task_cls, r.det_boxes) == (0, 1, ())
        else:
            assert r.task_det == 1 and len(r.det_boxes) == r.n_annotations


def test_findings_match_ledger_exactly(faulted):
    ledger, res = faulted
    assert _actual(res) == _expected(ledger)


def test_every_code_is_registered_with_its_severity(faulted):
    _, res = faulted
    for i in res.issues:
        assert CODES.get(i.code) == i.severity, i.code


def test_quarantine_matches_ledger(faulted):
    ledger, res = faulted
    quarantined = {r.image_key for r in res.images if r.quarantine}
    assert quarantined == _expected_quarantine(ledger)
    for r in res.images:
        if r.quarantine:
            assert r.task_det == 0 and r.task_cls == 0


def test_summary_has_no_file_names(faulted):
    ledger, res = faulted
    text = json.dumps(res.summary, ensure_ascii=False)
    for r in ledger.images:
        assert r["image_key"] not in text
        assert r["image_key"].split("_")[-1].removesuffix(".jpg") not in text
    assert "::" not in text


def test_summary_counts(faulted):
    _, res = faulted
    s = res.summary
    assert s["archives"]["missing"] == ["VL_양품_해치커버.zip"]
    assert s["archives"]["unparsed"] == ["TL_기타_자료.zip"]
    assert s["issues"]["A05.dup_file_name"] == {"severity": "E", "count": 1}
    assert s["a06_image_label"] == "unverified"
    assert 0 < s["parse_failure_rate"] < 1
    # 유효 클래스가 하나도 없는 이미지는 "none" 칸에 센다: 주석 없음 1 + id 가 모호해 주석을
    # 붙일 수 없는 dup_image_id 미끼 2.
    assert set(s["images"]["by_class"]) == {"none"} | {
        str(c) for c in (101, 201, 202, 203, 204, 205, 206, 207, 301, 302, 303)}
    assert s["images"]["by_class"]["none"] == 3


def test_doc_form_distribution(tmp_path):
    make_synthetic_dataset(tmp_path / "a", FixtureSpec(), seed=4)
    make_synthetic_dataset(tmp_path / "b", FixtureSpec(doc_form="per_class"), seed=4)
    a = run_label_audit(_labels(tmp_path / "a")).summary["docs"]["images_per_doc"]
    b = run_label_audit(_labels(tmp_path / "b")).summary["docs"]["images_per_doc"]
    assert set(a) == {"1"}
    assert any(int(k) > 1 for k in b)


def test_outputs_are_deterministic_and_refuse_overwrite(tmp_path):
    make_synthetic_dataset(tmp_path / "fx", FixtureSpec(faults=ALL_FAULTS), seed=8)
    r1 = run_label_audit(_labels(tmp_path / "fx"))
    r2 = run_label_audit(list(reversed(_labels(tmp_path / "fx"))))
    r1.write(tmp_path / "o1")
    r2.write(tmp_path / "o2")
    names = sorted(p.name for p in (tmp_path / "o1").iterdir())
    assert names == ["audit_detail.jsonl", "audit_images.csv", "audit_summary.json",
                     "audit_summary.md"]
    for n in names:
        assert (tmp_path / "o1" / n).read_bytes() == (tmp_path / "o2" / n).read_bytes(), n
    with pytest.raises(FileExistsError):
        r1.write(tmp_path / "o1")


def test_class_quarantine_rate_warning(tmp_path):
    spec = FixtureSpec(faults=(("oob_beyond_tol", 3),))
    make_synthetic_dataset(tmp_path, spec, seed=4)
    res = run_label_audit(_labels(tmp_path), config=AuditConfig(class_quarantine_rate_warn=0.0))
    assert res.summary["quarantine"]["classes_over_warn_rate"]


def test_image_listing_check(tmp_path):
    led = make_synthetic_dataset(tmp_path, FixtureSpec(make_images=True), seed=4)
    listing = list_image_keys(sorted((tmp_path / "images").glob("*.zip")))
    assert set(listing) == {r["image_key"] for r in led.images}
    res = run_label_audit(_labels(tmp_path), image_keys=listing)
    assert _actual(res) == set() and res.summary["a06_image_label"] == "checked"
    dropped = min(listing)
    partial = {k: v for k, v in listing.items() if k != dropped}
    partial["999_1_extra.jpg"] = ("TS_x.zip", "999_1_extra.jpg")
    res = run_label_audit(_labels(tmp_path), image_keys=partial)
    assert _actual(res) == {("image", dropped, "A06.label_without_image"),
                            ("image", "999_1_extra.jpg", "A06.image_without_label")}
    assert {r.image_key for r in res.images if r.quarantine} == {dropped}


def test_unreadable_archive(tmp_path):
    bad = tmp_path / "TL_양품_갑판.zip"
    bad.write_bytes(b"not a zip")
    res = run_label_audit([bad])
    assert ("archive", "TL_양품_갑판.zip", "A16.archive_unreadable") in _actual(res)


def test_macosx_members_are_skipped(tmp_path):
    from data.fixtures import write_zip

    path = tmp_path / "TL_양품_갑판.zip"
    write_zip(path, [("__MACOSX/._a.json", b"\0\1"), ("._b.json", b"\0")])
    res = run_label_audit([path])
    assert not [i for i in res.issues if i.severity in ("E", "W") and "MACOSX" in i.ref]
    assert res.summary["members"]["macosx_skipped"] == 2


# --------------------------------------------------------------------------- 경계값


def _ann(seg, bbox, area, cid=204):
    from data.schema import classify_bbox, classify_segmentation

    seg_form, seg_raw = classify_segmentation(seg)
    bbox_form, bbox_raw = classify_bbox(bbox)
    return AnnotationRecord("k", "d", 1, 1, cid, "int", seg_form, seg_raw, bbox_form, bbox_raw,
                            area, 0, "갑판", "불량품")


SQUARE = [10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0]


def _codes(ann, w=100, h=50):
    codes, box, _ = check_polygon_annotation(ann, w, h, AuditConfig())
    return set(codes), box


def test_square_is_clean():
    codes, box = _codes(_ann(SQUARE, [10, 10, 10, 10], 100.0))
    assert codes == set() and box == (10.0, 10.0, 10.0, 10.0)


@pytest.mark.parametrize("dx,flag", [(1.0, False), (1.01, True)])
def test_bbox_envelope_tolerance(dx, flag):
    codes, _ = _codes(_ann(SQUARE, [10 + dx, 10, 10, 10], 100.0))
    assert ("A09.bbox_env_mismatch" in codes) is flag


@pytest.mark.parametrize("area,flag", [(101.0, False), (101.01, True)])
def test_area_tolerance(area, flag):
    codes, _ = _codes(_ann(SQUARE, [10, 10, 10, 10], area))
    assert ("A09.area_mismatch" in codes) is flag


@pytest.mark.parametrize("x,code", [(102.0, "A09.oob_clipped"), (102.01, "A09.oob")])
def test_oob_tolerance(x, code):
    seg = [90.0, 10.0, x, 10.0, x, 20.0, 90.0, 20.0]
    codes, box = _codes(_ann(seg, [90, 10, x - 90, 10], (x - 90) * 10))
    assert codes == {code}
    if code == "A09.oob_clipped":
        assert box == (90.0, 10.0, 10.0, 10.0)
    else:
        assert box is None


def test_closed_polygon_duplicate_point_is_removed():
    codes, box = _codes(_ann(SQUARE + SQUARE[:2], [10, 10, 10, 10], 100.0))
    assert codes == {"A09.poly_closed_duplicate"} and box == (10.0, 10.0, 10.0, 10.0)


def test_zero_area_polygon_falls_back_to_bbox():
    codes, box = _codes(_ann([10.0, 10.0, 20.0, 10.0, 30.0, 10.0], [10, 10, 20, 0.5], 0.0))
    assert codes == {"A09.poly_zero_area", "A03.polygon_class_bbox_only"}
    assert box == (10.0, 10.0, 20.0, 0.5)


def test_nested_polygons_union_envelope():
    seg = [SQUARE, [30.0, 30.0, 40.0, 30.0, 40.0, 40.0]]
    codes, box = _codes(_ann(seg, [10, 10, 30, 30], 150.0))
    assert codes == set() and box == (10.0, 10.0, 30.0, 30.0)


def test_nonpositive_bbox_without_polygon():
    codes, box = _codes(_ann([], [10, 10, 0, 5], None))
    assert codes == {"A09.bbox_nonpositive", "A03.polygon_class_no_geometry"} and box is None


def test_list_image_keys_reads_central_directory_only(tmp_path):
    from data.fixtures import write_zip

    path = tmp_path / "TS_양품_갑판.zip"
    write_zip(path, [("a/101_1_x.jpg", b"jpeg"), ("a/", b""), ("note.txt", b"x")])
    assert list_image_keys([path]) == {"101_1_x.jpg": ("TS_양품_갑판.zip", "a/101_1_x.jpg")}
    with zipfile.ZipFile(path) as zf:
        assert len(zf.infolist()) == 3


def test_member_layout_counts_in_summary(tmp_path):
    make_synthetic_dataset(tmp_path, FixtureSpec(member_layout="rooted"), seed=4)
    res = run_label_audit(_labels(tmp_path))
    assert _actual(res) == set()
    m = res.summary["members"]
    assert m["leading_slash"] == m["json"] > 0
    assert m["depth"] == {"0": m["json"]}


def test_filename_extension_counts(tmp_path):
    make_synthetic_dataset(tmp_path, FixtureSpec(), seed=4)
    res = run_label_audit(_labels(tmp_path))
    n = res.summary["images"]["records"]
    assert res.summary["filenames"]["extension"] == {".jpg": n}


def test_images_csv_roundtrip(tmp_path):
    from data.audit import read_images_csv

    make_synthetic_dataset(tmp_path / "fx", FixtureSpec(faults=ALL_FAULTS), seed=8)
    res = run_label_audit(_labels(tmp_path / "fx"))
    res.write(tmp_path / "o")
    assert read_images_csv(tmp_path / "o" / "audit_images.csv") == res.images

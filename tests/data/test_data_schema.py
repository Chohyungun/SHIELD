"""라벨 파서 시험 — 공개 스키마 꼴의 합성 문서(실데이터 0)."""

import json
import unicodedata
from datetime import datetime

import pytest

from data.schema import parse_filename, parse_label_doc

UUID = "0f8e5a52-1c3b-4d6e-9a7b-2c4d6e8f0a1b"


def _doc(**over):
    doc = {
        "info": {
            "name": "SYNTHETIC",
            "description": "SYNTHETIC fixture - not AI Hub data",
            "version": "1.0",
            "contributor": "test",
            "date_created": "2000-01-01",
        },
        "images": [
            {
                "id": 1,
                "file_name": f"303_7_{UUID}.jpg",
                "width": 96,
                "height": 43,
                "license": 1,
                "date_captured": "2000-01-02 03:04:05",
            }
        ],
        "licenses": [{"id": 1, "name": "CC BY-NC", "url": "http://example.invalid/"}],
        "categories": [{"supercategory": "선박도장", "id": 303, "name": "도막떨어짐"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 303,
                "attributes": {"part": "선실", "quality": "불량품"},
                "iscrowd": 0,
                "area": 50.0,
                "segmentation": [10.0, 10.0, 20.0, 10.0, 20.0, 15.0],
                "bbox": [10.0, 10.0, 10.0, 5.0],
            }
        ],
    }
    doc.update(over)
    return doc


def _parse(doc, raw=None):
    if raw is None:
        raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
    return parse_label_doc(raw, archive="TL_도막 손상_도막떨어짐.zip", member="a.json",
                           official_split="Training")


def _codes(parsed, severities=("E", "W")):
    return sorted({i.code for i in parsed.issues if i.severity in severities})


def test_public_sample_shape_parses_clean():
    p = _parse(_doc())
    assert _codes(p, ("E", "W", "N")) == []
    (img,) = p.images
    assert img.image_key == f"303_7_{UUID}.jpg"
    assert (img.width, img.height, img.image_id_local) == (96, 43, 1)
    assert img.captured_at == datetime(2000, 1, 2, 3, 4, 5)
    assert img.doc_ref == "TL_도막 손상_도막떨어짐.zip::a.json"
    (ann,) = p.annotations
    assert ann.image_key == img.image_key
    assert ann.category_id == 303 and ann.category_id_raw_type == "int"
    assert ann.seg_form == "flat"
    assert ann.seg_raw == ((10.0, 10.0, 20.0, 10.0, 20.0, 15.0),)
    assert ann.bbox_form == "ok" and ann.bbox_raw == (10.0, 10.0, 10.0, 5.0)
    assert (ann.part, ann.quality) == ("선실", "불량품")
    assert p.encoding == "utf-8" and len(p.member_sha256) == 64


def test_nested_segmentation():
    doc = _doc()
    doc["annotations"][0]["segmentation"] = [[1, 1, 5, 1, 5, 5], [7, 7, 9, 7, 9, 9]]
    (ann,) = _parse(doc).annotations
    assert ann.seg_form == "nested" and len(ann.seg_raw) == 2


@pytest.mark.parametrize(
    "seg,form",
    [([], "empty"), ({"counts": "abc", "size": [43, 96]}, "rle"), ([1, "x", 3], "invalid"),
     ([[1, 2, 3], []], "invalid")],
)
def test_segmentation_forms(seg, form):
    doc = _doc()
    doc["annotations"][0]["segmentation"] = seg
    assert _parse(doc).annotations[0].seg_form == form


def test_absent_geometry():
    doc = _doc()
    del doc["annotations"][0]["segmentation"]
    doc["annotations"][0]["bbox"] = []
    (ann,) = _parse(doc).annotations
    assert (ann.seg_form, ann.bbox_form) == ("absent", "empty")


def test_category_id_digit_string_is_accepted_and_counted():
    doc = _doc()
    doc["annotations"][0]["category_id"] = "303"
    p = _parse(doc)
    assert p.annotations[0].category_id == 303
    assert p.annotations[0].category_id_raw_type == "str"
    assert _codes(p, ("N",)) == ["A01.category_id_str"]


def test_category_id_garbage_is_image_error():
    doc = _doc()
    doc["annotations"][0]["category_id"] = "도막"
    p = _parse(doc)
    assert p.annotations[0].category_id is None
    (issue,) = [i for i in p.issues if i.code == "A01.ann_field"]
    assert issue.severity == "E" and issue.scope == "image" and issue.ref == p.images[0].image_key


def test_unknown_fields_are_kept_as_paths():
    doc = _doc(extra=1)
    doc["images"][0]["camera"] = "x"
    doc["annotations"][0]["attributes"]["light"] = "dim"
    p = _parse(doc)
    assert p.unknown_fields == ("annotations[].attributes.light", "extra", "images[].camera")
    assert "A01.unknown_field" in _codes(p, ("N",))


def test_json_decode_error_is_doc_error():
    p = _parse(None, raw=b"{not json")
    assert p.images == () and _codes(p) == ["A01.json_decode"]
    assert p.issues[0].scope == "doc"


def test_non_object_root():
    assert _codes(_parse(None, raw=b"[1, 2]")) == ["A01.not_object"]


def test_bom_is_accepted_without_issue():
    raw = b"\xef\xbb\xbf" + json.dumps(_doc(), ensure_ascii=False).encode("utf-8")
    p = _parse(None, raw=raw)
    assert p.encoding == "utf-8-sig" and _codes(p) == []


def test_cp949_json_falls_back_with_warning():
    raw = json.dumps(_doc(), ensure_ascii=False).encode("cp949")
    p = _parse(None, raw=raw)
    assert p.encoding == "cp949" and _codes(p) == ["A01.encoding_fallback"]
    assert p.annotations[0].part == "선실"


def test_missing_required_top_level_key():
    doc = _doc()
    del doc["annotations"]
    p = _parse(doc)
    assert "A01.missing_key" in _codes(p)
    assert p.annotations == ()


def test_missing_meta_key_is_warning():
    doc = _doc()
    del doc["licenses"]
    p = _parse(doc)
    assert _codes(p) == ["A01.missing_meta_key"]
    assert p.licenses == ()


def test_image_without_width_is_kept_with_image_error():
    doc = _doc()
    del doc["images"][0]["width"]
    p = _parse(doc)
    (img,) = p.images
    assert img.width is None
    (issue,) = [i for i in p.issues if i.code == "A01.image_field"]
    assert issue.scope == "image" and issue.ref == img.image_key


def test_bool_is_not_an_int():
    doc = _doc()
    doc["images"][0]["height"] = True
    assert _parse(doc).images[0].height is None


def test_image_without_file_name_is_dropped_with_doc_error():
    doc = _doc()
    del doc["images"][0]["file_name"]
    p = _parse(doc)
    assert p.images == ()
    assert [i.scope for i in p.issues if i.code == "A01.image_field"] == ["doc"]


def test_orphan_annotation():
    doc = _doc()
    doc["annotations"].append(dict(doc["annotations"][0], id=2, image_id=99))
    p = _parse(doc)
    assert len(p.annotations) == 1 and len(p.orphan_annotations) == 1
    assert "A04.orphan_annotation" in _codes(p)


def test_annotation_without_image_id_is_orphan():
    doc = _doc()
    del doc["annotations"][0]["image_id"]
    p = _parse(doc)
    assert p.annotations == () and len(p.orphan_annotations) == 1
    assert "A01.ann_field" in _codes(p)


def test_duplicate_image_id_in_doc():
    doc = _doc()
    second = dict(doc["images"][0], file_name=f"303_7_{UUID[:-1]}c.jpg")
    doc["images"].append(second)
    p = _parse(doc)
    assert "A04.dup_image_id" in _codes(p)
    # 어느 이미지의 주석인지 모호하므로 붙이지 않는다.
    assert p.annotations == () and len(p.orphan_annotations) == 1
    assert {i.ref for i in p.issues if i.code == "A04.dup_image_id"} == {p.doc_ref}


def test_per_class_coco_doc_with_many_images():
    doc = _doc()
    doc["images"] = [
        dict(doc["images"][0], id=k, file_name=f"303_7_{UUID[:-1]}{k}.jpg") for k in (1, 2, 3)
    ]
    doc["annotations"] = [
        dict(doc["annotations"][0], id=10 + k, image_id=k) for k in (3, 1, 2, 3)
    ]
    p = _parse(doc)
    assert len(p.images) == 3 and len(p.annotations) == 4
    by_key = {}
    for a in p.annotations:
        by_key.setdefault(a.image_key, []).append(a.ann_id_local)
    assert by_key[f"303_7_{UUID[:-1]}3.jpg"] == [13, 13]
    assert _codes(p) == []


def test_image_key_is_nfc():
    doc = _doc()
    doc["images"][0]["file_name"] = unicodedata.normalize("NFD", "가_1_x.jpg")
    assert _parse(doc).images[0].image_key == "가_1_x.jpg"


def test_invalid_date_is_none_without_parser_issue():
    doc = _doc()
    doc["images"][0]["date_captured"] = "2000/01/02 03:04:05"
    p = _parse(doc)
    assert p.images[0].captured_at is None and _codes(p) == []


def test_parse_filename():
    f = parse_filename(f"303_12_{UUID}.jpg")
    assert (f.prefix, f.token2, f.uuid, f.ok) == ("303", "12", UUID, True)
    bad = parse_filename("bad-name.jpg")
    assert not bad.ok and bad.prefix is None
    # 실데이터(1024e 감사): 확장자가 대문자 .JPG 인 파일이 42 % — 같은 패턴으로 본다.
    upper = parse_filename(f"101_13_{UUID}.JPG")
    assert upper.ok and (upper.prefix, upper.token2) == ("101", "13")

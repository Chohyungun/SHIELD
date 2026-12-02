"""data/class_map_v0.yaml의 클래스 매핑을 확인한다."""

import pytest

from data.class_map import CLASS_MAP_PATH, CLASS_MAP_VERSION, load_class_map

# 계약 필드의 정규 JSON SHA-256이다. 계약을 바꿀 때 새 버전과 승인이 필요하다.
PINNED_DIGEST = "b66b66b90b9421eace22ad0cd36831fcb78fd1462d483dd040a595a7b7f0a6d4"

PUBLIC_SCHEMA_NAMES = {
    101: "정상",
    201: "워터스포팅",
    202: "흐름",
    203: "도막분리",
    204: "핀홀",
    205: "균열",
    206: "부풀음",
    207: "이물질포함",
    301: "용접손상",
    302: "스크래치",
    303: "도막떨어짐",
}


def test_version_is_canonical_string():
    cm = load_class_map()
    assert cm.version == CLASS_MAP_VERSION == "aihub71447-cmap-v0"
    assert cm.supercategory == "선박도장"


def test_eleven_classes_match_public_schema():
    cm = load_class_map()
    assert {c.aihub_id: c.name_ko for c in cm.classes} == PUBLIC_SCHEMA_NAMES


def test_det_index_follows_ascending_aihub_id():
    cm = load_class_map()
    assert cm.detection_ids == (202, 203, 204, 205, 206, 301, 302, 303)
    assert [cm.by_id[i].det_index for i in cm.detection_ids] == list(range(8))


def test_image_level_roles():
    cm = load_class_map()
    assert cm.background_id == 101
    assert cm.classification_ids == (201, 207)
    for cid in (101, 201, 207):
        assert cm.by_id[cid].label_kind == "image"
        assert cm.by_id[cid].det_index is None


def test_digest_pinned():
    assert load_class_map().digest() == PINNED_DIGEST


def _rewrite(tmp_path, old, new):
    text = CLASS_MAP_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "cmap.yaml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


def test_digest_ignores_display_fields(tmp_path):
    path = _rewrite(tmp_path, "name_en: pinhole", "name_en: pin_hole_display")
    assert load_class_map(path).digest() == PINNED_DIGEST


def test_digest_changes_with_contract_fields(tmp_path):
    path = _rewrite(tmp_path, "name_ko: 핀홀", "name_ko: 핀 홀")
    assert load_class_map(path).digest() != PINNED_DIGEST


@pytest.mark.parametrize(
    "old,new",
    [
        ("class_map_version: aihub71447-cmap-v0", "class_map_version: 0"),
        ("aihub_id: 204,", "aihub_id: 203,"),
        ("det_index: 2,", "det_index: 5,"),
        ("det_index: null, name_en: water_spotting", "det_index: 9, name_en: water_spotting"),
        ("label_kind: polygon, det_index: 0,", "label_kind: box, det_index: 0,"),
    ],
)
def test_loader_rejects_broken_maps(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_class_map(_rewrite(tmp_path, old, new))

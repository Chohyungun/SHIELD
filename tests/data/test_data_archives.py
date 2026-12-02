"""학습 라벨 ZIP 20개와 검증 라벨 ZIP 19개의 이름을 검사한다."""

import unicodedata

from data.archives import expected_inventory, inventory_diff, load_archive_rules, parse_archive_name

OBSERVED_TRAIN_LABEL_ZIPS = [
    "TL_양품_해치커버.zip",
    "TL_양품_파이프.zip",
    "TL_양품_탱크.zip",
    "TL_양품_외판.zip",
    "TL_양품_엔진커버.zip",
    "TL_양품_선실.zip",
    "TL_양품_선수.zip",
    "TL_양품_선미.zip",
    "TL_양품_기관실.zip",
    "TL_양품_갑판.zip",
    "TL_도장 불량_흐름.zip",
    "TL_도장 불량_핀홀.zip",
    "TL_도장 불량_이물질포함.zip",
    "TL_도장 불량_워터스포팅.zip",
    "TL_도장 불량_부풀음.zip",
    "TL_도장 불량_도막분리.zip",
    "TL_도장 불량_균열.zip",
    "TL_도막 손상_용접손상.zip",
    "TL_도막 손상_스크래치.zip",
    "TL_도막 손상_도막떨어짐.zip",
]
OBSERVED_VAL_LABEL_ZIPS = [
    "VL_양품_파이프.zip",
    "VL_양품_탱크.zip",
    "VL_양품_외판.zip",
    "VL_양품_엔진커버.zip",
    "VL_양품_선실.zip",
    "VL_양품_선수.zip",
    "VL_양품_선미.zip",
    "VL_양품_기관실.zip",
    "VL_양품_갑판.zip",
    "VL_도장 불량_흐름.zip",
    "VL_도장 불량_핀홀.zip",
    "VL_도장 불량_이물질포함.zip",
    "VL_도장 불량_부풀음.zip",
    "VL_도장 불량_도막분리.zip",
    "VL_도장 불량_균열.zip",
    "VL_도막 손상_용접손상.zip",
    "VL_도막 손상_스크래치.zip",
    "VL_도막 손상_도막떨어짐.zip",
    "VL_도장 불량_워터스포팅.zip",
]


def test_observed_label_names_parse():
    rules = load_archive_rules()
    for name in OBSERVED_TRAIN_LABEL_ZIPS + OBSERVED_VAL_LABEL_ZIPS:
        a = parse_archive_name(name, rules)
        assert a.parsed, name
        assert a.kind == "label"
        assert a.official_split == ("Training" if name.startswith("TL_") else "Validation")


def test_expected_class_and_part():
    rules = load_archive_rules()
    pinhole = parse_archive_name("TL_도장 불량_핀홀.zip", rules)
    assert (pinhole.expected_class, pinhole.expected_part) == (204, None)
    peeling = parse_archive_name("VL_도막 손상_도막떨어짐.zip", rules)
    assert peeling.expected_class == 303
    deck = parse_archive_name("VL_양품_갑판.zip", rules)
    assert (deck.expected_class, deck.expected_part) == (101, "갑판")


def test_observed_inventory_is_missing_validation_hatch_cover():
    rules = load_archive_rules()
    assert len(expected_inventory(rules, "label")) == 40
    missing, unexpected, unparsed = inventory_diff(
        OBSERVED_TRAIN_LABEL_ZIPS + OBSERVED_VAL_LABEL_ZIPS, rules, "label"
    )
    assert missing == ["VL_양품_해치커버.zip"]
    assert unexpected == [] and unparsed == []


def test_underscore_form_is_not_guessed():
    # AI Hub tar 안 경로의 밑줄 꼴은 Drive 이름과 다르다 — 치환으로 식별하지 않는다.
    a = parse_archive_name("TL_도장_불량_핀홀.zip", load_archive_rules())
    assert not a.parsed
    assert a.official_split == "unknown" and a.expected_class is None


def test_nfd_archive_name_is_normalized():
    nfd = unicodedata.normalize("NFD", "TL_도장 불량_핀홀.zip")
    a = parse_archive_name(nfd, load_archive_rules())
    assert a.parsed and a.was_nfd
    assert a.name == unicodedata.normalize("NFC", nfd)
    assert a.expected_class == 204


def test_image_archive_prefix():
    a = parse_archive_name("TS_도막 손상_도막떨어짐.zip", load_archive_rules())
    assert a.parsed and a.kind == "image" and a.official_split == "Training"
    assert a.expected_class == 303


def test_unknown_subcategory_is_unparsed():
    rules = load_archive_rules()
    assert not parse_archive_name("TL_도장 불량_기타.zip", rules).parsed
    assert not parse_archive_name("TL_양품_조타실.zip", rules).parsed


def test_path_prefix_is_ignored():
    a = parse_archive_name("/content/drive/x/TL_양품_갑판.zip", load_archive_rules())
    assert a.parsed and a.name == "TL_양품_갑판.zip"

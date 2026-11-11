"""AI Hub 71447 라벨 JSON(MS COCO 준용) 파서.

문서 꼴을 가정하지 않는다: 이미지당 JSON(images 1개)과 클래스당 COCO(images 여러 개)를 같은
경로로 읽는다. 파서는 문서 하나 안에서 판정할 수 있는 구조 문제(A01 · A04 일부)만 기록하고,
클래스 맵 · 좌표 · 속성 같은 의미 검사는 data.audit 가 한다. 문제는 예외가 아니라 ParseIssue 로
남긴다 — 문서 하나 때문에 전체 감사가 멈추지 않게.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# 확장자는 대소문자를 가리지 않는다(실데이터 42 % 가 .JPG — 1024e 감사).
FNAME_RE = re.compile(r"^(\d{3})_(\d+)_([0-9a-f-]{36})\.(?i:jpg)$")

REQUIRED_TOP = ("annotations", "categories", "images")
META_TOP = ("info", "licenses")
KNOWN_FIELDS = {
    "": set(REQUIRED_TOP) | set(META_TOP),
    "info": {"name", "url", "description", "version", "contributor", "date_created"},
    "images[]": {"id", "width", "height", "file_name", "license", "date_captured"},
    "licenses[]": {"id", "name", "url"},
    "categories[]": {"supercategory", "id", "name"},
    "annotations[]": {"id", "image_id", "category_id", "segmentation", "bbox", "area",
                      "iscrowd", "attributes"},
    "annotations[].attributes": {"part", "quality"},
}


@dataclass(frozen=True)
class ParseIssue:
    code: str  # 예: "A01.json_decode" — 앞 세 글자가 검사 ID
    severity: str  # E | W | N
    scope: str  # doc | image
    ref: str  # doc_ref 또는 image_key
    detail: str = ""

    @property
    def check(self) -> str:
        return self.code.split(".", 1)[0]


@dataclass(frozen=True)
class FilenameParts:
    prefix: str | None
    token2: str | None
    uuid: str | None
    ok: bool


@dataclass(frozen=True)
class ImageRecord:
    image_key: str
    doc_ref: str
    archive: str
    member: str
    official_split: str
    image_id_local: int
    width: int | None
    height: int | None
    license: int | None
    date_captured: str | None
    captured_at: datetime | None
    fname: FilenameParts


@dataclass(frozen=True)
class AnnotationRecord:
    image_key: str | None  # 고아 · 모호한 주석은 None
    doc_ref: str
    ann_id_local: int | None
    image_id_local: int | None
    category_id: int | None
    category_id_raw_type: str  # int | str | missing | other
    seg_form: str  # flat | nested | empty | absent | rle | invalid
    seg_raw: tuple[tuple[float, ...], ...] | None
    bbox_form: str  # ok | empty | absent | invalid
    bbox_raw: tuple[float, ...] | None
    area: float | None
    iscrowd: int | None
    part: str | None
    quality: str | None


@dataclass(frozen=True)
class CategoryDef:
    id: int | None
    id_raw_type: str
    name: str | None
    supercategory: str | None


@dataclass(frozen=True)
class ParsedDoc:
    doc_ref: str
    archive: str
    member: str
    official_split: str
    member_sha256: str
    n_bytes: int
    encoding: str | None
    info: dict | None
    images: tuple[ImageRecord, ...]
    annotations: tuple[AnnotationRecord, ...]
    orphan_annotations: tuple[AnnotationRecord, ...]
    ambiguous_image_ids: tuple[int, ...]
    categories: tuple[CategoryDef, ...]
    licenses: tuple[tuple[int | None, str | None, str | None], ...]
    unknown_fields: tuple[str, ...]
    issues: tuple[ParseIssue, ...]


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def parse_filename(name: str) -> FilenameParts:
    m = FNAME_RE.match(name)
    if not m:
        return FilenameParts(None, None, None, False)
    return FilenameParts(m.group(1), m.group(2), m.group(3), True)


def parse_captured_at(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, TIME_FORMAT)
    except ValueError:
        return None


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_int(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _as_str(v) -> str | None:
    return nfc(v) if isinstance(v, str) and v else None


def _category_id(v) -> tuple[int | None, str]:
    if v is None:
        return None, "missing"
    as_int = _as_int(v)
    if as_int is not None:
        return as_int, "int"
    if isinstance(v, str) and v.isascii() and v.isdigit():
        return int(v), "str"
    return None, "other"


def _numbers(seq) -> tuple[float, ...] | None:
    if not all(_is_number(x) for x in seq):
        return None
    return tuple(float(x) for x in seq)


def classify_segmentation(seg) -> tuple[str, tuple[tuple[float, ...], ...] | None]:
    if seg is None:
        return "absent", None
    if isinstance(seg, dict):
        return "rle", None
    if not isinstance(seg, list):
        return "invalid", None
    if not seg:
        return "empty", ()
    if all(isinstance(x, list) for x in seg):
        polys = tuple(_numbers(x) for x in seg)
        if any(p is None or not p for p in polys):
            return "invalid", None
        return "nested", polys
    flat = _numbers(seg)
    if flat is None:
        return "invalid", None
    return "flat", (flat,)


def classify_bbox(bbox) -> tuple[str, tuple[float, ...] | None]:
    if bbox is None:
        return "absent", None
    if isinstance(bbox, list) and not bbox:
        return "empty", None
    if isinstance(bbox, list) and len(bbox) == 4:
        nums = _numbers(bbox)
        if nums is not None and all(math.isfinite(x) for x in nums):
            return "ok", nums
    return "invalid", None


def _decode(raw: bytes) -> tuple[str | None, str | None]:
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            return None, None
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return None, None


def _unknown(obj: dict, level: str, sink: set[str]) -> None:
    for key in obj:
        if key not in KNOWN_FIELDS[level]:
            sink.add(f"{level}.{key}" if level else key)


def parse_label_doc(raw: bytes, *, archive: str, member: str, official_split: str) -> ParsedDoc:
    doc_ref = f"{archive}::{member}"
    issues: list[ParseIssue] = []
    unknown: set[str] = set()

    def doc_issue(code, severity, detail=""):
        issues.append(ParseIssue(code, severity, "doc", doc_ref, detail))

    def result(encoding=None, info=None, images=(), anns=(), orphans=(), ambiguous=(),
               cats=(), lics=()):
        return ParsedDoc(
            doc_ref=doc_ref, archive=archive, member=member, official_split=official_split,
            member_sha256=hashlib.sha256(raw).hexdigest(), n_bytes=len(raw), encoding=encoding,
            info=info, images=tuple(images), annotations=tuple(anns),
            orphan_annotations=tuple(orphans), ambiguous_image_ids=tuple(ambiguous),
            categories=tuple(cats), licenses=tuple(lics), unknown_fields=tuple(sorted(unknown)),
            issues=tuple(issues),
        )

    text, encoding = _decode(raw)
    if text is None:
        doc_issue("A01.json_decode", "E", "undecodable bytes")
        return result()
    if encoding == "cp949":
        doc_issue("A01.encoding_fallback", "W", "cp949")
    try:
        root = json.loads(text)
    except json.JSONDecodeError as exc:
        doc_issue("A01.json_decode", "E", f"line {exc.lineno} col {exc.colno}")
        return result(encoding)
    if not isinstance(root, dict):
        doc_issue("A01.not_object", "E", type(root).__name__)
        return result(encoding)

    _unknown(root, "", unknown)
    missing = [k for k in REQUIRED_TOP if not isinstance(root.get(k), list)]
    for key in missing:
        doc_issue("A01.missing_key", "E", key)
    for key in META_TOP:
        if key not in root:
            doc_issue("A01.missing_meta_key", "W", key)
    if missing:
        return result(encoding)

    info = root.get("info") if isinstance(root.get("info"), dict) else None
    if info is not None:
        _unknown(info, "info", unknown)

    licenses = []
    for lic in root.get("licenses") or []:
        if isinstance(lic, dict):
            _unknown(lic, "licenses[]", unknown)
            licenses.append((_as_int(lic.get("id")), _as_str(lic.get("name")),
                             _as_str(lic.get("url"))))

    categories = []
    for cat in root["categories"]:
        if isinstance(cat, dict):
            _unknown(cat, "categories[]", unknown)
            cid, cid_type = _category_id(cat.get("id"))
            categories.append(CategoryDef(cid, cid_type, _as_str(cat.get("name")),
                                          _as_str(cat.get("supercategory"))))

    images: list[ImageRecord] = []
    for idx, img in enumerate(root["images"]):
        if not isinstance(img, dict):
            doc_issue("A01.image_field", "E", f"images[{idx}] not an object")
            continue
        _unknown(img, "images[]", unknown)
        image_id = _as_int(img.get("id"))
        file_name = _as_str(img.get("file_name"))
        if image_id is None or image_id < 0 or file_name is None:
            doc_issue("A01.image_field", "E", f"images[{idx}] id/file_name")
            continue
        width, height = _as_int(img.get("width")), _as_int(img.get("height"))
        width = width if width is not None and width >= 1 else None
        height = height if height is not None and height >= 1 else None
        if width is None or height is None:
            issues.append(ParseIssue("A01.image_field", "E", "image", file_name, "width/height"))
        date = img.get("date_captured") if isinstance(img.get("date_captured"), str) else None
        images.append(
            ImageRecord(
                image_key=file_name, doc_ref=doc_ref, archive=archive, member=member,
                official_split=official_split, image_id_local=image_id, width=width,
                height=height, license=_as_int(img.get("license")), date_captured=date,
                captured_at=parse_captured_at(date), fname=parse_filename(file_name),
            )
        )

    id_count: dict[int, int] = {}
    for img in images:
        id_count[img.image_id_local] = id_count.get(img.image_id_local, 0) + 1
    ambiguous = sorted(i for i, n in id_count.items() if n > 1)
    if ambiguous:
        doc_issue("A04.dup_image_id", "E", ",".join(map(str, ambiguous)))
    key_by_id = {img.image_id_local: img.image_key for img in images
                 if img.image_id_local not in ambiguous}

    anns: list[AnnotationRecord] = []
    orphans: list[AnnotationRecord] = []
    n_orphans = 0
    for idx, ann in enumerate(root["annotations"]):
        if not isinstance(ann, dict):
            doc_issue("A01.ann_field", "E", f"annotations[{idx}] not an object")
            continue
        _unknown(ann, "annotations[]", unknown)
        attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
        _unknown(attrs, "annotations[].attributes", unknown)
        image_id = _as_int(ann.get("image_id"))
        image_key = key_by_id.get(image_id) if image_id is not None else None
        cid, cid_type = _category_id(ann.get("category_id"))
        seg_form, seg_raw = classify_segmentation(ann.get("segmentation"))
        bbox_form, bbox_raw = classify_bbox(ann.get("bbox"))
        area = ann.get("area")
        record = AnnotationRecord(
            image_key=image_key, doc_ref=doc_ref, ann_id_local=_as_int(ann.get("id")),
            image_id_local=image_id, category_id=cid, category_id_raw_type=cid_type,
            seg_form=seg_form, seg_raw=seg_raw, bbox_form=bbox_form, bbox_raw=bbox_raw,
            area=float(area) if _is_number(area) else None, iscrowd=_as_int(ann.get("iscrowd")),
            part=_as_str(attrs.get("part")), quality=_as_str(attrs.get("quality")),
        )
        if image_id is None:
            doc_issue("A01.ann_field", "E", f"annotations[{idx}] image_id")
            orphans.append(record)
            continue
        if image_key is None:
            orphans.append(record)
            if image_id not in ambiguous:
                n_orphans += 1
            continue
        if cid is None:
            issues.append(ParseIssue("A01.ann_field", "E", "image", image_key, "category_id"))
        elif cid_type == "str":
            issues.append(ParseIssue("A01.category_id_str", "N", "image", image_key))
        anns.append(record)
    if n_orphans:
        doc_issue("A04.orphan_annotation", "E", str(n_orphans))
    if unknown:
        doc_issue("A01.unknown_field", "N", ",".join(sorted(unknown)))

    return result(encoding, info, images, anns, orphans, ambiguous, categories, licenses)

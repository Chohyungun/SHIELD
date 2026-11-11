"""클래스 매핑 계약 로더(data/class_map_v0.yaml).

학습 · 모바일 · 서버 모듈은 class_map_version 문자열과 digest() 로 같은 매핑을 쓰는지 확인한다.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

CLASS_MAP_PATH = Path(__file__).with_name("class_map_v0.yaml")
CLASS_MAP_VERSION = "aihub71447-cmap-v0"
LABEL_KINDS = ("image", "polygon")
BACKGROUND_GROUP = "양품"


@dataclass(frozen=True)
class ClassInfo:
    aihub_id: int
    name_ko: str
    group_ko: str
    label_kind: str
    det_index: int | None
    name_en: str

    @property
    def role(self) -> str:
        """detection(다각형 8종) · background(정상) · classification(이미지 단위 결함)."""
        if self.label_kind == "polygon":
            return "detection"
        return "background" if self.group_ko == BACKGROUND_GROUP else "classification"


@dataclass(frozen=True)
class ClassMap:
    version: str
    supercategory: str
    classes: tuple[ClassInfo, ...]

    @cached_property
    def by_id(self) -> dict[int, ClassInfo]:
        return {c.aihub_id: c for c in self.classes}

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(c.aihub_id for c in self.classes)

    @property
    def detection_ids(self) -> tuple[int, ...]:
        dets = [c for c in self.classes if c.role == "detection"]
        return tuple(c.aihub_id for c in sorted(dets, key=lambda c: c.det_index))

    @property
    def background_id(self) -> int:
        (bg,) = [c.aihub_id for c in self.classes if c.role == "background"]
        return bg

    @property
    def classification_ids(self) -> tuple[int, ...]:
        return tuple(c.aihub_id for c in self.classes if c.role == "classification")

    def contract_payload(self) -> dict:
        return {
            "class_map_version": self.version,
            "supercategory": self.supercategory,
            "classes": [
                {
                    "aihub_id": c.aihub_id,
                    "name_ko": c.name_ko,
                    "group_ko": c.group_ko,
                    "label_kind": c.label_kind,
                    "det_index": c.det_index,
                }
                for c in self.classes
            ],
        }

    def digest(self) -> str:
        canon = json.dumps(self.contract_payload(), ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _nfc(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"class map: {field} must be a non-empty string")
    return unicodedata.normalize("NFC", value)


def load_class_map(path: str | Path = CLASS_MAP_PATH) -> ClassMap:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("class map: root must be a mapping")  # noqa: TRY004
    version = raw.get("class_map_version")
    if not isinstance(version, str) or not version:
        raise ValueError("class map: class_map_version must be a string")
    classes = []
    for entry in raw.get("classes") or []:
        aid = entry.get("aihub_id")
        det = entry.get("det_index")
        kind = entry.get("label_kind")
        if not isinstance(aid, int) or isinstance(aid, bool):
            raise ValueError(f"class map: bad aihub_id {aid!r}")  # noqa: TRY004
        if kind not in LABEL_KINDS:
            raise ValueError(f"class map: bad label_kind {kind!r} for {aid}")
        if (kind == "image") != (det is None):
            raise ValueError(f"class map: det_index must be null exactly for image labels ({aid})")
        classes.append(
            ClassInfo(aid, _nfc(entry.get("name_ko"), "name_ko"),
                      _nfc(entry.get("group_ko"), "group_ko"), kind, det,
                      str(entry.get("name_en") or ""))
        )
    ids = [c.aihub_id for c in classes]
    if len(set(ids)) != len(ids) or ids != sorted(ids):
        raise ValueError("class map: aihub_id must be unique and ascending")
    dets = [c.det_index for c in classes if c.label_kind == "polygon"]
    if dets != list(range(len(dets))):
        raise ValueError("class map: det_index must be 0..n-1 in ascending aihub_id order")
    if sum(1 for c in classes if c.role == "background") != 1:
        raise ValueError("class map: exactly one background class required")
    return ClassMap(version, _nfc(raw.get("supercategory"), "supercategory"), tuple(classes))

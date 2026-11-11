"""클래스 맵 로더 — class_index(데이터 의 det_index) ↔ category_id(AI Hub id) ↔ 이름.

계약 소유는 A(공통 결정 X1: class_map_version 은 문자열, data/class_map_v0.yaml + digest).
서버는 소비만 한다. 위치 라벨이 없는 클래스(det_index 가 null) 는 검출 맵에서 뺀다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml


class ClassMapError(ValueError):
    pass


@dataclass(frozen=True)
class ClassEntry:
    class_index: int
    category_id: int
    name_ko: str
    name_en: str | None = None


@dataclass(frozen=True)
class ClassMap:
    version: str
    digest: str
    synthetic: bool
    by_index: dict[int, ClassEntry]
    source_path: str

    def name(self, class_index: int) -> str:
        entry = self.by_index.get(class_index)
        return entry.name_ko if entry else f"미등록 클래스 {class_index}"


def _pick(d: dict, *keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def load_class_map(path: Path) -> ClassMap:
    raw_bytes = Path(path).read_bytes()
    doc = yaml.safe_load(raw_bytes) or {}
    version = doc.get("class_map_version")
    if not isinstance(version, str) or not version:
        raise ClassMapError(f"{path}: class_map_version 은 비어 있지 않은 문자열이어야 한다(X1)")
    classes = doc.get("classes")
    if not isinstance(classes, list):
        raise ClassMapError(f"{path}: classes 목록이 없다")
    by_index: dict[int, ClassEntry] = {}
    seen_categories: set[int] = set()
    for item in classes:
        category_id = _pick(item, "aihub_id", "category_id")
        class_index = _pick(item, "det_index", "class_index")
        if not isinstance(category_id, int) or isinstance(category_id, bool):
            raise ClassMapError(f"{path}: aihub_id 가 정수가 아니다: {item!r}")
        if category_id in seen_categories:
            raise ClassMapError(f"{path}: aihub_id {category_id} 가 중복이다")
        seen_categories.add(category_id)
        if class_index is None:
            continue
        if not isinstance(class_index, int) or isinstance(class_index, bool) or class_index < 0:
            raise ClassMapError(f"{path}: det_index 가 0 이상 정수가 아니다: {item!r}")
        if class_index in by_index:
            raise ClassMapError(f"{path}: det_index {class_index} 가 중복이다")
        by_index[class_index] = ClassEntry(
            class_index=class_index,
            category_id=category_id,
            name_ko=str(item.get("name_ko") or category_id),
            name_en=item.get("name_en"),
        )
    return ClassMap(
        version=version,
        digest=hashlib.sha256(raw_bytes).hexdigest(),
        synthetic=bool(doc.get("synthetic", False)),
        by_index=dict(sorted(by_index.items())),
        source_path=str(path),
    )


class ClassMapRegistry:
    def __init__(self, maps: list[ClassMap]):
        self._maps: dict[str, ClassMap] = {}
        for m in maps:
            if m.version in self._maps and self._maps[m.version].digest != m.digest:
                raise ClassMapError(f"같은 판본 {m.version} 에 내용이 다른 맵이 둘 있다")
            self._maps[m.version] = m

    @classmethod
    def from_paths(cls, paths) -> ClassMapRegistry:
        return cls([load_class_map(p) for p in paths])

    def get(self, version: str) -> ClassMap | None:
        return self._maps.get(version)

    def versions(self) -> list[str]:
        return sorted(self._maps)

"""지식표(가능한 원인 · 조치 후보) 로더 — 출처 없는 항목이 하나라도 있으면 거부(fail-closed).

항목 하나에 출처 하나만 둔다. 권위가 다른 자료(IACS · ABS · IMO · 제조사 지침) 를 한 문장에
섞지 않으려는 규칙이다. 서버는 작성·검수를 마친 근거를 읽는다.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from server.canonical import canonical_json

KINDS = ("cause", "action")


class KnowledgeError(ValueError):
    pass


@dataclass(frozen=True)
class KnowledgeEntry:
    category_id: int
    kind: str
    text: str
    doc_id: str
    page: str
    section: str | None
    scope: str
    reviewed_by: str
    reviewed_at: str
    synthetic: bool

    @property
    def entry_id(self) -> str:
        fields = [self.category_id, self.kind, self.doc_id, self.page,
                  self.section, self.scope, self.text]
        return hashlib.sha256(canonical_json(fields)).hexdigest()

    def citation(self) -> str:
        sec = f" §{self.section}" if self.section else ""
        return (f"출처 {self.doc_id} p.{self.page}{sec} · 적용 범위 {self.scope} · "
                f"검수 {self.reviewed_by} {self.reviewed_at}")


@dataclass(frozen=True)
class Knowledge:
    version: str
    entries: tuple[KnowledgeEntry, ...]
    sha256: str
    path: str

    def find(self, category_id: int, kind: str) -> list[KnowledgeEntry]:
        return [e for e in self.entries if e.category_id == category_id and e.kind == kind]


def _text(v) -> str | None:
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def load_knowledge(path: Path) -> Knowledge:
    raw = Path(path).read_bytes()
    doc = yaml.safe_load(raw) or {}
    items = doc.get("entries")
    if not isinstance(items, list):
        raise KnowledgeError(f"{path}: entries 목록이 없다")
    out = []
    for i, e in enumerate(items):
        where = f"{path}: entries[{i}]"
        if not isinstance(e, dict):
            raise KnowledgeError(f"{where} 가 매핑이 아니다")
        cat = e.get("category_id")
        if not isinstance(cat, int) or isinstance(cat, bool):
            raise KnowledgeError(f"{where}.category_id 가 정수가 아니다")
        if e.get("kind") not in KINDS:
            raise KnowledgeError(f"{where}.kind 는 cause · action 중 하나여야 한다")
        src = e.get("source")
        if not isinstance(src, dict) or _text(src.get("doc_id")) is None \
                or _text(src.get("page")) is None:
            raise KnowledgeError(f"{where}: 출처(source.doc_id · page) 가 없다")
        vals = {}
        for k in ("text", "scope", "reviewed_by", "reviewed_at"):
            vals[k] = _text(e.get(k))
            if vals[k] is None:
                raise KnowledgeError(f"{where}.{k} 가 비어 있다")
        out.append(KnowledgeEntry(
            category_id=cat, kind=e["kind"], text=vals["text"], doc_id=_text(src["doc_id"]),
            page=_text(src["page"]), section=_text(src.get("section")), scope=vals["scope"],
            reviewed_by=vals["reviewed_by"], reviewed_at=vals["reviewed_at"],
            synthetic=bool(e.get("synthetic", False)),
        ))
    return Knowledge(version=str(doc.get("knowledge_version", "")), entries=tuple(out),
                     sha256=hashlib.sha256(raw).hexdigest(), path=str(path))

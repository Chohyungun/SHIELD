"""ZIP 파일 이름 규칙(configs/data/archives.yaml)과 기대 inventory."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "configs" / "data" / "archives.yaml"
UNKNOWN_SPLIT = "unknown"


@dataclass(frozen=True)
class ArchiveRules:
    naming_version: str
    patterns: tuple[re.Pattern, ...]
    prefixes: dict[str, dict[str, str]]
    normal_group: str
    normal_class: int
    parts: tuple[str, ...]
    defect_groups: dict[str, dict[str, int]]


@dataclass(frozen=True)
class ArchiveName:
    raw: str
    name: str
    was_nfd: bool
    parsed: bool
    prefix: str | None = None
    official_split: str = UNKNOWN_SPLIT
    kind: str = "unknown"
    group: str | None = None
    sub: str | None = None
    expected_class: int | None = None
    expected_part: str | None = None


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def load_archive_rules(path: str | Path = DEFAULT_RULES_PATH) -> ArchiveRules:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ArchiveRules(
        naming_version=str(raw["naming_version"]),
        patterns=tuple(re.compile(_nfc(p)) for p in raw["patterns"]),
        prefixes={k: dict(v) for k, v in raw["prefixes"].items()},
        normal_group=_nfc(raw["normal_group"]),
        normal_class=int(raw["normal_class"]),
        parts=tuple(_nfc(p) for p in raw["parts"]),
        defect_groups={
            _nfc(g): {_nfc(s): int(c) for s, c in subs.items()}
            for g, subs in raw["defect_groups"].items()
        },
    )


def parse_archive_name(path_or_name: str, rules: ArchiveRules) -> ArchiveName:
    raw = PurePosixPath(str(path_or_name).replace("\\", "/")).name
    name = _nfc(raw)
    base = {"raw": raw, "name": name, "was_nfd": raw != name}
    for pattern in rules.patterns:
        m = pattern.match(name)
        if not m:
            continue
        prefix, group, sub = m.group("prefix"), m.group("group"), m.group("sub")
        meta = rules.prefixes.get(prefix)
        if meta is None:
            continue
        if group == rules.normal_group:
            if sub not in rules.parts:
                continue
            cls, part = rules.normal_class, sub
        else:
            cls, part = rules.defect_groups.get(group, {}).get(sub), None
            if cls is None:
                continue
        return ArchiveName(**base, parsed=True, prefix=prefix,
                           official_split=meta["official_split"], kind=meta["kind"],
                           group=group, sub=sub, expected_class=cls, expected_part=part)
    return ArchiveName(**base, parsed=False)


def expected_inventory(rules: ArchiveRules, kind: str) -> list[str]:
    """kind(label | image) 의 기대 ZIP 이름 목록(NFC). 접두마다 양품 부위 + 결함 소분류."""
    names = []
    for prefix, meta in rules.prefixes.items():
        if meta["kind"] != kind:
            continue
        names += [f"{prefix}_{rules.normal_group}_{p}.zip" for p in rules.parts]
        for group, subs in rules.defect_groups.items():
            names += [f"{prefix}_{group}_{s}.zip" for s in subs]
    return sorted(names)


def inventory_diff(present: list[str], rules: ArchiveRules, kind: str):
    """(missing, unexpected, unparsed) — 모두 NFC 이름의 정렬 목록."""
    parsed = [parse_archive_name(p, rules) for p in present]
    unparsed = sorted(a.name for a in parsed if not a.parsed)
    have = {a.name for a in parsed if a.parsed and a.kind == kind}
    expected = set(expected_inventory(rules, kind))
    return sorted(expected - have), sorted(have - expected), unparsed

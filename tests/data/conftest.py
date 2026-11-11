"""모듈 시험 전용 도우미(루트 공용 conftest 아님)."""

import zipfile
from pathlib import Path

import pytest

from data.archives import load_archive_rules, parse_archive_name
from data.fixtures import make_audit_rows
from data.schema import parse_label_doc
from data.zipio import list_members, read_member


def parse_label_dir(labels_dir: Path):
    """labels_dir 의 모든 ZIP 에서 JSON 멤버를 읽어 ParsedDoc 목록을 돌려준다."""
    rules = load_archive_rules()
    docs = []
    for path in sorted(Path(labels_dir).glob("*.zip")):
        arc = parse_archive_name(path.name, rules)
        with zipfile.ZipFile(path) as zf:
            for entry in list_members(zf):
                if entry.is_dir or not entry.name.lower().endswith(".json"):
                    continue
                if entry.file_size == 0:
                    continue
                data, _ = read_member(zf, entry)
                docs.append(
                    parse_label_doc(data, archive=arc.name, member=entry.name,
                                    official_split=arc.official_split)
                )
    return docs


@pytest.fixture
def parse_labels():
    return parse_label_dir


@pytest.fixture
def rows_factory():
    return make_audit_rows

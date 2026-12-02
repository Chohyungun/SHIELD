from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from llm.approval import GateError, file_sha256
from llm.report6 import Entry, approved_entries
from llm.report6_kb_retrieval import measure, validation_observations
from llm.report6_kb_review import COLUMNS, INTERNAL_ONLY, approved_rows, convert


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def review_tables(tmp_path):
    blank = []
    for index, (label, kind) in enumerate([("302 긁힘", "원인"), ("302 긁힘", "조치"),
                                           ("303 도막떨어짐", "원인"), ("303 도막떨어짐", "조치")], 1):
        blank.append({"ID": f"L1-A{index:02}", "분류": label, "종류": kind,
                      "문장": f"합성 시험 문장 {index}", "적용 범위": f"합성 확인 범위 {label}",
                      "문헌": "SYN-KB", "PDF 쪽": str(index), "원문 링크": "https://example.invalid/synth",
                      "권리 메모": "synthetic fixture only", "권리 상태": "synthetic",
                      "범위 ID": "scope_n" if index <= 2 else "scope_z"})
    reviewed = [row | {"문장 O/X": "O", "SFT O/X": "X", "색인 O/X": "O", "비공개 APK O/X": "O",
                       "검수자": "SYNTHETIC TEST", "검수일": "2026-12-01"} for row in blank]
    template, complete = tmp_path / "blank.tsv", tmp_path / "complete.tsv"
    write_table(template, blank)
    write_table(complete, reviewed)
    return template, complete, blank, reviewed


@pytest.mark.parametrize(("field", "value", "error"), [
    ("검수자", "", "검수자가"),
    ("검수일", "2026-02-29", "YYYY-MM-DD"),
    ("검수일", "20261201", "YYYY-MM-DD"),
    ("비공개 APK O/X", "X", "없는 칸"),
    ("문장", "실수로 수정된 문장", "원본 후보"),
])
def test_reject_invalid_or_incomplete_table(review_tables, field, value, error):
    template, complete, _, reviewed = review_tables
    reviewed[0][field] = value
    write_table(complete, reviewed)
    with pytest.raises(GateError, match=error):
        approved_rows(template, file_sha256(template), complete)


def test_internal_review_note_is_enforced_even_if_row_says_yes(review_tables):
    template, complete, blank, reviewed = review_tables
    for rows in (blank, reviewed):
        rows[0]["권리 상태"] = INTERNAL_ONLY
    write_table(template, blank)
    write_table(complete, reviewed)
    with pytest.raises(GateError, match="내부 검수 전용"):
        approved_rows(template, file_sha256(template), complete)


def test_convert_server_startup_and_phone_loader(review_tables, tmp_path):
    root = Path(__file__).resolve().parents[2]
    server_source = root
    template, complete, _, _ = review_tables
    output = tmp_path / "release"
    convert(template, file_sha256(template), complete, server_source, output)
    rights = json.loads((output / "PERMISSIONS.json").read_bytes())
    e = json.loads((output / "SERVER_STARTUP.json").read_bytes())
    assert e["report6_enabled"] is True and e["rows"] == len(rights["entries"]) == 4
    assert e["knowledge_sha256"] == rights["knowledge_sha256"]
    assert len(approved_entries(output / "knowledge.yaml", rights, "phone")) == 4
    assert approved_entries(output / "knowledge.yaml", rights, "sft") == []
    assert len((output / "SHA256SUMS").read_text().splitlines()) == 3
    with pytest.raises(GateError, match="already exists"):
        convert(template, file_sha256(template), complete, server_source, output)


def test_fixed_grid_preserves_expected_slots_and_rejects_unknown_scope():
    entries = [Entry(category, kind, "SYN", "1", None, f"scope {category}", f"entry {category} {kind}",
                     f"scope_{category}") for category in (302, 303) for kind in ("cause", "action")]
    rows = []
    for category in ("302", "303"):
        summary = {category: {"maximum": 2, "cumulative": 3, "score": "0.8000", "size": {}, "position": {}}}
        rows.append({"messages": [{}, {"content": json.dumps({"observation": summary, "retrieved": []})}]})

    def embed(value):
        if value.startswith("Instruct:"):
            return (1., 0.) + (0.,) * 1022
        return (0.605, (1 - .605**2)**.5) + (0.,) * 1022

    result = measure(rows, entries, embed)
    assert result["min_cosine"] == .60 and result["scope_conditioned_positive_pass"] == 2
    assert result["negative_cases"] == {"scope_unknown": 2, "wrong_class_scope": 2}
    assert result["negative_false_returns"] == 0


def test_retrieval_reads_only_pinned_validation_rows(tmp_path):
    manifest = tmp_path / "DATASET.json"
    validation = tmp_path / "validation.jsonl"
    validation.write_text('{"qa_id":"synthetic"}\n')
    files = {"train.jsonl": "a" * 64, validation.name: file_sha256(validation)}
    manifest.write_text(json.dumps({"files": files}))
    assert validation_observations(manifest, file_sha256(manifest), 1) == (
        validation, [{"qa_id": "synthetic"}],
    )
    with pytest.raises(GateError, match="검증 행 수"):
        validation_observations(manifest, file_sha256(manifest), 2)
    manifest.write_text(json.dumps({"files": {**files, "sealed.jsonl": "b" * 64}}))
    with pytest.raises(GateError, match="승인 원장"):
        validation_observations(manifest, file_sha256(manifest), 1)

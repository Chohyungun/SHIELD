"""Convert a reviewed Report 6 TSV into a server and phone knowledge release."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from datetime import date
from pathlib import Path

import yaml

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import Entry, approved_entries
from llm.report6_corpus import staged_directory
from llm.report6_sft import check_file

COLUMNS = ("ID", "분류", "종류", "문장", "적용 범위", "문헌", "PDF 쪽", "인쇄 쪽", "절",
           "원문 링크", "근거 조각", "권리 메모", "권리 상태", "범위 ID", "문장 O/X", "SFT O/X",
           "색인 O/X", "비공개 APK O/X", "검수자", "검수일", "메모")
SOURCE_COLUMNS = COLUMNS[:14]
DECISION_COLUMNS = COLUMNS[14:20]
PURPOSE_COLUMNS = ("SFT O/X", "색인 O/X", "비공개 APK O/X")
CLASSES = {"302 긁힘": 302, "303 도막떨어짐": 303}
KINDS = {"원인": "cause", "조치": "action"}
REQUIRED = {(category, kind) for category in CLASSES.values() for kind in KINDS.values()}
INTERNAL_ONLY = "내부 검수 전용"
KNOWLEDGE_NAME = "knowledge.yaml"
PERMISSIONS_NAME = "PERMISSIONS.json"

SERVER_SMOKE = """
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event

repo, kb, state = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo))
from server.app import create_app
from server.config import default_config

config = replace(default_config(state_dir=state, ingest_token="synthetic-local-kb-startup-only"),
                 knowledge_path=kb, real_data_approved_root=state.parent,
                 report6_enabled=True, tailscale_ip="100.64.0.1",
                 public_base_url="http://100.64.0.1:8000")
app = create_app(config, report6_ready=Event(), report6_instance="kb-startup-fixture")

async def check():
    async with app.router.lifespan_context(app):
        loaded = app.state.services.knowledge
        assert {(entry.category_id, entry.kind) for entry in loaded.entries} == {
            (302, "cause"), (302, "action"), (303, "cause"), (303, "action")
        }
        return {"rows": len(loaded.entries), "knowledge_sha256": loaded.sha256,
                "entry_ids": sorted(entry.entry_id for entry in loaded.entries),
                "report6_enabled": app.state.services.config.report6_enabled,
                "mode": "in_process_lifespan_no_listener"}

print(json.dumps(asyncio.run(check())))
"""


def read_table(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise GateError("검수 TSV의 열 이름과 순서를 확인하세요")
        result = {}
        for n, source in enumerate(reader, 2):
            if None in source or any(value is None for value in source.values()):
                raise GateError(f"검수 TSV {n}행의 열 수가 맞지 않습니다")
            row = {key: unicodedata.normalize("NFC", value.strip()) for key, value in source.items()}
            key = row["ID"]
            if not re.fullmatch(r"L1-[KA][0-9]{2}", key) or key in result:
                raise GateError(f"검수 TSV {n}행의 ID가 비어 있거나 중복됩니다")
            result[key] = row
    if not result:
        raise GateError("검수 TSV가 비어 있습니다")
    return result


def candidate(row: dict) -> Entry:
    if (row["분류"] not in CLASSES or row["종류"] not in KINDS
            or not re.fullmatch(r"[1-9][0-9]*", row["PDF 쪽"])
            or not re.fullmatch(r"[a-z][a-z0-9_]+", row["범위 ID"])
            or not all(row[key] for key in ("문장", "적용 범위", "문헌", "권리 메모"))
            or not row["원문 링크"].startswith("https://")):
        raise GateError(f"{row['ID']}의 출처·쪽·용도 범위가 올바르지 않습니다")
    return Entry(CLASSES[row["분류"]], KINDS[row["종류"]], row["문헌"], row["PDF 쪽"],
                 row["절"] or None, row["적용 범위"], row["문장"], row["범위 ID"])


def decision(row: dict) -> dict:
    key = row["ID"]
    if not any(row[field] for field in DECISION_COLUMNS):
        return {"status": "pending"}
    if row["문장 O/X"] not in {"O", "X"}:
        raise GateError(f"{key} 문장 O/X가 필요합니다")
    reviewer, stamp = row["검수자"], row["검수일"]
    if not reviewer:
        raise GateError(f"{key} 검수자가 비어 있습니다")
    try:
        if date.fromisoformat(stamp).isoformat() != stamp:
            raise ValueError
    except ValueError:
        raise GateError(f"{key} 검수일은 유효한 YYYY-MM-DD여야 합니다") from None
    votes = [row[field] for field in PURPOSE_COLUMNS]
    review = row["문장 O/X"]
    if review == "O" and any(value not in {"O", "X"} for value in votes):
        raise GateError(f"{key} 승인 문장은 세 용도를 O/X로 입력해야 합니다")
    if review == "X" and any(value not in {"", "X"} for value in votes):
        raise GateError(f"{key} 문장 X에는 용도 O를 넣을 수 없습니다")
    if row["권리 상태"] == INTERNAL_ONLY and "O" in votes:
        raise GateError(f"{key} 내부 검수 전용 권리는 운영·학습·색인 승인을 허용하지 않습니다")
    return {"status": "reviewed", "review": review, "reviewed_by": reviewer, "reviewed_at": stamp,
            "sft": votes[0] == "O", "embedding": votes[1] == "O", "private_apk": votes[2] == "O"}


def approved_rows(template: Path, template_sha: str, completed: Path) -> tuple[list[dict], dict, dict]:
    check_file(template, template_sha)
    original, reviewed = read_table(template), read_table(completed)
    if set(original) != set(reviewed):
        raise GateError("검수 TSV와 원본의 후보 ID 목록이 다릅니다")
    entries, permissions, audit = [], {}, {}
    for key, blank in original.items():
        row = reviewed[key]
        if (any(blank[field] for field in (*DECISION_COLUMNS, "메모"))
                or any(row[field] != blank[field] for field in SOURCE_COLUMNS)):
            raise GateError(f"{key}의 원본 후보·출처·권리 칸이 수정됐습니다")
        entry = candidate(row)
        status = decision(row)
        audit[key] = {**status, "entry_id": entry.entry_id, "source_url": row["원문 링크"],
                      "source_chunks": row["근거 조각"], "rights_note": row["권리 메모"],
                      "rights_status": row["권리 상태"], "scope_id": entry.scope_id, "memo": row["메모"]}
        if status.get("review") != "O" or not (status["embedding"] and status["private_apk"]):
            continue
        if entry.entry_id in permissions:
            raise GateError(f"{key} 운영 항목 ID가 중복됩니다")
        entries.append({
            "category_id": entry.category_id, "kind": entry.kind, "text": entry.text, "scope": entry.scope,
            "source": {"doc_id": entry.doc_id, "page": entry.page, "section": entry.section},
            "reviewed_by": status["reviewed_by"], "reviewed_at": status["reviewed_at"], "synthetic": False,
        })
        permissions[entry.entry_id] = {**status, "scope_id": entry.scope_id,
                                       "rights_ref": row["권리 메모"] + " | " + row["원문 링크"]}
    missing = REQUIRED - {(item["category_id"], item["kind"]) for item in entries}
    if missing:
        labels = ", ".join(f"{category} {kind}" for category, kind in sorted(missing))
        raise GateError(f"색인·비공개 APK 모두 승인된 운영 항목이 없는 칸: {labels}")
    return entries, permissions, audit


def smoke_server(repo: Path, knowledge: Path) -> dict:
    repo = repo.resolve(strict=True)
    if not (repo / "server/serve_report6.py").is_file():
        raise GateError("Report 6 서버 소스 경로가 필요합니다")
    with tempfile.TemporaryDirectory(prefix="nova508-kb-server-") as name:
        result = subprocess.check_output([sys.executable, "-I", "-B", "-c", SERVER_SMOKE,
                                          str(repo), str(knowledge.resolve()), str(Path(name) / "state")],
                                         cwd=repo, timeout=60)
    receipt = json.loads(result)
    if receipt["knowledge_sha256"] != file_sha256(knowledge):
        raise GateError("서버와 변환 지식표 지문이 다릅니다")
    receipt["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                       cwd=repo, text=True, timeout=15).strip()
    return receipt


def convert(template: Path, template_sha: str, completed: Path, server_source: Path, output: Path) -> None:
    entries, permissions, audit = approved_rows(template, template_sha, completed)
    with staged_directory(output) as work:
        knowledge = work / KNOWLEDGE_NAME
        rights = work / PERMISSIONS_NAME
        with knowledge.open("x", encoding="utf-8") as stream:
            yaml.safe_dump({"knowledge_version": "report6-reviewed-v1", "entries": entries},
                           stream, allow_unicode=True, sort_keys=False)
        receipt = {"schema": "nova508.report6.kb-permissions.v1", "knowledge_sha256": file_sha256(knowledge),
                   "template_sha256": template_sha, "completed_sha256": file_sha256(completed),
                   "entries": permissions, "reviews": audit}
        write_new_json(rights, receipt)
        verified = approved_entries(knowledge, receipt, "phone")
        if {entry.entry_id for entry in verified} != set(permissions):
            raise GateError("폰 로더가 승인된 항목을 그대로 읽지 못했습니다")
        server_receipt = smoke_server(server_source, knowledge)
        if server_receipt["entry_ids"] != sorted(permissions):
            raise GateError("서버와 폰 로더가 서로 다른 근거 ID를 만들었습니다")
        write_new_json(work / "SERVER_STARTUP.json", server_receipt)
        with (work / "SHA256SUMS").open("x", encoding="utf-8") as stream:
            for path in (knowledge, rights, work / "SERVER_STARTUP.json"):
                stream.write(f"{file_sha256(path)}  {path.name}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "convert"))
    for key in ("template", "completed"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--template-sha256", required=True)
    parser.add_argument("--server-source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        entries, _, audit = approved_rows(args.template, args.template_sha256, args.completed)
        print(json.dumps({"operational_rows": len(entries), "reviewed_rows":
                          sum(row["status"] == "reviewed" for row in audit.values())}))
    else:
        if args.server_source is None or args.output is None:
            parser.error("convert에는 --server-source와 새 --output이 필요합니다")
        convert(args.template, args.template_sha256, args.completed, args.server_source, args.output)
        print(file_sha256(args.output / "SHA256SUMS"))


if __name__ == "__main__":
    main()

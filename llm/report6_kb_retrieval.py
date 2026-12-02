"""Measure Report6 knowledge retrieval on the approved validation split."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import (
    RUNTIME_REVISION,
    Entry,
    _norm,
    approved_entries,
    document_for,
    query_for,
    retrieve,
)
from llm.report6_data import rows_jsonl
from llm.report6_kb_review import REQUIRED, candidate, read_table
from llm.report6_phone import EMBEDDING_GGUF_SHA256, embedding, load_json
from llm.report6_sft import check_file

POLICY = "report6.validated-scope-grid-v1"
GRID = tuple(n / 100 for n in range(-100, 101))


def validation_observations(dataset: Path, dataset_sha256: str, expected_rows: int) -> tuple[Path, list[dict]]:
    if expected_rows < 1:
        raise GateError("검증 행 수는 양수여야 합니다")
    check_file(dataset, dataset_sha256)
    metadata = load_json(dataset)
    if set(metadata["files"]) != {"train.jsonl", "validation.jsonl"}:
        raise GateError("학습·검증 목록만 담은 승인 원장이 필요합니다")
    validation = dataset.with_name("validation.jsonl")
    check_file(validation, metadata["files"][validation.name])
    rows = rows_jsonl(validation)
    if len(rows) != expected_rows or len({row["qa_id"] for row in rows}) != expected_rows:
        raise GateError("검증 행 수 또는 문항 ID가 승인 조건과 다릅니다")
    return validation, rows


def entries_from_args(args) -> tuple[list[Entry], dict]:
    if args.pilot:
        if not args.template_sha256 or args.knowledge or args.permissions or args.permissions_sha256:
            raise GateError("후보 점검은 원본 TSV와 지문만 사용합니다")
        check_file(args.pilot, args.template_sha256)
        entries = [candidate(row) for row in read_table(args.pilot).values() if row["ID"].startswith("L1-A")]
        provenance = {"mode": "candidate_only_not_operational", "template_sha256": args.template_sha256}
    else:
        if not args.knowledge or not args.permissions or not args.permissions_sha256:
            raise GateError("사람 검수 지식표와 권리 원장·지문이 필요합니다")
        check_file(args.permissions, args.permissions_sha256)
        entries = approved_entries(args.knowledge, load_json(args.permissions), "phone")
        provenance = {"mode": "reviewed_operational", "knowledge_sha256": file_sha256(args.knowledge),
                      "permissions_sha256": args.permissions_sha256}
    if {(entry.category_id, entry.kind) for entry in entries} != REQUIRED:
        raise GateError("검증에는 302·303의 원인·조치 네 칸이 필요합니다")
    return sorted(entries, key=lambda entry: entry.entry_id), provenance


def cosine(query, entry) -> float:
    return math.fsum(a * b for a, b in zip(query, entry, strict=True)) / (_norm(query) * _norm(entry))


def measure(rows: list[dict], entries: list[Entry], embed) -> dict:
    observations = [json.loads(row["messages"][1]["content"]) for row in rows]
    summaries = [prompt["observation"] for prompt in observations]
    queries = [query_for(summary) for summary in summaries]
    documents = [document_for(entry) for entry in entries]
    inputs = list(dict.fromkeys(queries + documents))
    with ThreadPoolExecutor(max_workers=2) as pool:
        cached = dict(zip(inputs, pool.map(embed, inputs), strict=True))
    vectors = {entry.entry_id: cached[document_for(entry)] for entry in entries}
    by_id = {entry.entry_id: entry for entry in entries}
    by_scope = defaultdict(list)
    for entry in entries:
        by_scope[entry.scope_id].append(entry)

    def select(summary: dict, scopes: set[str], minimum: float) -> list[Entry]:
        return retrieve(summary, scopes, entries, vectors, cached.__getitem__, minimum=minimum)

    controls, negatives = [], []
    frozen = []
    for prompt, summary, query in zip(observations, summaries, queries, strict=True):
        available = {item["entry_id"] for item in prompt["retrieved"]}
        expected = available & by_id.keys()
        if expected:
            frozen.append((summary, expected))
        negatives.append((summary, set(), "scope_unknown"))
        for scope_id, candidates in sorted(by_scope.items()):
            truth = {(entry.category_id, entry.kind) for entry in candidates if str(entry.category_id) in summary}
            if not truth:
                negatives.append((summary, {scope_id}, "wrong_class_scope"))
                continue
            top = select(summary, {scope_id}, -1.0)
            if {(entry.category_id, entry.kind) for entry in top} != truth:
                raise GateError("운영 검색이 통제 양성의 클래스·범위 칸을 재현하지 못했습니다")
            floor = min(cosine(cached[query], vectors[entry.entry_id]) for entry in top)
            controls.append((summary, {scope_id}, truth, floor))

    if not controls:
        raise GateError("범위를 확인한 양성 검색이 없습니다")
    lowest_positive = min(floor for _, _, _, floor in controls)
    negative_count = Counter(label for _, _, label in negatives)
    if any(select(summary, scopes, -1.0) for summary, scopes, _ in negatives):
        raise GateError("범위 미확인 또는 타 클래스 검색에서 항목을 반환했습니다")
    try:
        threshold = max(cut for cut in GRID if cut <= lowest_positive)
    except ValueError:
        raise GateError("고정 코사인 격자에서 운용 지점을 찾을 수 없습니다") from None
    positive_hits = Counter()
    winners = Counter()
    for summary, scopes, truth, _ in controls:
        selected = select(summary, scopes, threshold)
        if {(entry.category_id, entry.kind) for entry in selected} != truth:
            raise GateError("동결 코사인에서 통제 양성의 반환이 빠졌습니다")
        positive_hits.update(f"{entry.category_id}:{entry.kind}" for entry in selected)
        winners.update(entry.entry_id for entry in selected)
    if set(positive_hits) != {f"{category}:{kind}" for category, kind in REQUIRED}:
        raise GateError("검증 통제 양성이 운영 네 칸을 모두 다루지 못했습니다")
    exact = 0
    for summary, expected in frozen:
        scopes = {by_id[key].scope_id for key in expected}
        exact += int(expected <= {entry.entry_id for entry in select(summary, scopes, threshold)})

    return {
        "policy": POLICY, "grid_step": .01, "min_cosine": threshold,
        "unrounded_lowest_positive_cosine": lowest_positive,
        "validation_rows": len(rows), "unique_queries": len(set(queries)), "entries": len(entries),
        "scope_conditioned_positive_cases": len(controls), "scope_conditioned_positive_pass": len(controls),
        "positive_slots": dict(positive_hits), "winner_counts_by_entry_id": dict(winners),
        "negative_cases": dict(negative_count), "negative_false_returns": 0,
        "frozen_rows_with_exact_available_id": len(frozen), "frozen_exact_id_reproduced": exact,
        "frozen_grounded_rows": sum(bool(prompt["retrieved"]) for prompt in observations),
        "sealed_rows_read": 0, "training_rows_read": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "native", "embedding", "output", "pilot", "knowledge", "permissions"):
        parser.add_argument(f"--{key}", type=Path, required=key in ("dataset", "native", "embedding", "output"))
    for key in ("template-sha256", "permissions-sha256", "native-sha256"):
        parser.add_argument(f"--{key}", required=key == "native-sha256")
    parser.add_argument("--dataset-sha256", required=True,
                        help="SHA-256 of the approved DATASET.json supplied to --dataset")
    parser.add_argument("--validation-rows", type=int, required=True,
                        help="Expected number of distinct QA IDs in the sibling validation.jsonl")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    validation, rows = validation_observations(args.dataset, args.dataset_sha256, args.validation_rows)
    entries, provenance = entries_from_args(args)
    check_file(args.native, args.native_sha256)
    check_file(args.embedding, EMBEDDING_GGUF_SHA256)
    revision = subprocess.check_output([str(args.native.resolve()), "runtime"], text=True, timeout=10).strip()
    if revision != RUNTIME_REVISION:
        raise GateError("설명 생성에 지정한 호스트 런타임 개정판이 필요합니다")
    metrics = measure(rows, entries, lambda value: embedding(args.native, args.embedding, value))
    write_new_json(args.output, {"schema": "nova508.report6.kb-retrieval-validation.v1", **provenance,
                                "dataset_sha256": args.dataset_sha256, "validation_sha256": file_sha256(validation),
                                "embedding_sha256": EMBEDDING_GGUF_SHA256, "native_sha256": args.native_sha256,
                                "runtime_revision": revision, **metrics})
    print(f"{file_sha256(args.output)}  {args.output.name}", flush=True)


if __name__ == "__main__":
    main()

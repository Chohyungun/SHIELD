"""Build a private draft retrieval benchmark and score precomputed rankings offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from fractions import Fraction
from pathlib import Path

FIELDS = (
    "chunk_id",
    "source_id",
    "pdf_page",
    "defect_term",
    "substrate",
    "inspection_area",
    "coating_product",
)
INTENTS = {
    "required_measurement": "추가로 확인하거나 측정할 항목은 무엇입니까?",
    "action": "문헌이 제시하는 조치 또는 점검 방법은 무엇입니까?",
    "possible_causes": "문헌에서 어떤 원인 후보를 검토합니까?",
    "visible_evidence": "겉으로 관찰할 수 있는 징후는 무엇입니까?",
    "source_excerpt": "이 상태에 관해 문헌은 어떤 내용을 설명합니까?",
}
DRAFT = {
    "partition": "retrieval_draft",
    "sft_eligible": False,
    # Keep the historical JSON value for drafts awaiting the sealed-overlap check.
    "sealed_overlap": "pending_l_ledger",
    "usage": "internal-review-only",
}
DOC_ID = re.compile(r"[A-Za-z0-9_.-]+")
PAGE = re.compile(r"[0-9]+")


def canonical(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def location(doc_id, page):
    if type(page) is int:
        page = str(page)
    if (
        not isinstance(doc_id, str)
        or not DOC_ID.fullmatch(doc_id)
        or not isinstance(page, str)
        or not PAGE.fullmatch(page)
        or int(page) < 1
    ):
        raise ValueError("doc_id and positive PDF page required")
    return doc_id, str(int(page))


def location_json(key):
    return {"doc_id": key[0], "page": key[1]}


def build_draft(csv_bytes):
    stream = io.StringIO(csv_bytes.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream)
    required = {*FIELDS, *INTENTS, "excerpt_check", "status", "usage_terms"}
    if not required <= set(reader.fieldnames or ()):
        raise ValueError("missing knowledge-table columns")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("duplicated knowledge-table columns")
    source_sha = sha256(csv_bytes)
    groups = {}
    chunk_ids = set()
    for line, row in enumerate(reader, 2):
        if None in row or any(row[key] is None for key in required):
            raise ValueError(f"CSV line {line}: malformed row")
        if row["excerpt_check"].strip() != "pass" or not row["source_excerpt"].strip():
            raise ValueError(f"CSV line {line}: no source passage to anchor")
        if not row["status"].strip() or not row["usage_terms"].strip():
            raise ValueError(f"CSV line {line}: missing source review or usage label")
        fields = {name: canonical(row[name]) for name in FIELDS}
        chunk_id = fields["chunk_id"]
        if not all(fields.values()) or chunk_id in chunk_ids:
            raise ValueError(f"CSV line {line}: missing metadata or repeated chunk_id")
        chunk_ids.add(chunk_id)
        key = location(fields["source_id"], fields["pdf_page"])
        intent = next(name for name in INTENTS if row[name].strip())
        question = (
            f"기재 {fields['substrate']}, 도료 {fields['coating_product']}, "
            f"구역 {fields['inspection_area']}에 해당하는 「{fields['defect_term']}」에 대해 "
            f"{INTENTS[intent]}"
        )
        qid = sha256(question.casefold().encode())
        group = groups.get(qid)
        if group is None:
            group = groups[qid] = {
                "question": question,
                "intent": intent,
                "locations": set(),
                "chunks": set(),
            }
        group["locations"].add(key)
        group["chunks"].add(chunk_id)
    if not chunk_ids:
        raise ValueError("empty knowledge table")
    return [
        {
            "query_id": qid,
            **DRAFT,
            "gold_status": "unreviewed",
            "source_sha256": source_sha,
            "question": item["question"],
            "intent": item["intent"],
            "relevant": [
                location_json(key)
                for key in sorted(item["locations"], key=lambda k: (k[0], int(k[1])))
            ],
            "source_chunk_ids": sorted(item["chunks"]),
        }
        for qid, item in sorted(groups.items())
    ]


def index_rows(rows, field):
    result = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("query_id"), str)
            or not row["query_id"].strip()
        ):
            raise ValueError("query_id required")
        query = row["query_id"]
        if query in result or not isinstance(row.get(field), list):
            raise ValueError(f"{query}: duplicate row or invalid {field}")
        if field == "relevant" and (
            any(row.get(k) != v for k, v in DRAFT.items()) or row.get("gold_status") != "unreviewed"
        ):
            raise ValueError(f"{query}: draft isolation markers required")
        keys = []
        for item in row[field]:
            if not isinstance(item, dict):
                raise TypeError(f"{query}: invalid {field} entry")
            keys.append(location(item.get("doc_id"), item.get("page")))
        # Preserve retrieval slots even if distinct chunks share a page.
        result[query] = keys
    return result


def evaluate(gold_rows, ranking_rows, cutoffs):
    if not cutoffs or not all(type(k) is int and k > 0 for k in cutoffs):
        raise ValueError("positive k values required")
    cutoffs = sorted(set(cutoffs))
    gold = index_rows(gold_rows, "relevant")
    ranked = index_rows(ranking_rows, "ranked")
    if not gold or not all(gold.values()):
        raise ValueError("each draft query requires a relevant page")
    if gold.keys() != ranked.keys():
        missing = gold.keys() - ranked.keys()
        unknown = ranked.keys() - gold.keys()
        raise ValueError(f"ranking coverage mismatch: {len(missing)} missing, {len(unknown)} unknown")
    totals = dict.fromkeys(cutoffs, Fraction())
    rr = Fraction()
    no_hit = 0
    for query, locations in gold.items():
        relevant = set(locations)
        results = ranked[query]
        rank = next((i for i, key in enumerate(results, 1) if key in relevant), None)
        if rank is None:
            no_hit += 1
        else:
            rr += Fraction(1, rank)
        for k in cutoffs:
            totals[k] += Fraction(len(relevant.intersection(results[:k])), len(relevant))
    return {
        **DRAFT,
        "gold_status": "unreviewed",
        "queries": len(gold),
        "no_hit": no_hit,
        "recall_at_k": {str(k): float(value / len(gold)) for k, value in totals.items()},
        "mrr": float(rr / len(gold)),
    }


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write new internal-review question/reference JSONL")
    build.add_argument("--csv", required=True, type=Path)
    build.add_argument("--out", required=True, type=Path)
    measure = commands.add_parser("score", help="score ranked pages captured without this tool")
    measure.add_argument("--gold", required=True, type=Path)
    measure.add_argument("--rankings", required=True, type=Path)
    measure.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            rows = build_draft(args.csv.read_bytes())
            payload = "".join(encoded(row) + "\n" for row in rows).encode()
            with args.out.open("xb") as file:
                file.write(payload)
            report = {
                **DRAFT,
                "queries": len(rows),
                "source_rows": sum(len(r["source_chunk_ids"]) for r in rows),
                "source_sha256": rows[0]["source_sha256"],
                "sha256": sha256(payload),
            }
        else:
            report = evaluate(read_jsonl(args.gold), read_jsonl(args.rankings), args.k)
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(encoded(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

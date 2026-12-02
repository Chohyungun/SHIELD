"""Build the private, automatically reviewed Report6 formal v1 data and its QA receipt."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import (
    CLASSES,
    FRAME_COUNT_PROFILE,
    MODEL_ID,
    Entry,
    digest,
    observation_lines,
    sha,
)
from llm.report6_data import (
    FORMAL_AUTO_QA,
    L1F_GATE_SHA,
    QUOTAS,
    VAL_SUBSET_SHA,
    audit_sources,
    compile_pair,
    draft_rows,
    rows_jsonl,
    write_jsonl,
)
from llm.report6_rehearsal_eval import SCHEMA, SCORER_SHA
from llm.report6_sft import check_file

SOURCE_PINS = {
    "table": "1c220dcce38ffcc79c997bd87601923200361ba57a13c6d28a58a70ee2815ee3",
    "decisions": "79684a1e191e161338926c778964b3c12d2bd968823196d48a1b5f3e591073e4",
    "excluded": "56edb07e80914f5c5b095f61a5824331b5fcac5fdebb097e02485950d83501e8",
    "team": "c128336d0291a9e4ecac0135b74e6098a34311c0fe127b2fa70ab75e63525d95",
    "overflow": "624be00ce83c8f11eb9a1f3d2c87a0d9a796f4b0caa082ac0f876401b17680e6",
}
E02_IMAGES_SHA = "05143662b692a7ccbc9caea5ab7c4fed18f4945f8dab0ccea0feebf3c42e4597"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def project_knowledge(args) -> tuple[list[dict], list[Entry], dict]:
    for field, value in SOURCE_PINS.items():
        check_file(getattr(args, field), value)
    table = {row["chunk_id"]: row for row in read_csv(args.table)}
    decisions = rows_jsonl(args.decisions)
    counts = Counter(row["status"] for row in decisions)
    if counts != {"accepted": 88, "excluded": 22} or len({r["row_id"] for r in decisions}) != len(decisions):
        raise GateError("88 accepted and 22 excluded Q2b decisions required")
    if rows_jsonl(args.excluded) != [row for row in decisions if row["status"] == "excluded"]:
        raise GateError("Q2b excluded decision ledger differs")
    queues = [read_csv(path) for path in (args.team, args.overflow)]
    team = {row["row_id"] for queue in queues for row in queue}
    if list(map(len, queues)) != [30, 12] or len(team) != 42:
        raise GateError("Expected 30+12 distinct team review rows")
    knowledge = []
    entries = {}
    deferred = []
    for decision in decisions:
        if decision["status"] != "accepted":
            continue
        key = decision["row_id"]
        row = table[key]
        if (digest(row) != decision["source_row_sha256"] or row["source_id"] != decision["document_id"]
                or row["pdf_page"] != decision["page"]):
            raise GateError(f"K/Q2b source fingerprint changed for {key}")
        if key in team and not args.include_team_auto:
            deferred.append(key)
            continue
        classes = sorted(set(row["class_id"].replace(" ", "").split(";")) & CLASSES.keys())
        entry_text = projection(row, decision["proposal"], classes)
        applicability = " · ".join(f"{label} {row[field].strip()}" for field, label in (
            ("substrate", "바탕"), ("inspection_area", "구역"), ("coating_product", "도료"), ("conditions", "조건"),
        ) if row[field].strip())
        ids = []
        for category in classes:
            for kind, value in entry_text.items():
                entry = Entry(int(category), kind, row["source_id"], row["pdf_page"],
                              row["section"].strip() or None, applicability, value, f"q2b-{key}-{category}")
                if not applicability or entry.entry_id in entries:
                    raise GateError(f"Missing scope or duplicate canonical evidence ID: {key}")
                entries[entry.entry_id] = entry
                ids.append(entry.entry_id)
        knowledge.append({"row_id": key, "doc_id": row["source_id"], "pdf_page": row["pdf_page"],
                          "section": row["section"], "source_class_tags": row["class_id"],
                          "source_row_sha256": decision["source_row_sha256"], "method": decision["method"],
                          "team_queue": key in team, "rights_memo": row["usage_terms"],
                          "proposal": decision["proposal"], "projected_entry_ids": ids})
    kinds = Counter(f"{entry.category_id}:{entry.kind}" for entry in entries.values())
    if kinds.keys() != {"302:cause", "302:action", "303:cause", "303:action"}:
        raise GateError("Formal v1 must have applicable causes and actions in both E02 classes")
    return knowledge, list(entries.values()), {"accepted_input": 88, "excluded_input": 22,
                                               "deferred_team_ids": sorted(deferred), "team_queue_total": len(team),
                                               "selected_knowledge_rows": len(knowledge),
                                               "operational_e02_entries": dict(kinds)}


def projection(row: dict, proposal: str, classes: list[str]) -> dict[str, str]:
    if not classes or proposal.strip() in {"", "GEN"}:
        return {}
    # This K row's accepted proposal addresses corrosion from particles without tying it to flaking.
    if row["chunk_id"] == "G07-p5-02":
        return {}
    parts = {kind: row[field].strip() for kind, field in (("cause", "possible_causes"), ("action", "action"))
             if row[field].strip()}
    if " ".join(parts.values()) == proposal.strip():
        return parts
    if len(parts) == 1:
        return {next(iter(parts)): proposal.strip()}
    if row["chunk_id"] == "G03-p1-01":
        # The accepted Korean proposal combines context with a spot-repair action.
        return {"action": proposal.strip()}
    return {}


def b_cases(records: list[dict], entry_index: dict[str, Entry]) -> list[dict]:
    result = []
    for raw in records:
        pair = compile_pair(raw, entry_index)
        refs = [entry_index[key] for key in raw["entry_ids"]]
        summary = raw["summary"]
        frames = raw["detection_frames"]
        ident = str(uuid5(NAMESPACE_URL, "urn:nova508:report6-formal-v1:" + raw["qa_id"]))
        bundle = {"bundle_id": ident, "detection_frames": frames,
                  "max_boxes_per_frame_by_class": {key: summary.get(key, {}).get("maximum", 0) for key in CLASSES},
                  "cumulative_detections_by_class": {key: summary.get(key, {}).get("cumulative", 0) for key in CLASSES},
                  "max_score_by_class": {key: float(summary[key]["score"]) if key in summary else None
                                         for key in CLASSES}}
        result.append({"case_id": raw["qa_id"], "arm": "sft_rag" if refs else "sft_no_rag", "bundle": bundle,
                       "retrieval": [dict(entry.reference(), text=entry.text, kind=entry.kind) for entry in refs],
                       "observation_texts": list(observation_lines(summary)),
                       "output": {**pair["answer"], "bundle_id": ident,
                                  "generator": {"model_id": MODEL_ID, "sft_run_id": "formal-v1-label-contract-check",
                                                "gguf_sha256": digest(pair["answer"]),
                                                "prompt_template_sha": digest(pair["messages"])},
                                  "retrieved": [entry.reference() for entry in refs],
                                  "status": "ok" if refs else "no_kb_hit", "latency_ms": 0,
                                  "generated_at": "2026-11-30T00:00:00Z"}})
    return result


def source_audit(root: Path, records: dict[str, list[dict]]) -> dict:
    check_file(root / "SHA256SUMS", VAL_SUBSET_SHA)
    if (root / "COMPLETE").read_text(encoding="utf-8").strip() != VAL_SUBSET_SHA:
        raise GateError("E02 v2 완료 지문이 다름")
    checksums = dict(line.split("  ", 1)[::-1] for line in
                     (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    manifest = root / "subset_images.csv"
    if checksums.get(manifest.name) != E02_IMAGES_SHA:
        raise GateError("고정 E02 v2 원천 인벤토리가 아님")
    check_file(manifest, E02_IMAGES_SHA)
    rows = read_csv(manifest)
    protected = {"silo_test": "test", "common_holdout": "holdout"}
    inventories = {name: {sha(row["image_sha256"]) for row in rows if row["split"] == split}
                   for name, split in protected.items()}
    counts = Counter(row["split"] for row in rows)
    if counts["test"] != 594 or counts["holdout"] != 447:
        raise GateError("E02 v2 보호 원천 수량이 다름")
    return {
        **audit_sources([row for split in records.values() for row in split], inventories),
        "method": "e02_v2_frozen_manifest_intersection",
        "e02_complete_sha256": VAL_SUBSET_SHA,
        "e02_image_manifest_sha256": E02_IMAGES_SHA,
        "protected_rows": {name: counts[split] for name, split in protected.items()},
        "protected_image_sha256_inventory": {name: digest(sorted(values)) for name, values in inventories.items()},
    }


def build(args):
    os.umask(0o077)
    check_file(args.scorer, SCORER_SHA)
    knowledge, entries, selection = project_knowledge(args)
    index = {entry.entry_id: entry for entry in entries}
    records = draft_rows(entries, frame_count_profile=True)
    if any(row["upstream_refs"] for split in records.values() for row in split):
        raise GateError("Formal v1 should have no camera, test, holdout or 077 source rows")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence, train, sealed = (args.output / name for name in ("evidence_local", "colab", "sealed_local"))
    for path in (evidence, train, sealed):
        path.mkdir()
    write_jsonl(evidence / "KNOWLEDGE_ROWS.jsonl", knowledge)
    write_jsonl(evidence / "SFT_E02_ENTRIES.jsonl", [dict(asdict(entry), entry_id=entry.entry_id) for entry in entries])
    write_new_json(evidence / "KNOWLEDGE_SELECTION.json", {**selection, "source_pins": SOURCE_PINS,
                                                          "authorization_sha256": L1F_GATE_SHA,
                                                          "usage": "internal_formal_sft_v1"})
    files, audits = {}, {}
    for split, rows in records.items():
        model_records = [compile_pair(row, index) for row in rows]
        target = (sealed if split == "sealed" else train) / f"{split}.jsonl"
        write_jsonl(target, model_records)
        files[split] = file_sha256(target)
        local = sealed if split == "sealed" else evidence
        label_check = local / f"{split}.b-q1-contract-input.jsonl"
        write_jsonl(label_check, b_cases(rows, index))
        report = json.loads(subprocess.check_output([str(args.scorer_python), "-B", str(args.scorer),
                                                    "--schema", str(SCHEMA), str(label_check)], timeout=180))
        score_path = local / f"{split}.b-q1-contract-score.json"
        write_new_json(score_path, report)
        passed = sum(row["passed"] for row in report["rows"])
        audits[split] = {"rows": len(rows), "passed": passed, "score_sha256": file_sha256(score_path)}
    audit_path = evidence / "AUTOMATIC_QA.json"
    write_new_json(audit_path, {"method": FORMAL_AUTO_QA, "split_checks": audits, "scorer_sha256": SCORER_SHA,
                              "kind": "deterministic_label_contract_test", "human_qa_rows": 0})
    if any(row["rows"] != row["passed"] for row in audits.values()):
        raise GateError(f"B Q1 rejected formal training labels. See {audit_path}")
    audit = source_audit(args.e02_subset, records)
    protected = evidence / "PROTECTED_SOURCE_AUDIT.json"
    write_new_json(protected, audit)
    write_new_json(train / "DATASET.json", {
        "schema": "nova508.report6.dataset.v1", "rehearsal": False, "counts": QUOTAS,
        "qa_policy": FORMAL_AUTO_QA, "authorization_sha256": L1F_GATE_SHA,
        "prompt_profile": FRAME_COUNT_PROFILE, "auto_qa_authorized": args.auto_qa_authorized,
        "automatic_qa": audits, "qa_review_sha256": file_sha256(audit_path),
        "source_audit": audit, "knowledge_rows": selection["selected_knowledge_rows"],
        "knowledge_review": "automatic_q2b_v1", "kb_sha256": file_sha256(evidence / "SFT_E02_ENTRIES.jsonl"),
        "permissions_sha256": file_sha256(evidence / "KNOWLEDGE_SELECTION.json"),
        "protected_inventory_sha256": file_sha256(protected), "sealed_sha256": files["sealed"],
        "files": {f"{split}.jsonl": files[split] for split in ("train", "validation")},
    })
    print(json.dumps({"selection": selection, "qa": audits, "dataset_sha256": file_sha256(train / "DATASET.json")},
                     ensure_ascii=False, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "decisions", "excluded", "team", "overflow", "scorer", "scorer-python",
                 "e02-subset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--include-team-auto", action="store_true")
    parser.add_argument("--auto-qa-authorized", action="store_true")
    build(parser.parse_args())


if __name__ == "__main__":
    main()

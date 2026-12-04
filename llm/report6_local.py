"""Run the public Report6 data and label contract without a model or cloud service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import CLASSES, Entry
from llm.report6_corpus import extract
from llm.report6_data import compile_pair, draft_rows, write_jsonl
from llm.report6_formal_v1 import b_cases
from llm.report6_rehearsal_eval import SCHEMA
from llm_eval.score import load_validator, score_lines


def pin_source(output: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    original = root / "configs/llm/report6_cell_inputs.sha256"
    paths = [line.split("  ", 1)[1] for line in original.read_text(encoding="utf-8").splitlines()]
    rows = [(file_sha256(root / path), path) for path in paths]
    with output.open("x", encoding="utf-8") as stream:
        for digest, path in rows:
            stream.write(f"{digest}  {path}\n")
    return {"listed_files": len(rows), "source_manifest_sha256": file_sha256(output)}


def build_smoke(output: Path) -> dict:
    # These are authored test labels, with no paraphrases of project literature.
    entries = [
        Entry(int(category), kind, "SYN-LITERATURE", str(page), None,
              "Fictional test fixture", f"Fictional evidence for {category} {kind}.",
              f"synthetic-{category}-{kind}")
        for category in CLASSES
        for page, kind in enumerate(("cause", "action"), 1)
    ]
    lookup = {entry.entry_id: entry for entry in entries}
    splits = draft_rows(entries, frame_count_profile=True)
    validator = load_validator(SCHEMA)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    training, sealed = output / "training", output / "sealed_example"
    training.mkdir()
    sealed.mkdir()
    results = {}
    for name, records in splits.items():
        folder = sealed if name == "sealed" else training
        pairs = folder / f"{name}.jsonl"
        write_jsonl(pairs, [compile_pair(row, lookup) for row in records])
        cases = folder / f"{name}.contract-input.jsonl"
        case_records = b_cases(records, lookup)
        for case in case_records:
            case["output"]["generator"]["sft_run_id"] = "public-synthetic-label-only"
        write_jsonl(cases, case_records)
        with cases.open(encoding="utf-8") as stream:
            score = score_lines(stream, validator)
        passed = sum(row["passed"] for row in score["rows"])
        if passed != len(records):
            raise GateError(f"Synthetic label validation failed in {name}: {passed}/{len(records)}")
        results[name] = {"rows": len(records), "label_checks_passed": passed,
                         "pairs_sha256": file_sha256(pairs)}

    summary = {"schema": "nova508.report6.public-smoke.v1", "synthetic_fixture": True,
               "generated_by_model": False, "source_document_count": 0, "splits": results}
    write_new_json(output / "SMOKE.json", summary)
    return summary


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke-data", help="build and validate 750 synthetic examples offline")
    smoke.add_argument("--out", type=Path, required=True)
    pins = commands.add_parser("pin-source", help="hash the required local SFT files for operator review")
    pins.add_argument("--out", type=Path, required=True)
    pdf = commands.add_parser("extract-pdf", help="chunk one authorized local PDF with Poppler")
    pdf.add_argument("--pdf", type=Path, required=True)
    pdf.add_argument("--document-id", required=True)
    pdf.add_argument("--pages", type=int, required=True)
    pdf.add_argument("--ocr", type=Path, help="optional executable taking PDF path and PDF page number")
    pdf.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.command == "smoke-data":
            summary = build_smoke(args.out)
        elif args.command == "pin-source":
            summary = pin_source(args.out)
        else:
            if not args.document_id.strip() or args.pages < 1:
                cli.error("provide a document identifier and a positive PDF page count")
            meta, chunks = extract(({"doc_id": args.document_id, "relevant": True, "pdf_pages": args.pages},
                                    args.pdf.resolve(strict=True)), args.ocr)
            if not chunks or meta["ocr_error_pages"]:
                raise GateError("PDF extraction produced no chunks or OCR failed")
            write_new_json(args.out, {"document": meta, "chunks": [vars(chunk) for chunk in chunks]})
            summary = {"chunks": len(chunks), "review_status": "unreviewed", "input_sha256": file_sha256(args.pdf)}
    except (OSError, GateError) as exc:
        cli.exit(1, f"{exc}\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

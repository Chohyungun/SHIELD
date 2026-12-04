"""Check visual screening manifests, ledgers and captured results locally."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .diag_table import SCHEMA
from .diag_table import summary as summarize_diagnostics
from .ledger import replay
from .scope import V11C, evaluate_scope


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scope = commands.add_parser("scope", help="check protected splits without reading images")
    scope.add_argument("input", type=Path, help="JSON object of selection, holdout, population, collected and engine")
    scope.add_argument("--expected", type=Path, help="alternate expected counts for a separate experiment")
    validate = commands.add_parser("verify-ledger", help="verify a captured event chain in a JSONL file")
    validate.add_argument("input", type=Path)
    validate.add_argument("--chain", required=True)
    validate.add_argument("--campaign", required=True)
    aggregate = commands.add_parser("summarize", help="recompute counts from a captured diagnostic table")
    aggregate.add_argument("input", type=Path)
    aggregate.add_argument("--planned", type=int, required=True)
    for command in (validate, aggregate):
        command.add_argument("--reserve-usd", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ("verify-ledger", "summarize"):
            reserve = Decimal(args.reserve_usd)
            if not reserve.is_finite() or reserve <= 0:
                parser.error("--reserve-usd must be finite and positive")
        if args.command == "scope":
            inputs = read_json(args.input)
            expected = read_json(args.expected) if args.expected else V11C
            fields = ("selection", "holdout", "population", "collected", "engine")
            if set(inputs) != set(fields):
                parser.error(f"scope keys must be: {', '.join(fields)}")
            priority, secondary, summary, _ = evaluate_scope(*(inputs[name] for name in fields), expect=expected)
            result = {"priority": len(priority), "secondary": len(secondary), "excluded": summary["excluded"]}
        elif args.command == "verify-ledger":
            with args.input.open(encoding="utf-8") as stream:
                state = replay((json.loads(line) for line in stream), chain=args.chain,
                               campaign=args.campaign, reserve=reserve)
            result = {"reservations": len(state.reserved), "outcomes": len(state.outcomes),
                      "pending": len(state.pending), "upper_usd": str(state.upper)}
        else:
            table = read_json(args.input)
            if table["schema"] != SCHEMA or len(table["rows"]) > args.planned or args.planned < 1:
                parser.error("invalid diagnostic-table schema or planned number of rows")
            result = summarize_diagnostics(table["rows"], reserve=reserve, planned=args.planned)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, InvalidOperation) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"image_reads": 0, "api_requests": 0, **result}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

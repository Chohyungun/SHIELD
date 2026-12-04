"""Plan or verify a local synthetic RQ3 review without generating reports."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from . import ARMS
from .core import RQ3Error, canonical, parse, put, reference, safe_path, syn, verify_seal
from .ledger import inspect
from .schedule import make_plan


def demo_questions() -> list[dict]:
    return [
        {"qa_id": f"SYN-{kind.upper()}-{index:03d}",
         "family_id": f"SYN-FAMILY-{kind.upper()}-{index:03d}", "task_type": kind,
         "support": {arm: {"supported": arm != "template" or kind == "report"} for arm in ARMS}}
        for kind, count in (("report", 60), ("qa", 90))
        for index in range(1, count + 1)
    ]


def main(argv=None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="working directory for the review files")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan-blind", help="schedule the four arms using local synthetic questions")
    questions = plan.add_mutually_exclusive_group(required=True)
    questions.add_argument("--synthetic", action="store_true", help="use 60 report and 90 QA demo questions")
    questions.add_argument("--questions", help="relative path to a synthetic JSON array of questions")
    plan.add_argument("--output", default="blind_plan_coordinator.json", help="coordinator-only output")
    plan.add_argument("--run", default="SYN-LOCAL")
    plan.add_argument("--reviewers", nargs=2, default=("SYN-REVIEWER-A", "SYN-REVIEWER-B"))
    verify = commands.add_parser("verify-ledger", help="verify the append-only ledger against a trusted seal")
    verify.add_argument("--directory", required=True)
    verify.add_argument("--checkpoint", required=True)
    verify.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan-blind":
            if args.synthetic:
                rows = demo_questions()
            else:
                rows = [row for row in parse(safe_path(args.root, args.questions).read_bytes())
                        if row["split"] == "eval"]
            for row in rows:
                syn(row["qa_id"])
                syn(row["family_id"])
            result = make_plan(rows, args.reviewers, args.run)
            artifact = put(args.root, args.output, result)
            summary = {"artifact": artifact, "questions": len(rows),
                       "read_assignments": {r: len(result["public"][r]) for r in args.reviewers},
                       "scores_collected": 0}
        else:
            verify_seal(args.root, args.checkpoint, args.sha256)
            verified = reference(args.root, args.checkpoint)
            summary = {"records": len(inspect(args.root, args.directory, verified))}
    except (OSError, RQ3Error, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()

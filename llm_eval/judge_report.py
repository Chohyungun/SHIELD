"""Join Q1 and DeepSeek grades and estimate case-paired contrasts offline."""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean

from llm_eval import deepseek_judge as judge
from llm_eval import deepseek_review as q2
from llm_eval import score

METRICS = ("q1_pass", *judge.METRICS)
CONTRASTS = {
    "sft_no_rag": ("base_no_rag", "sft_no_rag"),
    "sft_with_rag": ("base_rag", "sft_rag"),
    "rag_base": ("base_no_rag", "base_rag"),
    "rag_sft": ("sft_no_rag", "sft_rag"),
}


def grade_index(rows):
    result = {}
    for row in rows:
        key = row["case_id"], row["arm"]
        if not score.nonblank(key[0]) or key[1] not in score.ARMS or key in result:
            raise ValueError("Invalid or duplicate judge slot")
        final = row["final"]
        if final is not None and (
            not isinstance(final, dict)
            or set(final) != set(judge.METRICS)
            or not all(score.natural(v) for v in final.values())
            or any(final[k] > 2 for k in judge.SCORES)
        ):
            raise ValueError("Invalid final grade")
        result[key] = row
    cases = {key[0] for key in result}
    if not cases or len(result) != len(cases) * len(score.ARMS):
        raise ValueError("Expected a ledger with all four slots per case")
    return result


def q1_index(document, allowed):
    result = {}
    for row in document["rows"]:
        key = row.get("case_id"), row.get("arm")
        if not all(key):
            continue  # No source identity to join.
        if key not in allowed or key in result or type(row.get("passed")) is not bool:
            raise ValueError("Invalid, unknown or repeated Q1 slot")
        result[key] = int(row["passed"])
    return result


def mean_ci(values, iterations, seed):
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    n = len(values)
    rng = random.Random(seed)
    draws = sorted(fmean(rng.choices(values, k=n)) for _ in range(iterations))

    def at(fraction):
        loc = (len(draws) - 1) * fraction
        left, right = math.floor(loc), math.ceil(loc)
        return draws[left] + (draws[right] - draws[left]) * (loc - left)

    return {"n": n, "mean": fmean(values), "ci95": [at(0.025), at(0.975)]}


def reliability(pairs):
    n = len(pairs)
    if not n:
        return {"n": 0, "exact_agreement": None, "quadratic_weighted_kappa": None}
    # The common scale factor for squared distances cancels in the kappa ratio.
    a = Counter(x for x, _ in pairs)
    b = Counter(y for _, y in pairs)
    observed = sum((x - y) ** 2 for x, y in pairs) / n
    expected = sum((x - y) ** 2 * ax * by for x, ax in a.items() for y, by in b.items()) / n**2
    return {
        "n": n,
        "exact_agreement": sum(x == y for x, y in pairs) / n,
        "quadratic_weighted_kappa": 1 - observed / expected if expected else None,
    }


def human_agreement(grades, csv_stream, sample_seed):
    """Score the original fixed sample against DeepSeek's final adjudicated grades."""
    cases = sorted({key[0] for key in grades})
    slots = []
    for case in cases:
        for arm in score.ARMS:
            row = grades[case, arm]
            unavailable = row["status"] if row["status"] in judge.UNAVAILABLE else None
            slots.append(judge.Item(case, arm, row["blind_id"], {}, unavailable))
    if any(not score.nonblank(i.blind_id) for i in slots) or len(
        {i.blind_id for i in slots}
    ) != len(slots):
        raise ValueError("Judge ledger must contain unique blinded IDs")
    expected = {i.blind_id: i for i in judge.sample(slots, seed=sample_seed)}
    reader = csv.DictReader(csv_stream)
    fields = reader.fieldnames or []
    if len(fields) != len(judge.SAMPLE_COLUMNS) or set(fields) != set(judge.SAMPLE_COLUMNS):
        raise ValueError("Use the blinded human sample CSV with its original headers")
    human = {}
    for row in reader:
        ident = row["blind_id"]
        if None in row or ident not in expected or ident in human:
            raise ValueError("Human CSV differs from the fixed 12-report sample")
        values = {}
        for key in judge.METRICS:
            raw = (row[key] or "").strip()
            if (
                not raw.isascii()
                or not raw.isdecimal()
                or (key in judge.SCORES and raw not in {"0", "1", "2"})
            ):
                raise ValueError(f"Missing or invalid human {key} for {ident}")
            values[key] = int(raw)
        human[ident] = values
    if human.keys() != expected.keys():
        raise ValueError("Complete all 12 rows of the fixed human sample")
    paired = [
        (human[ident], final)
        for ident, item in expected.items()
        if (final := grades[item.case_id, item.arm]["final"]) is not None
    ]
    return {
        "planned": judge.HUMAN_SAMPLE_SIZE,
        "sample_seed": sample_seed,
        "per_arm": {arm: sum(i.arm == arm for i in expected.values()) for arm in score.ARMS},
        "missing_deepseek": len(expected) - len(paired),
        "judge_basis": "final_after_adjudication",
        "limitation": "한 사람이 채점한 군 균형 표본 12건의 일치 확인으로, 전체 성능이나 사람 간 일치도는 추정하지 않는다.",
        "metrics": {
            key: reliability([(a[key], b[key]) for a, b in paired]) for key in judge.METRICS
        },
    }


def report(
    grade_rows, q1, iterations=2000, seed=judge.SEED, *, human_csv=None, sample_seed=judge.SEED
):
    if iterations < 1:
        raise ValueError("Use at least one bootstrap replicate")
    grades = grade_index(grade_rows)
    automatic = q1_index(q1, grades)
    cases = sorted({key[0] for key in grades})
    values = {
        key: {"q1_pass": automatic.get(key), **(row["final"] or dict.fromkeys(judge.METRICS))}
        for key, row in grades.items()
    }
    arms = {}
    for arm in score.ARMS:
        slots = [(case, arm) for case in cases]
        arms[arm] = {
            "planned": len(slots),
            "q1_missing": sum(k not in automatic for k in slots),
            "ai_status": dict(Counter(grades[k]["status"] for k in slots)),
            **{
                metric: mean_ci(
                    [values[k][metric] for k in slots if values[k][metric] is not None],
                    iterations,
                    seed,
                )
                for metric in METRICS
            },
        }
    pairs = {}
    for name, (baseline, candidate) in CONTRASTS.items():
        pairs[name] = {
            "baseline": baseline,
            "candidate": candidate,
            "planned_pairs": len(cases),
            **{
                metric: mean_ci(
                    [
                        values[case, candidate][metric] - values[case, baseline][metric]
                        for case in cases
                        if values[case, candidate][metric] is not None
                        and values[case, baseline][metric] is not None
                    ],
                    iterations,
                    seed,
                )
                for metric in METRICS
            },
        }
    repeats = [
        (judge.vector(g["first"]), judge.vector(g["second"]))
        for g in grades.values()
        if g["first"] is not None and g["second"] is not None
    ]
    result = {
        "label": judge.LABEL,
        "planned_cases": len(cases),
        "bootstrap_replicates": iterations,
        "bootstrap_seed": seed,
        "unit": "case",
        "arms": arms,
        "paired_differences": pairs,
        "repeat_agreement_before_adjudication": {
            key: reliability([(a[key], b[key]) for a, b in repeats]) for key in judge.METRICS
        },
    }
    if human_csv is not None:
        result["human_deepseek_agreement"] = human_agreement(grades, human_csv, sample_seed)
    return result


def entry(cell):
    if cell["mean"] is None:
        return "NA (0)"
    lo, hi = cell["ci95"]
    return f"{cell['mean']:.3f} [{lo:.3f}, {hi:.3f}] ({cell['n']})"


def write_table(stream, result):
    print(f"# 결정적 자동 채점과 {result['label']}\n", file=stream)
    print(
        "평균 [95% 구간] (유효 n). 차이는 비교군 − 기준군. edit_count는 낮을수록 긍정적이다.\n",
        file=stream,
    )
    print("| 군 | 계획 n | " + " | ".join(METRICS) + " |", file=stream)
    print("| " + " | ".join("---" for _ in range(2 + len(METRICS))) + " |", file=stream)
    for arm, row in result["arms"].items():
        print(
            f"| {arm} | {row['planned']} | " + " | ".join(entry(row[m]) for m in METRICS) + " |",
            file=stream,
        )
    print("\n| 짝 비교 | 계획 짝 | " + " | ".join(METRICS) + " |", file=stream)
    print("| " + " | ".join("---" for _ in range(2 + len(METRICS))) + " |", file=stream)
    for name, row in result["paired_differences"].items():
        print(
            f"| {name} | {row['planned_pairs']} | "
            + " | ".join(entry(row[m]) for m in METRICS)
            + " |",
            file=stream,
        )
    print("\n## 조정 전 DeepSeek 반복 일치도", file=stream)
    write_agreement_table(stream, result["repeat_agreement_before_adjudication"])
    if human := result.get("human_deepseek_agreement"):
        print("\n## 사람과 DeepSeek 최종 판정의 일치도\n", file=stream)
        print(
            f"표본 {human['planned']}건(군별 3건), DeepSeek 결측 {human['missing_deepseek']}건. "
            + human["limitation"],
            file=stream,
        )
        write_agreement_table(stream, human["metrics"])


def write_agreement_table(stream, metrics):
    print("\n| 지표 | 유효 쌍 | 일치율 | 이차 가중 카파 |\n| --- | --- | --- | --- |", file=stream)
    for name, row in metrics.items():
        numbers = [
            "NA" if row[k] is None else f"{row[k]:.3f}"
            for k in ("exact_agreement", "quadratic_weighted_kappa")
        ]
        print(f"| {name} | {row['n']} | {numbers[0]} | {numbers[1]} |", file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grades", required=True, type=Path)
    parser.add_argument("--q1", required=True, type=Path)
    parser.add_argument(
        "--manifest", type=Path, help="default: judge manifest next to grade ledger"
    )
    parser.add_argument("--table", type=Path)
    parser.add_argument("--human-csv", type=Path, help="completed blinded 12-report sheet")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=judge.SEED)
    args = parser.parse_args(argv)
    try:
        q1_report = score.parse_json(args.q1.read_bytes())
        manifest = score.parse_json(
            (args.manifest or args.grades.with_name("manifest.json")).read_bytes()
        )
        if manifest["outputs"] != q1_report.get("input_sha256"):
            raise ValueError("Q1 and judge inputs must be the same frozen JSONL")
        rows = q2.records(args.grades)
        if args.human_csv is None:
            result = report(rows, q1_report, args.replicates, args.seed)
        else:
            with args.human_csv.open(encoding="utf-8-sig", newline="") as human_csv:
                result = report(
                    rows,
                    q1_report,
                    args.replicates,
                    args.seed,
                    human_csv=human_csv,
                    sample_seed=manifest["seed"],
                )
        if args.table:
            q2.publish(
                args.table, lambda stream: write_table(stream, result), preserve_existing=True
            )
        print(q2.encode(result))
    except (TypeError, ValueError, KeyError, OSError, csv.Error) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

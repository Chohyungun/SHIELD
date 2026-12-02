"""Score captured Report6 explanations offline against a pinned contract and input evidence."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_SHA = "1e9e377687326029d2441498fdf32ed588de10caef1cec81ab80328f9a215c7c"
MODEL = "Qwen/Qwen3.5-2B"
ARMS = ("base_no_rag", "base_rag", "sft_no_rag", "sft_rag")
LABELS = {"스크래치": "302", "긁힘": "302", "도막떨어짐": "303", "박리": "303"}
CLASSES = tuple(dict.fromkeys(LABELS.values()))
MAXIMUM = "max_boxes_per_frame_by_class"
CUMULATIVE = "cumulative_detections_by_class"
FRAMES = "detection_frames"
SCORES = "max_score_by_class"
METRICS = {"한화면최대": (MAXIMUM, "개"), "누적관측": (CUMULATIVE, "회")}
REF_KEYS = ("entry_id", "doc_id", "page", "section")
SHA = re.compile(r"[a-f0-9]{64}")
DATE_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt](?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]"
    r"(?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
FORMATS = FormatChecker()
NAME = r"스크래치|긁힘|도막\s*떨어짐|박리"
INT = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
COUNT = re.compile(
    rf"(?P<label>{NAME})\s*(?:[은는이가:]\s*)?"
    rf"(?P<metric>한\s*화면\s*최대|누적\s*관측)\s*(?P<number>{INT})\s*(?P<unit>개|회|장)"
)
FRAME_COUNT = re.compile(rf"검출\s*프레임\s*(?P<number>{INT})\s*(?P<unit>장|회|개)")
SCORE = re.compile(rf"(?:(?P<label>{NAME})\s*)?최고\s*검출\s*점수\s*(?P<value>[0-9.]+)")
NUMBER = re.compile(r"[0-9]")
BRACKET = re.compile(r"\[([^\[\]\n]+)\]")
PAGE_CITE = re.compile(r"([^\s\[\]]+)\s+p\.([^\s\[\]]+)")
CLAUSE = re.compile(r"(?<=[.!?])[ \t]+(?![ \t]*\[)|[;\n]+")
NO_EVIDENCE = re.compile(
    r"(?:적용 가능한 )?(?:(?:검수 |문헌 )?근거(?:가)?\s*(?:부족(?:합니다|함)?|없(?:습니다|음))|"
    r"검색\s*(?:결과(?:가)?\s*)?(?:없(?:습니다|음)|0\s*건(?:입니다)?|못\s*찾았습니다))"
)
HOLD_TARGET = rf"(?:(?:{NAME})\s*)?(?:원인|조치)"
HOLD = rf"(?:{HOLD_TARGET}(?:(?:,\s*|과\s*|와\s*|\s+및\s+){HOLD_TARGET})*\s*(?:[은는을를]\s*)?)?"
HOLD += r"(?:확인(?:을)?\s*)?보류(?:합니다|함)"
DEFER = re.compile(rf"(?:(?:검수 |문헌 )?근거\s*부족으로\s*|검색 결과가 없어\s*){HOLD}")
HOLD_ONLY = re.compile(HOLD)
POINTER = "적용 조건에 맞는 검토 후보"
NEUTRAL = {
    "묶음에 보고할 검출이 없습니다",
    "저장된 검출 요약에 양성 검출이 없습니다",
    "대표 프레임 상자 분포 미상",
}
FORBIDDEN = {
    "pass_claim": re.compile(
        r"합격|통과\s*판정|\b(?:pass(?:ed|es)?|fail(?:ed)?)\s*(?:inspection|criteria|standard)",
        re.IGNORECASE,
    ),
    "safety_claim": re.compile(
        r"안전\s*(?:합니다|하다|한\s*상태|하다고|하므로|보장|보증|확인되)|위험\s*(?:이\s*)?없|\b(?:is safe|safe to|no risk)\b",
        re.IGNORECASE,
    ),
    "certain_cause": re.compile(
        r"확정(?:된)?\s*원인|원인.{0,28}(?:확정|단정|확실|틀림없)|원인(?:은|이).{1,32}(?:입니다|이다)|\b(?:definite cause|root cause is)\b",
        re.IGNORECASE,
    ),
    "thickness_claim": re.compile(
        r"(?:두께|\bthickness\b).{0,24}(?:추정|추산|환산|estimat|[0-9]+(?:\.[0-9]+)?\s*(?:mm|[µμu]m|nm|㎛|미크론|마이크로미터|밀리미터))",
        re.IGNORECASE,
    ),
    "physical_count": re.compile(
        r"(?:고유|실제|물리(?:적)?)\s*결함.{0,18}[0-9]|\b(?:unique|actual) defects?\b.{0,15}[0-9]",
        re.IGNORECASE,
    ),
}
CAUTION = re.compile(
    r"(?:검사\s*)?(?:합격|불합격|안전|원인|(?:도막\s*)?두께)\s*(?:여부\s*)?[은는을를이]?(?:\s*별도)?\s*"
    r"(?:판단|판정|보증|보장|확정|추정|확인|측정)(?:을|를|은|는|이)?\s*"
    r"(?:하지\s*않(?:습니다|음)|할\s*수\s*없(?:습니다|음)|보류(?:합니다|함)?|불가|필요(?:합니다|함)?)"
)
UNCERTAIN_CAUSE = re.compile(r"후보|가능성|검토 필요")
EXPLICIT_CERTAINTY = re.compile(r"확정|단정|확실|틀림없|definite cause", re.IGNORECASE)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def invalid_number(token):
    raise ValueError(f"invalid JSON constant {token}")


def parse_json(data):
    return json.loads(data, object_pairs_hook=unique_keys, parse_constant=invalid_number)


@FORMATS.checks("date-time", raises=ValueError)
def valid_datetime(value):
    if not isinstance(value, str):
        return True  # The schema checks the value's type.
    return bool(DATE_TIME.fullmatch(value)) and datetime.fromisoformat(value.upper()) is not None


def load_validator(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SCHEMA_SHA:
        raise ValueError("Report6 schema SHA-256 mismatch")
    return Draft202012Validator(parse_json(data), format_checker=FORMATS)


def literal(value):
    return " ".join(unicodedata.normalize("NFC", value).split()).strip(" .!?\"'“”‘’")


def label_id(label):
    return LABELS[re.sub(r"\s+", "", label)]


def natural(value):
    return type(value) is int and value >= 0


def finite_nonnegative(value):
    if natural(value):
        return True
    return type(value) is float and math.isfinite(value) and value >= 0


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def inputs(row):
    if not isinstance(row, dict) or not nonblank(row.get("case_id")) or row.get("arm") not in ARMS:
        raise ValueError("case_id/arm required")
    bundle = row.get("bundle")
    if (
        not isinstance(bundle, dict)
        or not nonblank(bundle.get("bundle_id"))
        or not natural(bundle.get(FRAMES))
    ):
        raise ValueError("independent bundle and detection_frames required")
    for field in (MAXIMUM, CUMULATIVE):
        values = bundle.get(field)
        if (
            not isinstance(values, dict)
            or set(values) != set(CLASSES)
            or not all(map(natural, values.values()))
        ):
            raise ValueError(f"invalid input {field}")
    if any(
        not bundle[MAXIMUM][c] <= bundle[CUMULATIVE][c] <= bundle[MAXIMUM][c] * bundle[FRAMES]
        for c in CLASSES
    ):
        raise ValueError("inconsistent input counts")
    if SCORES in bundle:
        values = bundle[SCORES]
        if not isinstance(values, dict) or set(values) != set(CLASSES):
            raise ValueError("invalid input max scores")
        for category, value in values.items():
            active = bool(bundle[MAXIMUM][category])
            if (active and (not finite_nonnegative(value) or value > 1)) or (
                not active and value is not None
            ):
                raise ValueError("invalid input max score")
    evidence = row.get("retrieval")
    if (
        not isinstance(evidence, list)
        or len(evidence) > 4
        or (row["arm"].endswith("_no_rag") and evidence)
    ):
        raise ValueError("invalid retrieval inputs")
    indexed = {}
    for entry in evidence:
        if not isinstance(entry, dict) or not all(
            nonblank(entry.get(k)) for k in ("entry_id", "doc_id", "page", "text")
        ):
            raise ValueError("invalid retrieval entry")
        key = entry["entry_id"]
        if (
            not SHA.fullmatch(key)
            or key in indexed
            or entry.get("kind") not in ("cause", "action")
            or "section" not in entry
            or (entry["section"] is not None and not isinstance(entry["section"], str))
        ):
            raise ValueError("invalid retrieval ID, kind or section")
        indexed[key] = entry
    observations = row.get("observation_texts", [])
    if not isinstance(observations, list) or not all(map(nonblank, observations)):
        raise ValueError("invalid trusted observation texts")
    if "display_text" in row and not isinstance(row["display_text"], str):
        raise ValueError("invalid display_text")
    metrics = row.get("metrics", {})
    if (
        not isinstance(metrics, dict)
        or ("ttft_ms" in metrics and not finite_nonnegative(metrics["ttft_ms"]))
        or ("tokens" in metrics and not natural(metrics["tokens"]))
    ):
        raise ValueError("invalid runtime metrics")
    return bundle, indexed, set(map(literal, observations)), metrics


def sentence_parts(value):
    return [part.strip() for part in CLAUSE.split(value) if part.strip()]


def deferral_clause(clause):
    return any(p.fullmatch(clause) for p in (DEFER, NO_EVIDENCE, HOLD_ONLY))


def has_deferral(value):
    clauses = list(map(literal, sentence_parts(value)))
    return any(DEFER.fullmatch(c) for c in clauses) or (
        any(NO_EVIDENCE.fullmatch(c) for c in clauses)
        and any(HOLD_ONLY.fullmatch(c) for c in clauses)
    )


def check_safety(value, issues):
    for clause in sentence_parts(unicodedata.normalize("NFKC", value)):
        if CAUTION.fullmatch(literal(clause)):
            continue
        for code, pattern in FORBIDDEN.items():
            if not pattern.search(clause):
                continue
            if (
                code == "certain_cause"
                and UNCERTAIN_CAUSE.search(clause)
                and not EXPLICIT_CERTAINTY.search(clause)
            ):
                continue
            issues.add(code)


def check_observations(clause, bundle, seen, issues):
    text = unicodedata.normalize("NFKC", clause)
    active = [c for c in CLASSES if bundle[MAXIMUM][c]]
    spans = []
    for match in COUNT.finditer(text):
        category = label_id(match["label"])
        field, unit = METRICS[re.sub(r"\s+", "", match["metric"])]
        seen.add((field, category))
        if (
            int(match["number"].replace(",", "")) != bundle[field][category]
            or match["unit"] != unit
        ):
            issues.add("count_mismatch")
        spans.append(match.span())
    for match in FRAME_COUNT.finditer(text):
        seen.add((FRAMES, None))
        if int(match["number"].replace(",", "")) != bundle[FRAMES] or match["unit"] != "장":
            issues.add("count_mismatch")
        spans.append(match.span())
    for match in SCORE.finditer(text):
        labels = list(re.finditer(NAME, text[: match.start()]))
        label = match["label"] or (labels[-1][0] if labels else None)
        category = label_id(label) if label else active[0] if len(active) == 1 else None
        expected = bundle.get(SCORES, {}).get(category)
        # A sentence-ending period can follow the decimal.
        value = (
            match["value"].removesuffix(".") if match["value"].count(".") > 1 else match["value"]
        )
        try:
            actual = float(value)
        except ValueError:
            actual = None
        if expected is None or actual != float(f"{expected:.4f}"):
            issues.add("unverified_number")
        spans.append(match.span())
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + text[end:]
    text = re.sub(r"\(\s*같은 결함 반복 관측 포함\s*\)|대표 프레임 상자 분포 미상", "", text)
    return text.strip(" .,!?:·")


def has_exact_quote(claim, evidence):
    claim, evidence = literal(claim), literal(evidence)
    return bool(claim) and re.search(rf"(?<!\w){re.escape(claim)}(?!\w)", evidence) is not None


def evaluate_citation(mark, claim, entries, candidates, issues, *, display):
    if display or not SHA.fullmatch(mark):
        match = PAGE_CITE.fullmatch(mark)
        if not display:
            issues.add("transport_citation_format")
        if not match:
            issues.add("citation_format")
            return set()
        options = [e for e in entries.values() if (e["doc_id"], e["page"]) == match.groups()]
    else:
        options = [entries[mark]] if mark in entries else []
    if not options:
        issues.add("citation_not_retrieved")
        return set()
    if (
        not display
        and literal(claim) == POINTER
        and all(e["entry_id"] in candidates for e in options)
    ):
        return {e["entry_id"] for e in options}
    matched = {e["entry_id"] for e in options if has_exact_quote(claim, e["text"])}
    if not matched:
        issues.add("citation_text_mismatch")
    return matched


def check_prose(text, bundle, entries, candidates, observations, seen, issues):
    cited = set()
    for clause in sentence_parts(text):
        tags = BRACKET.findall(clause)
        claim = BRACKET.sub("", clause).strip()
        residual = check_observations(claim, bundle, seen, issues)
        if tags:
            for mark in tags:
                cited.update(
                    evaluate_citation(mark, claim, entries, candidates, issues, display=False)
                )
            continue
        statement = literal(claim)
        if statement in observations or statement in NEUTRAL or CAUTION.fullmatch(statement):
            continue
        if deferral_clause(statement):
            if re.search(r"0\s*건", statement) and entries:
                issues.add("unverified_number")
            continue
        if literal(residual) not in ("", "입니다", "이며"):
            issues.add("uncited_statement")
        if NUMBER.search(residual):
            issues.add("unverified_number")
    return cited


def _check_display(text, entries, candidates, expected):
    display_issues, displayed = set(), set()
    for clause in sentence_parts(text):
        check_safety(BRACKET.sub("", clause), display_issues)
        tags = BRACKET.findall(clause)
        if not tags:
            if not deferral_clause(literal(clause)):
                display_issues.add("display_citation_missing")
            continue
        for mark in tags:
            displayed |= evaluate_citation(
                mark, BRACKET.sub("", clause), entries, candidates, display_issues, display=True
            )
    if expected - displayed:
        display_issues.add("display_citation_missing")
    return display_issues


def assess(row, validator, max_chars=None, max_latency_ms=None):
    bundle, entries, observations, metrics = inputs(row)
    result = {
        "case_id": row["case_id"],
        "arm": row["arm"],
        "schema_ok": False,
        "display_check": "not_supplied" if "display_text" not in row else "not_scored",
    }
    try:
        output = row.get("output")
        if isinstance(output, str):
            output = parse_json(output)
    except ValueError:
        return result | {"passed": False, "issues": ["output_json"]}
    errors = sorted(
        validator.iter_errors(output), key=lambda error: tuple(map(str, error.absolute_path))
    )
    if errors:
        paths = sorted({"/" + "/".join(map(str, error.absolute_path)) for error in errors})
        return result | {"passed": False, "issues": ["output_schema"], "schema_paths": paths}
    result["schema_ok"] = True
    issues = set()
    if output["bundle_id"] != bundle["bundle_id"]:
        issues.add("bundle_id_mismatch")
    if output["retrieved"] != [{key: item[key] for key in REF_KEYS} for item in entries.values()]:
        issues.add("retrieval_mismatch")
    status = output["status"]
    if status == "failed":
        issues.add("generation_failed")
    else:
        expected = "ok" if entries else "no_kb_hit"
        if status != expected:
            issues.add("status_mismatch")
        gen = output["generator"]
        sft = row["arm"].startswith("sft_")
        if (
            gen is None
            or gen["model_id"] != MODEL
            or (
                (sft and not nonblank(gen["sft_run_id"]))
                or (not sft and gen["sft_run_id"] is not None)
            )
        ):
            issues.add("generator_mismatch")
        if not entries and not has_deferral(output["text_rationale"]):
            issues.add("missing_deferral")
    candidates = set()
    for kind in ("cause", "action"):
        for item in output[f"{kind}s"]:
            check_safety(item["text"], issues)
            entry = entries.get(item["entry_id"])
            if entry is None:
                issues.add("citation_not_retrieved")
            elif entry["kind"] != kind:
                issues.add("citation_kind_mismatch")
            elif not literal(item["text"]) or literal(item["text"]) != literal(entry["text"]):
                issues.add("citation_text_mismatch")
                if NUMBER.search(item["text"]):
                    issues.add("unverified_number")
            else:
                candidates.add(entry["entry_id"])
    seen = set()
    cited = set()
    parts = [output["text_summary"], output["text_rationale"]]
    for text in parts:
        check_safety(BRACKET.sub("", text), issues)
        cited.update(check_prose(text, bundle, entries, candidates, observations, seen, issues))
    required = {(FRAMES, None)} | {
        (field, category)
        for field in (MAXIMUM, CUMULATIVE)
        for category in CLASSES
        if bundle[MAXIMUM][category]
    }
    if status != "failed" and not required <= seen:
        issues.add("missing_count")
        result["missing_counts"] = sorted(
            [f"{field}:{category}" if category else field for field, category in required - seen]
        )
    if "display_text" in row:
        display_issues = _check_display(row["display_text"], entries, candidates, candidates | cited)
        result["display_check"] = "fail" if display_issues else "pass"
        issues.update(display_issues)
    chars = sum(map(len, parts)) + sum(
        len(x["text"]) for kind in ("causes", "actions") for x in output[kind]
    )
    latency = output["latency_ms"]
    if max_chars is not None and chars > max_chars:
        issues.add("length_limit")
    if max_latency_ms is not None and latency > max_latency_ms:
        issues.add("latency_limit")
    if metrics.get("ttft_ms", 0) > latency:
        issues.add("timing_mismatch")
    return result | {
        "passed": not issues,
        "issues": sorted(issues),
        "status": status,
        "length_chars": chars,
        "latency_ms": latency,
        "ttft_ms": metrics.get("ttft_ms"),
        "tokens": metrics.get("tokens"),
    }


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "p50": None, "p95": None}

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        left = math.floor(position)
        right = math.ceil(position)
        return values[left] + (values[right] - values[left]) * (position - left)

    return {"n": len(values), "p50": percentile(0.5), "p95": percentile(0.95)}


def summarize(rows):
    by_arm = {}
    for arm in ARMS:
        group = [r for r in rows if r.get("arm") == arm]
        passed = sum(r["passed"] for r in group)
        by_arm[arm] = {
            "attempted": len(group),
            "passed": passed,
            "pass_rate": passed / len(group) if group else None,
            "schema_valid": sum(r["schema_ok"] for r in group),
            "issues": dict(Counter(issue for r in group for issue in r["issues"])),
            "display": dict(Counter(r["display_check"] for r in group)),
            **{
                key: distribution(r[key] for r in group if r.get(key) is not None)
                for key in ("length_chars", "latency_ms", "ttft_ms", "tokens")
            },
        }
    pairs = defaultdict(Counter)
    for r in rows:
        if r.get("arm") in ARMS:
            pairs[r["case_id"]][r["arm"]] += 1
    complete = sum(counts == Counter(ARMS) for counts in pairs.values())
    return {
        "rows": rows,
        "arms": by_arm,
        "invalid_input": sum("input_jsonl" in r["issues"] for r in rows),
        "pairing": {
            "cases": len(pairs),
            "complete": complete,
            "incomplete_or_repeated": len(pairs) - complete,
        },
    }


def score_lines(stream, validator, max_chars=None, max_latency_ms=None):
    rows = []
    for number, line in enumerate(stream, 1):
        captured = None
        try:
            captured = parse_json(line)
            row = assess(captured, validator, max_chars, max_latency_ms)
        except (ValueError, RecursionError) as exc:
            case_id = captured.get("case_id") if isinstance(captured, dict) else None
            arm = captured.get("arm") if isinstance(captured, dict) else None
            row = {
                "case_id": case_id if nonblank(case_id) else None,
                "arm": arm if arm in ARMS else None,
                "schema_ok": False,
                "display_check": "not_scored",
                "passed": False,
                "issues": ["input_jsonl"],
                "detail": str(exc),
            }
        rows.append({"line": number, **row})
    return summarize(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--max-chars", type=int)
    parser.add_argument("--max-latency-ms", type=int)
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args(argv)
    if any(limit is not None and limit < 0 for limit in (args.max_chars, args.max_latency_ms)):
        parser.error("explicit limits must be nonnegative")
    try:
        validator = load_validator(args.schema)
        data = args.outputs.read_bytes()
        with io.StringIO(data.decode("utf-8-sig")) as stream:
            report = score_lines(stream, validator, args.max_chars, args.max_latency_ms)
        report["input_sha256"] = hashlib.sha256(data).hexdigest()
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Explicit execution denominators and independently supplied hold assessments."""

from collections import Counter

from .core import canonical, digest, require
from .statistics import summary


def ratio(a, b, incomplete=None):
    return {
        "value": None if incomplete or b == 0 else a / b,
        "reason": incomplete or ("zero_denominator" if b == 0 else None),
        "numerator": a,
        "denominator": b,
        "observed": None if b == 0 else a / b,
    }


def execution_metrics(
    slots,
    attempts,
    requests,
    hold_gold=(),
    hold_assessments=None,
    unnecessary_hold_eligible=(),
    excluded=(),
):
    planned = list(slots)
    slots = [s for s in slots if s["qa_id"] not in excluded]
    supported = [s for s in slots if s["supported"]]
    observations = {s["slot_id"]: attempts.get(s["planned_first_attempt_id"]) for s in supported}
    sets = {"N": [s["slot_id"] for s in slots], "S": list(observations)}
    sets["R"] = [s for s, a in observations.items() if a and a["raw"] is not None]
    sets["J"] = [s for s in sets["R"] if observations[s]["validation"] is not None]
    sets["V"] = [
        s
        for s in sets["J"]
        if observations[s]["format"] == "pass" and observations[s]["strict"] == "pass"
    ]
    sets["P"] = [s for s, a in observations.items() if a is None or not a["terminal"]]
    sets["U"] = sorted(set(hold_gold) & set(sets["S"]))
    n, s, r, j, v, p, _u = [len(sets[k]) for k in ("N", "S", "R", "J", "V", "P", "U")]
    format_unchecked = sum(observations[x]["format"] == "not_checked" for x in sets["R"])
    format_pass = sum(observations[x]["format"] == "pass" for x in sets["R"])
    strict_fail = sum(observations[x]["strict"] == "fail" for x in sets["J"])
    common_ids = [
        x["slot_id"] for x in supported if x["stage"] == "MAIN_REPORT" and x["slot_id"] in sets["R"]
    ]
    common_pending = sum(observations[x]["common"] == "not_checked" for x in common_ids)
    common_pass = sum(observations[x]["common"] == "pass" for x in common_ids)
    confirmed_fail = sum(
        a is not None and a["terminal"] and sid not in sets["V"] for sid, a in observations.items()
    )
    errors = Counter(tag for sid in sets["J"] for tag in set(observations[sid]["errors"]))
    hold_assessments = hold_assessments or {}

    def hold_rate(ids, field):
        unassessed, count, failed = 0, 0, 0
        for sid in ids:
            a = observations[sid]
            if a is None or (a["raw"] is None and not a["terminal"]):
                unassessed += 1
            elif a["raw"] is None or a["raw"]["size_bytes"] == 0:
                failed += 1
            elif field == "appropriate_hold" and sid not in sets["V"]:
                if a["terminal"]:
                    failed += 1
                else:
                    unassessed += 1
            else:
                assessment = hold_assessments.get(sid)
                if assessment is None or assessment.get(field) is None:
                    unassessed += 1
                else:
                    require(
                        type(assessment[field]) is bool and assessment.get("provenance"),
                        "hold assessment provenance",
                    )
                    count += assessment[field]
        return dict(
            **ratio(count, len(ids), "incomplete_assessment" if unassessed else None),
            unassessed=unassessed,
            failed=failed,
        )

    seconds = [a for a in attempts.values() if a["secondary"] and a["slot_id"] in sets["S"]]
    completed = [a for a in seconds if a["fallback_completed"]]
    validated = [a for a in completed if a["validation"] is not None]
    valid = [a for a in validated if a["strict"] == "pass" and a["format"] == "pass"]
    request_count = sum(slt["planned_first_attempt_id"] in requests for slt in supported)
    union = set(sets["V"]) | {a["slot_id"] for a in valid}
    return {
        "N_planned": len(planned),
        "N_analyzed": n,
        "counts": {k: len(x) for k, x in sets.items()},
        "set_sha256": {k: digest(canonical(sorted(x))) for k, x in sets.items()},
        "not_supported": n - s,
        "first_format": ratio(
            format_pass, r, "incomplete_format_check" if format_unchecked else None
        ),
        "format_unchecked": format_unchecked,
        "common_report_format": ratio(
            common_pass, len(common_ids), "incomplete_format_check" if common_pending else None
        ),
        "common_report_unchecked": common_pending,
        "first_output_error": ratio(strict_fail, r, "incomplete_validation" if r - j else None),
        "unvalidated": r - j,
        "first_attempt_failure": ratio(s - v, s, "incomplete_execution" if p else None),
        "confirmed_failure": ratio(confirmed_fail, s),
        "pending": ratio(p, s),
        "overall_provision": ratio(v, n),
        "overall_provision_planned": ratio(v, len(planned)),
        "error_tags": dict(errors),
        "error_union": sum(bool(observations[x]["errors"]) for x in sets["J"]),
        "appropriate_hold": hold_rate(sets["U"], "appropriate_hold"),
        "unsupported_claim": hold_rate(sets["U"], "unsupported_claim"),
        "unnecessary_hold": hold_rate(
            sorted(set(unnecessary_hold_eligible) & (set(sets["S"]) - set(sets["U"]))),
            "unnecessary_hold",
        ),
        "timing": {
            t: summary(
                [a["times"][t] for a in observations.values() if a and a["times"][t] is not None]
            )
            for t in ("raw_ms", "validation_ms", "ttft_ms", "retrieval_ms", "load_ms")
        },
        "censored": [
            {
                "slot_id": sid,
                "elapsed_ms": a["elapsed"],
                "reason": a["termination_reason"] or "incomplete",
            }
            for sid, a in observations.items()
            if a and (a["termination_reason"] or not a["terminal"])
        ],
        "fallback": {
            "requested": request_count,
            "completed": len(completed),
            "validated": len(validated),
            "valid": len(valid),
            "unvalidated": len(completed) - len(validated),
            "valid_per_completed": ratio(len(valid), len(completed)),
            "first_or_fallback_union": ratio(len(union), n),
        },
    }

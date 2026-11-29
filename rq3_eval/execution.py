"""First-attempt/secondary state validation; observations remain independent of scores."""

from .core import (
    boolean,
    check_pending,
    integer,
    keys,
    read_ref,
    ref_schema,
    require,
    string,
    syn,
    utc,
)

TIMES = ("raw_ms", "validation_ms", "ttft_ms", "retrieval_ms", "load_ms")
EVENTS = (
    "registered",
    "started",
    "raw_received",
    "validation_completed",
    "terminated",
    "fallback_requested",
    "fallback_completed",
    "unsupported",
)


def validate_execution(records, slots, root):
    slots = {s["slot_id"]: s for s in slots}
    attempts, event_ids, fallback_requests = {}, set(), set()
    previous = None
    for e in records:
        keys(
            e,
            "schema_version event_id run_id slot_id attempt_id parent_attempt_id secondary "
            "event_type event_at prev_event_sha256 payload",
        )
        require(e["schema_version"] == "nova508.rq3.execution/v0.1", "execution version")
        syn(e["event_id"])
        syn(e["attempt_id"])
        utc(e["event_at"])
        boolean(e["secondary"])
        require(e["event_id"] not in event_ids, "duplicate execution event")
        event_ids.add(e["event_id"])
        from .core import canonical, digest

        require(e["prev_event_sha256"] == previous, "execution chain")
        previous = digest(canonical(e))
        slot = slots.get(e["slot_id"])
        require(slot is not None and slot["run_id"] == e["run_id"], "registered slot")
        require(e["event_type"] in EVENTS, "event type")
        p = e["payload"]
        keys(
            p,
            "raw_ref validation_ref termination_reason first_format_status strict_status "
            "final_common_schema_status observed_error_tags monotonic_elapsed_ms clock_session_id "
            + " ".join(TIMES),
        )
        syn(p["clock_session_id"])
        integer(p["monotonic_elapsed_ms"], 0)
        require(
            p["first_format_status"] in ("pass", "fail", "not_checked", "not_applicable")
            and p["strict_status"] in ("pass", "fail", "not_checked")
            and p["final_common_schema_status"]
            in ("pass", "fail", "not_checked", "not_applicable"),
            "validation statuses",
        )
        for field in ("raw_ref", "validation_ref"):
            ref = check_pending(p[field], ref_schema)
            if ref:
                read_ref(root, ref)
        for field in TIMES:
            check_pending(
                p[field],
                lambda x: integer(x, 0),
                na=field == "ttft_ms" and slot["arm"] == "template",
            )
            if p[field]["value"] is not None:
                require(p[field]["value"] <= p["monotonic_elapsed_ms"], "future timing")
        require(type(p["observed_error_tags"]) is list, "error tags")
        for tag in p["observed_error_tags"]:
            string(tag)
        if p["termination_reason"] is not None:
            string(p["termination_reason"])
        a = attempts.get(e["attempt_id"])
        if a is None:
            if e["secondary"]:
                parent = attempts.get(e["parent_attempt_id"])
                require(
                    parent is not None
                    and not parent["secondary"]
                    and parent["slot_id"] == e["slot_id"]
                    and parent["terminal"],
                    "secondary parent",
                )
                require(e["event_type"] == "registered", "secondary registration first")
                require(
                    e["parent_attempt_id"] in fallback_requests,
                    "secondary must follow fallback request",
                )
            else:
                require(
                    e["parent_attempt_id"] is None
                    and e["attempt_id"] == slot["planned_first_attempt_id"],
                    "one planned first attempt",
                )
                require(e["event_type"] in ("registered", "unsupported"), "registration first")
            a = {
                "slot_id": e["slot_id"],
                "secondary": e["secondary"],
                "parent": e["parent_attempt_id"],
                "started": False,
                "raw": None,
                "validation": None,
                "terminal": False,
                "unsupported": False,
                "format": "not_checked",
                "strict": "not_checked",
                "common": "not_checked",
                "elapsed": 0,
                "clock": p["clock_session_id"],
                "event_at": e["event_at"],
                "times": {t: None for t in TIMES},
                "errors": [],
                "fallback_completed": False,
                "termination_reason": None,
            }
            attempts[e["attempt_id"]] = a
        else:
            require(
                a["slot_id"] == e["slot_id"]
                and a["secondary"] == e["secondary"]
                and a["parent"] == e["parent_attempt_id"],
                "attempt identity changed",
            )
            require(e["event_type"] not in ("registered", "unsupported"), "repeat registration")
        require(
            p["clock_session_id"] == a["clock"]
            and p["monotonic_elapsed_ms"] >= a["elapsed"]
            and utc(e["event_at"]) >= utc(a["event_at"]),
            "clock mismatch/reversal",
        )
        t = e["event_type"]
        require(slot["supported"] or t == "unsupported", "unsupported cannot execute")
        require(
            not a["terminal"] or t in ("fallback_requested", "fallback_completed"),
            "already terminal",
        )
        if t == "unsupported":
            require(not slot["supported"] and p["termination_reason"], "unsupported reason")
            a["unsupported"] = a["terminal"] = True
        elif t == "started":
            require(not a["started"], "started first attempt cannot regenerate")
            a["started"] = True
        elif t == "raw_received":
            require(
                a["started"] and a["raw"] is None and p["raw_ref"]["value"] is not None,
                "raw transition",
            )
            a["raw"] = p["raw_ref"]["value"]
        elif t == "validation_completed":
            require(
                a["raw"] is not None
                and a["validation"] is None
                and p["validation_ref"]["value"]
                and p["strict_status"] in ("pass", "fail")
                and p["first_format_status"] in ("pass", "fail"),
                "validation transition",
            )
            a["validation"] = p["validation_ref"]["value"]
            a["terminal"] = True
        elif t == "terminated":
            require(a["started"] and p["termination_reason"], "termination transition")
            a["terminal"] = True
        elif t == "fallback_requested":
            require(
                a["terminal"] and not a["secondary"] and e["attempt_id"] not in fallback_requests,
                "fallback request",
            )
            fallback_requests.add(e["attempt_id"])
        elif t == "fallback_completed":
            require(
                a["secondary"]
                and a["parent"] in fallback_requests
                and a["raw"] is not None
                and not a["fallback_completed"],
                "fallback completion",
            )
            a["fallback_completed"] = True
        if a["raw"] is not None:
            require(p["raw_ref"]["value"] == a["raw"], "raw changed")
        if a["validation"] is not None:
            require(p["validation_ref"]["value"] == a["validation"], "validation changed")
        if a["raw"] is None:
            require(p["raw_ref"]["value"] is None, "raw supplied outside raw_received")
        if a["validation"] is None:
            require(p["validation_ref"]["value"] is None, "validation supplied outside completion")
        if t != "validation_completed":
            require(
                p["strict_status"] == a["strict"] and p["first_format_status"] == a["format"],
                "status without validation",
            )
        if t in ("fallback_requested", "fallback_completed"):
            require(
                p["final_common_schema_status"] == a["common"]
                and p["observed_error_tags"] == a["errors"]
                and p["termination_reason"] == a["termination_reason"],
                "fallback changed observations",
            )
        a.update(
            format=p["first_format_status"],
            strict=p["strict_status"],
            common=p["final_common_schema_status"],
            elapsed=p["monotonic_elapsed_ms"],
            event_at=e["event_at"],
            errors=p["observed_error_tags"],
            termination_reason=p["termination_reason"],
        )
        for field in TIMES:
            value = p[field]["value"]
            require(a["times"][field] is None or a["times"][field] == value, "timing changed")
            a["times"][field] = value
        times = a["times"]
        if times["raw_ms"] is not None and times["validation_ms"] is not None:
            require(times["validation_ms"] >= times["raw_ms"], "validation precedes raw completion")
        if times["ttft_ms"] is not None and times["raw_ms"] is not None:
            require(times["ttft_ms"] <= times["raw_ms"], "first token follows raw completion")
    return attempts, fallback_requests


def resumable(slots, attempts):
    return [
        s["planned_first_attempt_id"]
        for s in slots
        if s["supported"]
        and (
            s["planned_first_attempt_id"] not in attempts
            or not attempts[s["planned_first_attempt_id"]]["started"]
        )
    ]

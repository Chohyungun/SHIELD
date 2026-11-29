"""Independent hand expectations for the review supplement; no implementation imports."""

from __future__ import annotations

from llm import s1_phone_expect_p2 as phase2
from llm import s1_phone_expect_v02 as hand

# The only changed expectations among the 535 carried cases.
CHANGED = {
    "R_blocked_A2_limit_event_token": "INVALID_JSON",
    "R_blocked_snapshot_not_built_parse": "DUPLICATE_JSON_KEY",
}

# name, request ID, snapshot ID, input variant, call Ref ID, stored-event Ref ID.
ROLE_CASES = (
    ("renamed", "SYN-a17", "SYN-b39", "context", "call", "event"),
    ("malformed_call", "SYN-a17", "SYN-b39", "parse", "call", "event"),
    ("missing_request", "SYN-a17", "SYN-b39", "missing_request", "call", "event"),
    ("missing_snapshot", "SYN-a17", "SYN-b39", "missing_snapshot", "call", "event"),
    ("none_roles", None, None, "parse", "call", "event"),
    ("empty_request", "SYN-a17", "SYN-b39", "empty_request", "call", "event"),
    ("empty_snapshot", "SYN-a17", "SYN-b39", "empty_snapshot", "call", "event"),
    ("swapped_ids", "snapshot", "request", "context", "call", "event"),
    ("reserved_ids", "event", "call", "context", "call.1", "event.1"),
    ("event_suffix_collision", "event", "event.1", "context", "call", "event.2"),
    ("call_suffix_collision", "call", "call.1", "context", "call.2", "event"),
    ("same_id", "SYN-shared", "SYN-shared", "parse", "call", "event"),
)


def no_record(code, stage="parse"):
    return {"created": False, "primary_code": code, "stage": stage,
            "projection_sha256": None, "record_check": None}


def role_record(spec, *, state, stored, pins, call, artifacts):
    _, rid, sid, variant, call_id, event_id = spec
    failure = (("INPUT_INVALID", "admission") if variant == "context"
               else ("INVALID_JSON", "parse"))
    if variant in ("missing_request", "missing_snapshot"):
        failure = ("INPUT_INVALID", "admission")
    record = hand.blocked_record(result=failure, state=state, stored=stored,
                                 pins=pins, presented={"call": call})
    record["call"] = hand.ref(call_id, call)
    record["event_body"] = hand.ref(event_id, stored)
    for name, aid in (("request", rid), ("snapshot", sid)):
        data = artifacts.get(aid) if aid is not None else None
        record[name] = hand.ref(aid, data) if data is not None else None
        record[name + "_reason"] = None if data is not None else "not_provided"
    return record, {"created": True, "primary_code": failure[0], "stage": failure[1],
                    "projection_sha256": hand.projection_sha(record),
                    "record_check": {"valid": True, "primary_code": None, "stage": None}}


def snapshot_result(raw=None, code=None, stage=None):
    return {"valid": code is None, "primary_code": code, "stage": stage,
            "snapshot_sha256": hand.sha(raw) if raw is not None else None}


STORED_SNAPSHOTS = phase2.C_EVENTS
STORED_SELECTED = {
    "G-E1-001-01": "E01_STUB_n1_h0_g_missing",
    "G-E1-002-01": "E01_STUB_n0_h0_g_missing",
    "G-E1-003-01": "E01_STUB_n1_h1_g_missing",
    "G-E1-004-01": "E01_STUB_n1_h1_g_missing",
}

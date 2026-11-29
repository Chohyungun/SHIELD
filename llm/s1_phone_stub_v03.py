"""S1 stub checker successor: explicit ordering for open and closed interval bounds.

Synthetic only. The generator returns sealed raw bytes or a precondition failure; it never
rewrites sealed raw to fit a retrieval result and never calls a model.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.statement_adapter import wire_statement

STUB_SET_VERSION = "nova508.llm.s1-stub-set.v0.1"
STAGE = "stub_set"
CONTEXT_KEYS = (
    "coating_product",
    "depth_observation",
    "exposure",
    "inspection_area",
    "process_stage",
    "substrate",
)
PRECONDITION = "stub_case_precondition_failed"
SCHEMA = Path(__file__).parent / "contracts/s1_v02/stub_set.v0.1.schema.json"


def fail(code, reason, stage=STAGE):
    raise StrictFailure(code, reason, stage=stage)


def context_missing(context) -> bool:
    """True when any of the 6 context keys is absent or has a null value."""
    return any(
        type(context.get(k)) is not dict or context[k].get("value") is None for k in CONTEXT_KEYS
    )


def context_sha256(context) -> str:
    return sha(v01.canonical_bytes(context))


def _restaged(action):
    try:
        return action()
    except StrictFailure as exc:
        fail(exc.code, exc.reason)


def check_stub_set(raw: bytes, *, files: dict, app: dict) -> dict:
    """Session-start check. app = {stub_set_sha256, profile, class_map_pin}. First failure only."""
    if sha(raw) != app["stub_set_sha256"]:
        fail("BUNDLE_HASH_MISMATCH", "stub list bytes differ from the app constant")
    doc = _restaged(lambda: v02.read_json(raw))
    if _restaged(lambda: v01.canonical_bytes(doc)) != raw:
        fail("INPUT_INVALID", "stub list bytes are not canonical")
    if type(doc) is dict and doc.get("schema_version") != STUB_SET_VERSION:
        fail("UNSUPPORTED_VERSION", "unsupported stub list version")
    _restaged(lambda: v01._schema(doc, json.loads(SCHEMA.read_bytes()), STAGE))
    s = v01._plain(doc)
    if s["profile"] != app["profile"] or s["class_map_pin"] != app["class_map_pin"]:
        fail("INPUT_INVALID", "stub list profile/class map differs from the app")
    presets = {}
    for p in s["context_presets"]:
        if p["preset_id"] in {x["preset_id"] for x in presets.values()}:
            fail("INPUT_INVALID", "duplicate preset ID")
        if set(p["request_context"]) != set(CONTEXT_KEYS):
            fail("INPUT_INVALID", "preset must carry the 6 request context keys")
        if context_sha256(p["request_context"]) != p["context_sha256"]:
            fail("INPUT_INVALID", "preset context hash mismatch")
        if p["context_sha256"] in presets:
            fail("INPUT_INVALID", "duplicate preset context")
        presets[p["context_sha256"]] = p
    ids = set()
    for case in s["cases"]:
        g = case["guards"]
        if case["case_id"] in ids:
            fail("INPUT_INVALID", "duplicate case ID")
        ids.add(case["case_id"])
        if g["profile"] != s["profile"] or g["class_map_pin"] != s["class_map_pin"]:
            fail("INPUT_INVALID", "case guard profile/class map differs from the list")
        if g["detection_count_max"] is not None and g["detection_count_max"] < g["detection_count_min"]:
            fail("INPUT_INVALID", "empty detection range")
        if g["context_sha256"] is not None:
            preset = presets.get(g["context_sha256"])
            if preset is None:
                fail("INPUT_INVALID", "grounded case without a listed preset")
            if g["context_missing"] != context_missing(preset["request_context"]):
                fail("INPUT_INVALID", "grounded case context_missing differs from its preset")
            if case["behavior"] != "sealed_raw" or case["retrieval_expectation"] is None:
                fail("INPUT_INVALID", "grounded case needs sealed raw and retrieval expectation")
        elif case["retrieval_expectation"] is not None:
            fail("INPUT_INVALID", "base case cannot carry a retrieval expectation")
    for case in s["cases"]:
        ref = case["raw_output"]
        if ref is None:
            continue
        data = files.get(ref["path"])
        if data is None or sha(data) != ref["sha256"] or len(data) != ref["size_bytes"]:
            fail("BUNDLE_HASH_MISMATCH", "sealed raw file mismatch: " + case["case_id"])
    groups = {}
    for case in s["cases"]:
        g = case["guards"]
        key = (g["hold_flag"], g["context_missing"], g["context_sha256"])
        groups.setdefault(key, []).append((g["detection_count_min"], g["detection_count_max"]))
    for hold in (False, True):
        for missing in (False, True):
            ranges = sorted(groups.get((hold, missing, None), []), key=_range_key)
            if not _partition(ranges):
                fail("INPUT_INVALID", "base cases must partition detection counts")
    for key, ranges in groups.items():
        if key[2] is not None and not _disjoint(sorted(ranges, key=_range_key)):
            fail("INPUT_INVALID", "grounded case keys overlap")
    return s


def _range_key(interval):
    low, high = interval
    return low, high is None, high if high is not None else 0


def _partition(ranges) -> bool:
    nxt = 0
    for low, high in ranges:
        if nxt is None or low != nxt:
            return False
        nxt = None if high is None else high + 1
    return bool(ranges) and nxt is None


def _disjoint(ranges) -> bool:
    end = -1
    for low, high in ranges:
        if end is None or low <= end:
            return False
        end = high
    return True


def select_case(stub_set: dict, request: dict) -> dict:
    """Return {"case_id": id} or {"case_id": None, "diagnostic": "none"|"ambiguous"}.

    Uses only guards and request facts (never expected values). A grounded case whose
    context_sha256 equals the request context wins over the base case.
    """
    n = len(request["observations"])
    hold = request["hold"]["flag"]
    missing = context_missing(request["context"])
    digest = context_sha256(request["context"])

    def fits(g):
        high = g["detection_count_max"]
        return (
            g["profile"] == stub_set["profile"]
            and g["class_map_pin"] == stub_set["class_map_pin"]
            and g["detection_count_min"] <= n
            and (high is None or n <= high)
            and g["hold_flag"] == hold
            and g["context_missing"] == missing
            and g["context_sha256"] in (None, digest)
        )

    hits = [c for c in stub_set["cases"] if fits(c["guards"])]
    grounded = [c for c in hits if c["guards"]["context_sha256"] is not None]
    chosen = grounded or [c for c in hits if c["guards"]["context_sha256"] is None]
    if len(chosen) == 1:
        return {"case_id": chosen[0]["case_id"]}
    return {"case_id": None, "diagnostic": "none" if not chosen else "ambiguous"}


class RetrievalCapture:
    """Delegating port that keeps the actual retrieval result for the generation re-check."""

    def __init__(self, port):
        self.port = port
        self.manifest_sha256 = port.manifest_sha256
        self.policy = port.policy
        self.knowledge_version = port.knowledge_version
        self.entries_json = port.entries_json
        self.class_map_json = port.class_map_json
        self.result = None

    def retrieve(self, **kwargs):
        self.result = self.port.retrieve(**kwargs)
        return self.result


def retrieval_rows(retrieval: dict) -> list:
    return [
        {k: e[k] for k in ("handle", "entry_id", "entry_sha256", "applicability")}
        for e in retrieval["items"]
    ]


def generator(case: dict, raw: bytes | None, capture: RetrievalCapture | None = None):
    """Sealed raw or precondition failure (INPUT_INVALID/generation). No rewriting."""

    def generate(prompt: str):
        if case["behavior"] != "sealed_raw" or raw is None:
            raise StrictFailure("INPUT_INVALID", PRECONDITION, stage="generation")
        expected = case["retrieval_expectation"]
        if expected is not None and (
            capture is None
            or capture.result is None
            or retrieval_rows(capture.result) != expected
        ):
            raise StrictFailure("INPUT_INVALID", PRECONDITION, stage="generation")
        return raw, case["finish_reason"]

    return generate


def counter(case: dict):
    """Injected synthetic counter: input count, then output count. Not a model measurement."""
    values = iter((case["synthetic_counts"]["input"], case["synthetic_counts"]["output"]))
    return lambda _text: next(values)


def template_bytes(catalog: list, n: int, missing: bool) -> bytes:
    """C fallback template (L6): observed/empty, cause_unknown, missing/confirm_context, action_hold.
    All detection handles, no evidence handles, registered limitations."""
    handles = [f"d{i}" for i in range(n)]
    rows = [
        wire_statement(catalog, "observed" if n else "empty", detections=handles),
        wire_statement(catalog, "cause_unknown"),
        wire_statement(catalog, "missing_context" if missing else "confirm_context"),
        wire_statement(catalog, "action_hold"),
    ]
    return encoded({"statements": rows})

"""Hand expectations for package s1-phone-phase2-v0.1 (검증 규칙, condition 4).

Standard library plus the phase-1 hand module only. Never imports llm.s1_phone_contract*,
llm.s1_phone_stub, llm.s1_phone_goldens* or the adopted core. Codes, stages, case IDs and
template bytes are literals or plain string assembly. Canonical layers (knowledge, strict_core,
full_pipeline, runtime) are not asserted here; they come from core b23d8dc / 지식 모듈 adea206 calls.
"""

from __future__ import annotations

from llm import s1_phone_expect_v02 as p1

sha, dumps, det, event, snapshot = p1.sha, p1.dumps, p1.det, p1.event, p1.snapshot

QUESTION = "[합성] 검출 결과 설명 요청"
E01_MANIFEST = "07c7e9dcb0970e8d63924a4764557d840e04d54998ef1b5a39cc5085fc5e4d91"
JVM_MANIFEST = "d7bad4fc36ba782084e3fd79c179e11c67edf2052b1fdd37e265c9eef2c3ffe6"
APPROVAL = "SYN-S1-1116-fixture-approval-v1"
E01_MAP_PIN = {"name": "e01-scratch-nc1-v1", "file_sha256": p1.MAP_SHA}
JVM_MAP_PIN = {
    "name": "SYN-S1-9000-v1",
    "file_sha256": "faf5b69eddd62c9dbb5a39bf2088268b363c1257e17e06db11a74c2fe9e92e2d",
}
PROFILE = "e01_phone_demo"
CONTEXT_KEYS = (
    "coating_product",
    "depth_observation",
    "exposure",
    "inspection_area",
    "process_stage",
    "substrate",
)
EVENT_ID = "44444444-4444-4444-8444-444444444444"

# ---------------------------------------------------------------- E01 detections and contexts
# Nine detections with pairwise different values (gate: 2 and 3 detection events differ).
DETS = [det(score="0.8" + str(i), box=(str(i), "2.0", "3E+0", "4.000")) for i in range(9)]


def grid_event(n: int, hold: bool) -> bytes:
    """Stored form (no delivery key), the form the app passes (G12)."""
    reasons = ("overexposed",) if hold else ()
    return event(DETS[:n], event_id=EVENT_ID, hold=(hold, reasons), delivery=False)


def grid_snapshot(n: int, hold: bool) -> bytes:
    reasons = ("overexposed",) if hold else ()
    return snapshot(DETS[:n], event_id=EVENT_ID, hold=(hold, reasons))


def cell(value):
    return {"value": value, "origin": "human" if value is not None else "unknown"}


# Base contexts are deliberately not D presets, so base cases stay base under phase 2b.
BASE_MISSING = {k: cell("[합성] 도료 A" if k == "coating_product" else None) for k in CONTEXT_KEYS}
BASE_FULL = {k: cell("[합성] 입력값 " + k) for k in CONTEXT_KEYS}

# ---------------------------------------------------------------- stub list grid (G7/G8)


def case_id(n, hold, missing):
    count = "n4plus" if n == "4+" else f"n{n}"
    return f"E01_STUB_{count}_h{int(hold)}_c{'m' if missing else 'f'}"


def stub_grid():
    """(case_id, min, max, hold, missing, behavior). 16 sealed + 4 precondition failures."""
    out = []
    for hold in (False, True):
        for missing in (True, False):
            for n in (0, 1, 2, 3):
                out.append((case_id(n, hold, missing), n, n, hold, missing, "sealed_raw"))
            out.append((case_id("4+", hold, missing), 4, None, hold, missing, "precondition_failed"))
    return out


SELECTOR_COUNTS = (0, 1, 2, 3, 4, 9)


def selector_expectations():
    """Layer stub_selector: (n, hold, missing) -> case_id literal."""
    out = {}
    for n in SELECTOR_COUNTS:
        for hold in (False, True):
            for missing in (True, False):
                out[(n, hold, missing)] = case_id(n if n < 4 else "4+", hold, missing)
    return out


# Defective lists: selector diagnostics only (the session check would refuse these lists).
SELECTOR_DEFECTS = {
    "SEL_gap_none": {"drop": "E01_STUB_n2_h0_cm", "n": 2, "hold": False, "missing": True,
                     "expected": {"case_id": None, "diagnostic": "none"}},
    "SEL_overlap_ambiguous": {"widen": "E01_STUB_n1_h0_cm", "n": 2, "hold": False, "missing": True,
                              "expected": {"case_id": None, "diagnostic": "ambiguous"}},
}

# ---------------------------------------------------------------- stub_set layer (session start)
S = "stub_set"
STUB_SET = {
    "SS_ok": None,
    "SS_list_sha_mismatch": ("BUNDLE_HASH_MISMATCH", S),
    "SS_not_canonical": ("INPUT_INVALID", S),
    "SS_version": ("UNSUPPORTED_VERSION", S),
    "SS_schema_extra_key": ("TYPE_MISMATCH", S),
    "SS_profile": ("INPUT_INVALID", S),
    "SS_map_pin": ("INPUT_INVALID", S),
    "SS_case_guard_profile": ("INPUT_INVALID", S),
    "SS_duplicate_case_id": ("INPUT_INVALID", S),
    "SS_raw_sha": ("BUNDLE_HASH_MISMATCH", S),
    "SS_raw_missing": ("BUNDLE_HASH_MISMATCH", S),
    "SS_gap": ("INPUT_INVALID", S),
    "SS_overlap": ("INPUT_INVALID", S),
    "SS_closed_upper": ("INPUT_INVALID", S),
    "SS_precondition_with_raw": ("TYPE_MISMATCH", S),
    "SS_base_with_retrieval": ("INPUT_INVALID", S),
    "SS_duplicate_json_key": ("DUPLICATE_JSON_KEY", S),
}

# ---------------------------------------------------------------- C produced events (G12)
C_EVENTS = {
    "G-E1-001-01": (
        '{"event_id":"9e79b128-7faa-5416-bcfb-17c764cd979e","hold":{"flag":false,"reasons":[]},'
        '"observations":[{"bbox_xywh":[10.1235,20.0004,30.5555,40.0004],"category_id":302,'
        '"class_index":0,"detection_index":0,"score":0.875}]}'
    ),
    "G-E1-002-01": (
        '{"event_id":"e3cb2cd7-67f7-5c51-82a5-46f07ba90214","hold":{"flag":false,"reasons":[]},'
        '"observations":[]}'
    ),
    "G-E1-003-01": (
        '{"event_id":"adfea5ec-8763-50ad-a110-ed081f6c576b","hold":{"flag":true,'
        '"reasons":["overexposed"]},"observations":[{"bbox_xywh":[10.1235,20.0004,30.5555,'
        '40.0004],"category_id":302,"class_index":0,"detection_index":0,"score":0.875}]}'
    ),
    "G-E1-004-01": (
        '{"event_id":"f95c2cff-1196-5018-bdfb-d0513e635722","hold":{"flag":true,'
        '"reasons":["camera_error"]},"observations":[{"bbox_xywh":[10.1235,20.0004,30.5555,'
        '40.0004],"category_id":302,"class_index":0,"detection_index":0,"score":0.875}]}'
    ),
}
C_SELECTED = {
    "G-E1-001-01": "E01_STUB_n1_h0_cm",
    "G-E1-002-01": "E01_STUB_n0_h0_cm",
    "G-E1-003-01": "E01_STUB_n1_h1_cm",
    "G-E1-004-01": "E01_STUB_n1_h1_cm",
}

# ---------------------------------------------------------------- template (C fallback, L6)
CATALOG_TEXT = {
    "observed": ("observations", "observation", "검출 항목은 원본 관찰 표를 확인해야 합니다.",
                 ["snapshot_rendered_by_c"]),
    "empty": ("observations", "observation", "검출 없음.", ["not_a_normality_verdict"]),
    "cause_unknown": ("causes", "abstention", "미상", ["cause_unconfirmed"]),
    "missing_context": ("checks", "check", "미입력 검사 조건을 확인해 주세요.", ["context_missing"]),
    "confirm_context": ("checks", "check", "입력한 검사 조건이 맞는지 확인해 주세요.",
                        ["input_confirmation_not_diagnosis"]),
    "action_hold": ("actions", "abstention", "보류", ["action_deferred"]),
}


def statement(key, detections=()):
    section, assertion, text, limits = CATALOG_TEXT[key]
    return {
        "assertion": assertion,
        "detection_handles": list(detections),
        "evidence_handles": [],
        "limitation_codes": list(limits),
        "section": section,
        "text": text,
    }


def template(n: int, missing: bool) -> bytes:
    """Base 4 statements: observed/empty, cause_unknown, missing/confirm_context, action_hold."""
    first = statement("observed", [f"d{i}" for i in range(n)]) if n else statement("empty")
    third = statement("missing_context" if missing else "confirm_context")
    return dumps({"statements": [first, statement("cause_unknown"), third, statement("action_hold")]})


# ---------------------------------------------------------------- local_record (attempt path)
L = "local_record"
LOCAL_RECORD = {
    "R2_completed_n1": None,
    "R2_completed_n0_full": None,
    "R2_failed_precondition_n4": None,
    "R2_failed_strict_json": None,
    "R2_cancelled_before": None,
    "R2_cancelled_after_output": None,
    "R2_failed_timeout": None,
    "R2_neg_failed_with_draft": ("INPUT_INVALID", L),
    "R2_neg_cancel_with_validation": ("INPUT_INVALID", L),
    "R2_neg_validator_mismatch": ("INPUT_INVALID", L),
    "R2_neg_finish_without_raw": ("INPUT_INVALID", L),
    "R2_neg_raw_without_finish": ("INPUT_INVALID", L),
    "R2_neg_output_only_tokens": ("INPUT_INVALID", L),
    "R2_neg_attempt_null_reason": ("INPUT_INVALID", L),
    "R2_neg_draft_tamper": ("BUNDLE_HASH_MISMATCH", L),
    "R2_neg_terminal_state": ("INPUT_INVALID", L),
}

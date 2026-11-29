"""Hand expectations for package s1-phone-phase2-v0.2 (검증 규칙 §2, grounded app cases).

Standard library plus the earlier hand modules only. Case IDs, codes, stages and the
context_missing of each preset are literals. Grounded raw and full-path results are canonical
(core analyze on the D-loaded E01 port) and are not asserted here.
"""

from __future__ import annotations

from llm import s1_phone_expect_p2 as p2

PRESET_IDS = {
    "full": "E01-full",
    "partial": "E01-partial",
    "missing": "E01-missing",
    "mismatch": "E01-mismatch",
    "full_depth": "E01-full_depth",
}
# Gate §2.5: a preset without depth_observation leaves a context key null, so it is "missing".
PRESET_MISSING = {
    "full": True,
    "partial": True,
    "missing": True,
    "mismatch": True,
    "full_depth": False,
}


def grounded_id(n: int, hold: bool, preset: str) -> str:
    return f"E01_STUB_n{n}_h{int(hold)}_g_{preset}"


def grounded_grid():
    """(case_id, n, hold, preset): detections 0~3 x hold x 5 presets = 40."""
    return [
        (grounded_id(n, hold, preset), n, hold, preset)
        for preset in PRESET_IDS
        for hold in (False, True)
        for n in (0, 1, 2, 3)
    ]


def selector_expectations():
    """(n, hold, preset) -> case_id. 4 or more detections fall back to the base precondition case."""
    out = {}
    for preset in PRESET_IDS:
        for hold in (False, True):
            for n in (0, 1, 2, 3, 4):
                out[(n, hold, preset)] = (
                    grounded_id(n, hold, preset)
                    if n < 4
                    else p2.case_id("4+", hold, PRESET_MISSING[preset])
                )
    return out


# Contexts that are close to a preset but not equal: the base case must be chosen.
NEAR_MISS = {
    "SELG_near_trailing_space": ("full", "substrate", "SYN-steel ", p2.case_id(1, False, True)),
    "SELG_near_other_depth": ("full_depth", "depth_observation", "SYN-depth-2", p2.case_id(1, False, False)),
    "SELG_near_extra_value": ("partial", "exposure", "SYN-dry", p2.case_id(1, False, True)),
}

S = "stub_set"
STUB_SET = {
    "SSG_ok": None,
    "SSG_preset_hash_mismatch": ("INPUT_INVALID", S),
    "SSG_duplicate_preset_context": ("INPUT_INVALID", S),
    "SSG_preset_missing_key": ("TYPE_MISMATCH", S),
    "SSG_grounded_without_preset": ("INPUT_INVALID", S),
    "SSG_grounded_missing_flag": ("INPUT_INVALID", S),
    "SSG_grounded_overlap": ("INPUT_INVALID", S),
    "SSG_grounded_no_expectation": ("INPUT_INVALID", S),
    "SSG_grounded_precondition": ("INPUT_INVALID", S),
    # B3 (mutation gaps): each defect is consistent elsewhere, so only the named rule can reject it.
    "SSG_profile_consistent": ("INPUT_INVALID", S),
    "SSG_map_pin_consistent": ("INPUT_INVALID", S),
    "SSG_preset_hash_consistent": ("INPUT_INVALID", S),
    "SSG_empty_interval": ("INPUT_INVALID", S),
}

# B3 (mutation gap): a listed case with unequal synthetic counts; the stub counter yields input first.
COUNTS_CASE = grounded_id(1, False, "full")
COUNTS = {"APPC_counts_distinct": {"input": 12, "output": 7}}

# Generation re-check: the sealed retrieval expectation differs from the actual retrieval.
# The stub must fail the precondition (never rewrite the sealed raw).
RECHECK_CASE = grounded_id(1, False, "full")
RECHECK = {
    "RCG_entry_sha_changed": ("INPUT_INVALID", "generation"),
    "RCG_applicability_changed": ("INPUT_INVALID", "generation"),
    "RCG_item_missing": ("INPUT_INVALID", "generation"),
    "RCG_item_extra": ("INPUT_INVALID", "generation"),
}

L = "local_record"
LOCAL_RECORD = {
    "R3_completed_grounded_full_n1": None,
    "R3_completed_grounded_depth_n2": None,
    "R3_failed_recheck": None,
}

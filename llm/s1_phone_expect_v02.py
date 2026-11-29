"""Hand expectations for package s1-phone-phase1-v0.2 (검증 규칙, condition 4).

Standard library only. This module never imports llm.s1_phone_contract*, llm.s1_phone_goldens*
or the adopted core; a test runs it with those modules blocked. Snapshot and canonical bytes are
string literals or plain string concatenation, codes and stages are literals, and blocked records
are assembled field by field from the gate G5 table. Inputs that only an oracle decides (core
parse codes, D canonical) are not asserted here.
"""

from __future__ import annotations

import hashlib
import json

EVENT_ID = "11111111-1111-4111-8111-111111111111"
EVENT_ID2 = "a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d"
REQUEST_ID = "22222222-2222-4222-8222-222222222222"
OTHER_UUID = "33333333-3333-4333-8333-333333333333"
UPPER_PARENT = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"
UPPER_REQUEST = "BBBBBBBB-BBBB-4BBB-8BBB-BBBBBBBBBBBB"
MAP_NAME = "e01-scratch-nc1-v1"
MAP_SHA = "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"
CREATED_AT = "2026-11-16T00:00:00.000000Z"
QUESTION = "[합성] 단위 입력"
PROMPT_BYTES = "[합성] 단위 prompt".encode()
REASON_TEXT = "[합성] 대조하지 않는 사유 문장"
UNIT_MAP = [{"category_id": 302, "class_index": 0}]
CONTEXT_KEYS = (
    "substrate",
    "coating_product",
    "inspection_area",
    "exposure",
    "process_stage",
    "depth_observation",
)
INPUT_REFS = ("call", "request", "snapshot")
EXECUTION_REFS = ("retrieval", "prompt", "raw_output", "attempt", "validation", "draft")
A = "admission"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def dumps(value) -> bytes:
    """Plain sorted compact JSON. Only used for objects without float lexemes."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def controls(class_map=UNIT_MAP, version=MAP_NAME):
    return {"class_map": class_map, "class_map_version": version}


# ---------------------------------------------------------------- events and snapshots

V01_BOX = ("-0.0", "2.0", "3E+0", "4.000")
NEW_BOX = ("1.5", "2.0", "3E+0", "4.000")


def det(score="0.750", box=NEW_BOX, ci="0", cat="302", extra=""):
    return {"score": score, "box": tuple(box), "ci": ci, "cat": cat, "extra": extra}


def _event_det(d):
    text = (
        '{"class_index":'
        + d["ci"]
        + ',"category_id":'
        + d["cat"]
        + ',"score":'
        + d["score"]
        + ',"bbox_xywh":['
        + ",".join(d["box"])
        + "]"
    )
    return text + ("," + d["extra"] if d["extra"] else "") + "}"


def _snap_det(i, d):
    return (
        '{"bbox_xywh":['
        + ",".join(d["box"])
        + '],"category_id":'
        + d["cat"]
        + ',"class_index":'
        + d["ci"]
        + ',"detection_index":'
        + str(i)
        + ',"score":'
        + d["score"]
        + "}"
    )


def event(
    dets,
    *,
    event_id=EVENT_ID,
    hold=(False, ()),
    hold_obj=None,
    schema="nova508.inspection_event.v0.2",
    map_version=MAP_NAME,
    delivery=True,
    drop=(),
):
    """Synthetic E-shaped event bytes. Same construction as the v0.1 producer's synthetic_event."""
    base = {
        "schema_version": schema,
        "event_id": event_id,
        "data_origin": "synthetic",
        "site": {"site_id": "SYN-L-phase1", "kind": "virtual"},
        "device": {"device_id": "SYN-L-unit", "model": None, "app_version": "SYN-phase1"},
        "capture": {
            "captured_at": "2026-11-16T00:00:00.000000Z",
            "source": "synthetic",
            "time_basis": "synthetic",
            "zone_id": "SYN-zone",
            "source_ref": "SYN-frame",
        },
        "image": {
            "sha256": sha(b"synthetic-image-metadata-only"),
            "width": 640,
            "height": 480,
            "content_type": "image/jpeg",
            "bytes": 1234,
        },
        "model": {
            "model_id": "SYN-no-model",
            "model_version": "SYN-phase1",
            "artifact_sha256": sha(b"synthetic-no-model-execution"),
            "precision": "fp32",
            "input_size": [640, 640],
            "runtime": "synthetic",
            "delegate": "cpu",
            "class_map_version": map_version,
        },
        "postprocess": {"score_threshold": 0, "nms_iou": 1, "max_det": 300},
        "hold": hold_obj if hold_obj is not None else {"flag": hold[0], "reasons": list(hold[1])},
        "transfer": {"policy": "metadata", "uploads": []},
        "delivery": {"attempt": 1, "mode": "realtime", "sent_at": None},
    }
    if not delivery:
        del base["delivery"]
    for key in drop:
        del base[key]
    return dumps(base)[:-1] + b',"detections":[' + ",".join(map(_event_det, dets)).encode() + b"]}"


def snapshot(dets, *, event_id=EVENT_ID, hold=(False, ())):
    reasons = ",".join('"' + r + '"' for r in hold[1])
    return (
        '{"event_id":"'
        + event_id
        + '","hold":{"flag":'
        + ("true" if hold[0] else "false")
        + ',"reasons":['
        + reasons
        + ']},"observations":['
        + ",".join(_snap_det(i, d) for i, d in enumerate(dets))
        + "]}"
    ).encode()


def v01_det(score="0.750", x="-0.0", ci="0"):
    return det(score=score, box=(x, *V01_BOX[1:]), ci=ci)


def v01_event(count=1, hold=False, **kw):
    return event([v01_det(**kw)] * count, hold=(hold, ("overexposed",) if hold else ()))


def v01_snapshot(count=1, hold=False, **kw):
    return snapshot([v01_det(**kw)] * count, hold=(hold, ("overexposed",) if hold else ()))


LIMIT_SCORE_64 = "0.75" + "0" * 60
LIMIT_SCORE_65 = "0.75" + "0" * 61
D0 = det()
MULTI = [
    det("0.9", ("0", "1.25", "10", "20")),
    det("0.750", ("1", "2.5", "3.0", "4E+1")),
    det("1E-1", ("100.125", "200", "5", "6.5")),
]
BIG_MAP = UNIT_MAP + [{"category_id": 2147483647, "class_index": 100000}]


def snapshot_cases():
    """Layer snapshot: event bytes, controls, (code, stage) or None, snapshot bytes or None."""
    out = []

    def add(cid, raw, result, snap, *, ctl=None, parent=None, source="manual_literal"):
        out.append(
            {
                "case_id": cid,
                "event": raw,
                "controls": ctl or controls(),
                "result": result,
                "snapshot": snap,
                "mutation_of": parent,
                "source": source,
            }
        )

    carried = "carried_v0.1+manual_literal"
    for n in range(4):
        for held in (False, True):
            add(
                f"SNAP_E01_{n}_hold_{int(held)}",
                v01_event(n, held),
                None,
                v01_snapshot(n, held),
                source=carried,
            )
    for label, kw in [
        ("integer_negative_zero", {"ci": "-0"}),
        ("float_spelling", {"score": "7.5E-1"}),
        ("negative_xy_E_tolerance", {"x": "-0.25"}),
    ]:
        add("SNAP_" + label, v01_event(**kw), None, v01_snapshot(**kw), source=carried)
    add("SNAP_four_detections_snapshot_only", v01_event(4), None, v01_snapshot(4), source=carried)
    base = v01_event()
    for label, raw, code in [
        ("whitespace", b" \n" + base.replace(b",", b", ") + b"\n", None),
        ("excluded_capture", base.replace(b"SYN-frame", b"SYN-other-frame"), None),
        ("score_outside", base.replace(b"0.750", b"1.001"), "INPUT_INVALID"),
        ("class_decimal", base.replace(b'"class_index":0', b'"class_index":0.0'), "TYPE_MISMATCH"),
        ("class_bool", base.replace(b'"class_index":0', b'"class_index":true'), "TYPE_MISMATCH"),
        ("class_upper", base.replace(b'"class_index":0', b'"class_index":100001'), "INPUT_INVALID"),
        (
            "category_int32",
            base.replace(b'"category_id":302', b'"category_id":2147483648'),
            "INPUT_INVALID",
        ),
        (
            "integer_overflow",
            base.replace(b'"category_id":302', b'"category_id":9007199254740992'),
            "TYPE_MISMATCH",
        ),
        ("hold_contradiction", base.replace(b'"flag":false', b'"flag":true'), "INPUT_INVALID"),
    ]:
        add(
            "SNAP_" + label,
            raw,
            (code, "snapshot") if code else None,
            None if code else v01_snapshot(),
            parent="SNAP_E01_1_hold_0",
            source=carried,
        )

    e2 = {"event_id": EVENT_ID2}
    two_reasons = (True, ("overexposed", "blur"))
    bad = lambda code: (code, "snapshot")
    add("S2_event_id_lower_hex", event([D0], **e2), None, snapshot([D0], **e2))
    p = "S2_event_id_lower_hex"
    add("S2_multi_distinct_3", event(MULTI, **e2), None, snapshot(MULTI, **e2), parent=p)
    add(
        "S2_multi_distinct_hold",
        event(MULTI, hold=two_reasons, **e2),
        None,
        snapshot(MULTI, hold=two_reasons, **e2),
        parent=p,
    )
    add(
        "S2_hold_two_unsorted",
        event([D0], hold=two_reasons, **e2),
        None,
        snapshot([D0], hold=two_reasons, **e2),
        parent=p,
    )
    for cid, kw, result in [
        ("S2_hold_duplicate", {"hold": (True, ("blur", "blur"))}, bad("INPUT_INVALID")),
        ("S2_hold_unregistered", {"hold": (True, ("SYN-unknown",))}, bad("INPUT_INVALID")),
        ("S2_hold_missing_reasons", {"hold_obj": {"flag": False}}, bad("TYPE_MISMATCH")),
        ("S2_event_version", {"schema": "nova508.inspection_event.v0.1"}, bad("UNSUPPORTED_VERSION")),
        ("S2_projection_missing", {"drop": ("model",)}, bad("INPUT_INVALID")),
    ]:
        add(cid, event([D0], **e2, **kw), result, None, parent=p)
    add(
        "S2_event_id_upper",
        event([D0], event_id=EVENT_ID2.upper()),
        bad("UNKNOWN_ID"),
        None,
        parent=p,
    )
    add("S2_map_mismatch_in_range", event([det(cat="303")], **e2), bad("INPUT_INVALID"), None, parent=p)
    big = det(ci="100000", cat="2147483647")
    add(
        "S2_map_upper_accept",
        event([big], **e2),
        None,
        snapshot([big], **e2),
        ctl=controls(BIG_MAP),
        parent=p,
    )
    add(
        "S2_map_class_upper_reject",
        event([D0], **e2),
        bad("INPUT_INVALID"),
        None,
        ctl=controls(UNIT_MAP + [{"category_id": 302, "class_index": 100001}]),
        parent=p,
    )
    add(
        "S2_map_category_upper_reject",
        event([D0], **e2),
        bad("INPUT_INVALID"),
        None,
        ctl=controls(UNIT_MAP + [{"category_id": 2147483648, "class_index": 1}]),
        parent=p,
    )
    add(
        "S2_map_version_mismatch",
        event([D0], **e2),
        bad("INPUT_INVALID"),
        None,
        ctl=controls(version="e01-scratch-nc1-v2"),
        parent=p,
    )
    for cid, d, result in [
        ("S2_bbox_three", det(box=NEW_BOX[:3]), bad("TYPE_MISMATCH")),
        ("S2_bbox_five", det(box=NEW_BOX + ("5",)), bad("TYPE_MISMATCH")),
        ("S2_detection_extra_key", det(extra='"track_id":1'), bad("TYPE_MISMATCH")),
        ("S2_w_zero", det(box=("1.5", "2.0", "0", "4.000")), bad("INPUT_INVALID")),
        ("S2_h_zero", det(box=("1.5", "2.0", "3E+0", "0.0")), bad("INPUT_INVALID")),
        ("S2_x_at_tolerance", det(box=("-0.5", "2.0", "3E+0", "4.000")), None),
        (
            "S2_x_below_tolerance_decimal",
            det(box=("-0.50000000000000001", "2.0", "3E+0", "4.000")),
            bad("INPUT_INVALID"),
        ),
        ("S2_score_above_one_decimal", det(score="1.00000000000000001"), bad("INPUT_INVALID")),
        (
            "S2_bbox_int_over_2p53",
            det(box=("1.5", "2.0", "9007199254740992", "4.000")),
            bad("TYPE_MISMATCH"),
        ),
        ("S2_bbox_float_large", det(box=("1.5", "2.0", "9007199254740992.0", "4.000")), None),
        ("S2_limit_token_64", det(score=LIMIT_SCORE_64), None),
        ("S2_limit_token_65", det(score=LIMIT_SCORE_65), ("INVALID_JSON", "parse")),
        ("S2_limit_exp_4", det(score="1E-9999"), None),
        ("S2_limit_exp_5", det(score="1E-10000"), ("INVALID_JSON", "parse")),
    ]:
        add(cid, event([d], **e2), result, None if result else snapshot([d], **e2), parent=p)
    add(
        "S2_stored_form_no_delivery",
        event([D0], delivery=False, **e2),
        None,
        snapshot([D0], **e2),
        parent=p,
    )
    held = (True, ("blur",))
    add(
        "S2_stored_form_no_delivery_hold",
        event(MULTI[:2], hold=held, delivery=False, **e2),
        None,
        snapshot(MULTI[:2], hold=held, **e2),
        parent=p,
    )
    return out


# ---------------------------------------------------------------- admission

STORED_EVENT = v01_event()
NEGATIVE_XY_EVENT = v01_event(x="-0.25")
LIMIT_EVENT = v01_event(score=LIMIT_SCORE_65)
STORED_FORM_EVENT = event([v01_det()], delivery=False)
BASE_SNAPSHOT = v01_snapshot()
CONTEXT_CHARS = {
    "u00a0": (" ", ("INPUT_INVALID", A)),
    "u001c": ("\u001c", ("INPUT_INVALID", A)),
    "u0085": ("\u0085", ("INPUT_INVALID", A)),
    "u3000": ("　", ("INPUT_INVALID", A)),
    "u200b": ("​", None),
    "u180e": ("᠎", None),
    "ufeff": ("﻿", None),
}
TRUSTED_FIELDS = (
    ("bundle_pin", "manifest_sha256"),
    ("bundle_pin", "approval_policy_ref"),
    ("class_map_pin", "name"),
    ("class_map_pin", "file_sha256"),
    ("generation_pin", "policy_sha256"),
    ("generation_pin", "support_ledger_sha256"),
    ("retrieval_pin", "config_sha256"),
    ("fixture_pin", "manifest_sha256"),
    ("fixture_pin", "case_id"),
)


def unit_pins():
    """Unit equality controls (same as v0.1), not D bundle/policy/support deployment pins."""

    def control(name):
        return sha(dumps({"purpose": "phase1_unit_control_not_deployment", "name": name}))

    return {
        "bundle_pin": {
            "manifest_sha256": control("bundle-metadata"),
            "approval_policy_ref": "SYN-unit-equality-only",
            "purpose": "phone_distribution",
            "allow_synthetic": True,
        },
        "class_map_pin": {"name": MAP_NAME, "file_sha256": MAP_SHA},
        "generation_pin": {
            "schema": "nova508.llm.statement-s1.v1",
            "policy_sha256": control("generation-metadata"),
            "support_ledger_sha256": control("support-metadata"),
        },
        "retrieval_pin": {
            "schema": "nova508.llm.synthetic-retrieval.v2",
            "config_sha256": control("retrieval-metadata"),
            "common_concepts": ["GEN"],
        },
        "fixture_pin": {
            "manifest_sha256": control("selector-metadata"),
            "case_id": "SYN-unit-control-only",
        },
    }


ADMISSION = {
    # carried from s1-phone-phase1-v0.1 (same ID, same first code and stage)
    "ADM_valid": None,
    "ADM_parent_self": ("CROSS_REQUEST_REF", A),
    "ADM_reuse": ("UNKNOWN_ID", A),
    "ADM_version": ("UNSUPPORTED_VERSION", A),
    "ADM_extra_key": ("TYPE_MISMATCH", A),
    "ADM_missing_ref": ("INPUT_INVALID", A),
    "ADM_bytes_tamper": ("BUNDLE_HASH_MISMATCH", A),
    "ADM_size_tamper": ("BUNDLE_HASH_MISMATCH", A),
    "ADM_snapshot_tamper": ("SNAPSHOT_HASH_MISMATCH", A),
    "ADM_request_float_rewrite": ("NUMERIC_REWRITE", A),
    "ADM_request_cross_id": ("CROSS_REQUEST_REF", A),
    "ADM_request_hold_rewrite": ("HOLD_RELEASE", A),
    "ADM_context_fabricated": ("INPUT_INVALID", A),
    "ADM_pin_mismatch": ("BUNDLE_HASH_MISMATCH", A),
    "ADM_inner_generation_pin": ("BUNDLE_HASH_MISMATCH", A),
    "ADM_negative_xy": ("INPUT_INVALID", A),
    "ADM_keys_before_bytes": ("TYPE_MISMATCH", A),
    "ADM_artifact_before_snapshot": ("BUNDLE_HASH_MISMATCH", A),
    "ADM_snapshot_before_pin": ("SNAPSHOT_HASH_MISMATCH", A),
    "ADM_duplicate_call": ("DUPLICATE_JSON_KEY", "parse"),
    # new in p1-v0.2
    "A2_snapshot_iso_value": ("SNAPSHOT_HASH_MISMATCH", A),
    "A2_snapshot_iso_event_id": ("SNAPSHOT_HASH_MISMATCH", A),
    **{f"A2_trusted_{p}_{f}": ("BUNDLE_HASH_MISMATCH", A) for p, f in TRUSTED_FIELDS},
    "A2_event_same_length": ("BUNDLE_HASH_MISMATCH", A),
    "A2_request_same_length": ("BUNDLE_HASH_MISMATCH", A),
    "A2_order_parent_self_vs_reuse": ("CROSS_REQUEST_REF", A),
    "A2_order_keys_vs_version": ("TYPE_MISMATCH", A),
    "A2_order_event_tamper_vs_request_missing": ("BUNDLE_HASH_MISMATCH", A),
    "A2_order_event_missing_vs_request_tamper": ("INPUT_INVALID", A),
    "A2_order_schema_vs_artifact": ("TYPE_MISMATCH", A),
    "A2_order_call_canonical_vs_artifact": ("INPUT_INVALID", A),
    "A2_schema_purpose": ("TYPE_MISMATCH", A),
    "A2_schema_artifact_id": ("TYPE_MISMATCH", A),
    "A2_parent_upper_uuid": ("UNKNOWN_ID", A),
    "A2_request_id_upper": ("UNKNOWN_ID", A),
    "A2_call_noncanonical": ("INPUT_INVALID", A),
    "A2_request_noncanonical": ("INPUT_INVALID", A),
    "A2_request_key_order": ("INPUT_INVALID", A),
    "A2_request_lone_surrogate": ("INVALID_JSON", A),
    **{f"A2_context_{k}": v[1] for k, v in CONTEXT_CHARS.items()},
    "A2_limit_event_token": ("INVALID_JSON", "parse"),
    "A2_limit_call_depth": ("INVALID_JSON", "parse"),
    "A2_envelope_v01": ("UNSUPPORTED_VERSION", A),
    "A2_stored_form_no_delivery": None,
}


def admission_expectations():
    """{case_id: {valid, primary_code, stage, snapshot_sha256}} from the literal table above."""
    out = {}
    for cid, result in ADMISSION.items():
        out[cid] = {
            "valid": result is None,
            "primary_code": result[0] if result else None,
            "stage": result[1] if result else None,
            "snapshot_sha256": sha(BASE_SNAPSHOT) if result is None else None,
        }
    return out


# ---------------------------------------------------------------- json_parse and integers

# (case_id, raw, canonical bytes | "INVALID_JSON" canonical failure | None = parse oracle only)
JSON_CARRIED = [
    ("JSON_numbers", b'{"b":0.750,"a":-0}', b'{"a":-0,"b":0.750}'),
    ("JSON_unicode", '{"b":"한글/\\n","a":true}'.encode(), '{"a":true,"b":"한글/\\n"}'.encode()),
    ("JSON_null", b"null", b"null"),
    ("JSON_duplicate", b'{"a":1,"a":1}', None),
    ("JSON_nested_before_outer", b'{"a":0,"a":1,"n":{"b":0,"b":1}}', None),
    ("JSON_outer_after_nested", b'{"a":0,"n":{"b":0},"a":1}', None),
    ("JSON_nonfinite_before_close", b'{"a":0,"a":1,"n":NaN}', None),
    ("JSON_syntax_before_close", b'{"a":0,"a":1,}', None),
    ("JSON_closed_duplicate_before_tail", b'{"a":0,"a":1} trailing', None),
    ("JSON_closed_duplicate_before_nan", b'[{"a":0,"a":1},NaN]', None),
    ("JSON_utf8_before_duplicate", b'{"a":0,"a":1,"b":"\xff"}', None),
    ("JSON_nan", b"NaN", None),
    ("JSON_infinity", b"Infinity", None),
    ("JSON_minus_infinity", b"-Infinity", None),
    ("JSON_trailing", b"{} {}", None),
    ("JSON_fence", b"```json\n{}\n```", None),
    ("JSON_bom", b"\xef\xbb\xbf{}", None),
    ("JSON_large_integer_before_duplicate", b'{"n":9007199254740992,"a":0,"a":1}', None),
]
JSON_STRINGS = [
    ("J2_control_lower", b'["\\u0000\\u001F"]', b'["\\u0000\\u001f"]'),
    ("J2_short_escapes", b'["\\b\\f\\n\\r\\t\\"\\\\"]', b'["\\b\\f\\n\\r\\t\\"\\\\"]'),
    ("J2_long_to_short", b'["\\u0008\\u000a"]', b'["\\b\\n"]'),
    ("J2_del_lsep_raw", '["\x7f  "]'.encode(), '["\x7f  "]'.encode()),
    ("J2_del_lsep_escaped", b'["\\u007f\\u2028\\u2029"]', '["\x7f  "]'.encode()),
    ("J2_slash_unicode_escape", b'["\\/\\u0041\\u00e9"]', '["/Aé"]'.encode()),
    ("J2_surrogate_pair", b'["\\ud83d\\ude00"]', '["\U0001f600"]'.encode()),
    ("J2_lone_high", b'["\\ud800"]', "INVALID_JSON"),
    ("J2_lone_low", b'["\\udc00"]', "INVALID_JSON"),
    ("J2_reversed_pair", b'["\\ude00\\ud83d"]', "INVALID_JSON"),
    (
        "J2_key_order_astral",
        '{"\U0001f600":1,"":2}'.encode(),
        '{"":2,"\U0001f600":1}'.encode(),
    ),
    ("J2_closed_duplicate_then_bad_utf8", b'[{"a":0,"a":1},"\xff"]', None),
    ("J2_escaped_duplicate_key", b'{"a":0,"\\u0061":1}', None),
    ("J2_overlong_utf8", b'["\xc0\xaf"]', None),
    ("J2_utf8_surrogate", b'["\xed\xa0\x80"]', None),
    ("J2_raw_control_char", b'["\x01"]', None),
    ("J2_nbsp_between_tokens", "[1, 2]".encode(), None),
]
_nest = lambda n: b"[" * n + b"]" * n
JSON_LIMITS = [
    ("J2_depth_64", _nest(64), _nest(64)),
    ("J2_depth_65", _nest(65), ("INVALID_JSON", "parse")),
    ("J2_depth_in_string", b'["' + b"[" * 70 + b'"]', b'["' + b"[" * 70 + b'"]'),
    ("J2_number_64", b"[0." + b"1" * 62 + b"]", b"[0." + b"1" * 62 + b"]"),
    ("J2_number_65", b"[0." + b"1" * 63 + b"]", ("INVALID_JSON", "parse")),
    ("J2_integer_4301", b"[" + b"1" * 4301 + b"]", ("INVALID_JSON", "parse")),
    ("J2_integer_64_digits", b"[" + b"1" * 64 + b"]", ("TYPE_MISMATCH", "canonical")),
    ("J2_exponent_4", b"[1E+9999]", b"[1E+9999]"),
    ("J2_exponent_5", b"[1E10000]", ("INVALID_JSON", "parse")),
    ("J2_limit_before_nan", b"[NaN,1E10000]", ("INVALID_JSON", "parse")),
    ("J2_limit_before_duplicate", b'[{"a":0,"a":1},' + _nest(65) + b"]", ("INVALID_JSON", "parse")),
]
INTEGER_VALUES = [2**53 - 2, 2**53 - 1, 2**53, -(2**53 - 2), -(2**53 - 1), -(2**53), 0]


def json_expectations():
    """Manual parts only: canonical bytes/failures and full limit-case results."""
    out = {}
    for cid, _raw, canonical in JSON_CARRIED + JSON_STRINGS:
        if isinstance(canonical, bytes):
            out[cid] = {"canonical_sha256": sha(canonical), "error_detail": None}
        elif canonical == "INVALID_JSON":
            out[cid] = {
                "valid": False,
                "primary_code": "INVALID_JSON",
                "stage": "canonical",
                "canonical_sha256": None,
                "error_detail": None,
            }
    for cid, _raw, result in JSON_LIMITS:
        ok = isinstance(result, bytes)
        out[cid] = {
            "valid": ok,
            "primary_code": None if ok else result[0],
            "stage": None if ok else result[1],
            "canonical_sha256": sha(result) if ok else None,
            "error_detail": None,
        }
    return out


def integer_raw(value):
    return ('{"n":' + str(value) + "}").encode()


def integer_l_namespace(value):
    ok = abs(value) <= 2**53 - 1
    return {
        "valid": ok,
        "primary_code": None if ok else "TYPE_MISMATCH",
        "stage": None if ok else "canonical",
        "canonical_sha256": sha(integer_raw(value)) if ok else None,
    }


# ---------------------------------------------------------------- blocked and local records

BLOCKED_FROM_ADMISSION = [
    "ADM_version",
    "ADM_extra_key",
    "ADM_missing_ref",
    "ADM_bytes_tamper",
    "ADM_size_tamper",
    "ADM_snapshot_tamper",
    "ADM_request_float_rewrite",
    "ADM_request_cross_id",
    "ADM_request_hold_rewrite",
    "ADM_context_fabricated",
    "ADM_pin_mismatch",
    "ADM_inner_generation_pin",
    "ADM_negative_xy",
    "ADM_duplicate_call",
    "A2_snapshot_iso_value",
    "A2_call_noncanonical",
    "A2_limit_event_token",
    "A2_order_event_tamper_vs_request_missing",
    "A2_schema_artifact_id",
]
NOT_CREATED = ["ADM_parent_self", "ADM_reuse", "A2_parent_upper_uuid", "A2_request_id_upper"]
STORED_FOR = {"ADM_negative_xy": NEGATIVE_XY_EVENT, "A2_limit_event_token": LIMIT_EVENT}
DUPLICATE_KEY_EVENT = STORED_EVENT[:-1] + b',"hold":{"flag":false,"reasons":[]}}'
PRE_ENVELOPE = {
    "R_blocked_snapshot_not_built": (
        event([det(cat="303", box=V01_BOX)]),
        ("INPUT_INVALID", A),
    ),
    "R_blocked_snapshot_not_built_parse": (DUPLICATE_KEY_EVENT, ("DUPLICATE_JSON_KEY", "parse")),
}
# A record whose stored event body exceeds the reader cannot pass the record check: the check
# re-reads event_body for identity. Recorded as data for the gate (report 19), not hidden.
RECORD_CHECK = {
    "R_blocked_A2_limit_event_token": ("INVALID_JSON", "parse"),
    "R_blocked_snapshot_not_built_parse": ("DUPLICATE_JSON_KEY", "parse"),
}


def c_state(validator_sha):
    return {
        "request_id": REQUEST_ID,
        "parent_request_id": None,
        "event_id": EVENT_ID,
        "created_at": CREATED_AT,
        "platform": "jvm_test",
        "execution_location": "test_process",
        "validator_artifact_sha256": validator_sha,
    }


def ref(name, raw):
    return {"artifact_id": name, "sha256": sha(raw), "size_bytes": len(raw)}


def blocked_record(*, result, state, stored, pins, presented, not_built=False):
    """Gate G5 table, field by field. presented: call/request/snapshot bytes actually passed."""
    r = {
        "schema_version": "nova508.llm.analysis-local-record.v0.2",
        "request_id": state["request_id"],
        "parent_request_id": state["parent_request_id"],
        "parent_reason": "initial_attempt" if state["parent_request_id"] is None else None,
        "event_id": state["event_id"],
        "event_schema_version": "nova508.inspection_event.v0.2",
        "event_body": ref("event", stored),
        "server_body_sha256": None,
        "server_body_reason": "not_computed_offline",
        "snapshot_profile": "l-snapshot-token-preserving-v0.1",
        "created_at": state["created_at"],
        "platform": state["platform"],
        "execution_location": state["execution_location"],
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "model_sha256": None,
        "model_reason": "not_applicable_synthetic_stub",
        "validator_contract_ref": "L:b23d8dc",
        "validator_artifact_sha256": state["validator_artifact_sha256"],
        **pins,
        "attempt_version": None,
        "validation_version": None,
        "terminal_state": "blocked",
        "admission_error": {"stage": result[1], "code": result[0], "reason": REASON_TEXT},
        "fallback_signal": "blocked",
        "storage_receipt_key": state["request_id"],
    }
    for name in INPUT_REFS:
        if not_built:
            r[name], r[name + "_reason"] = None, "not_built"
        elif name in presented:
            r[name], r[name + "_reason"] = ref(name, presented[name]), None
        else:
            r[name], r[name + "_reason"] = None, "not_provided"
    for name in EXECUTION_REFS:
        r[name], r[name + "_reason"] = None, "not_run_admission_rejected"
    return r


def projection_sha(record: dict) -> str:
    shadow = json.loads(dumps(record))
    del shadow["admission_error"]["reason"]
    return sha(dumps(shadow))


def blocked_expectation(cid, record):
    check = RECORD_CHECK.get(cid)
    return {
        "created": record is not None,
        "projection_sha256": projection_sha(record) if record is not None else None,
        "record_check": None
        if record is None
        else {
            "valid": check is None,
            "primary_code": check[0] if check else None,
            "stage": check[1] if check else None,
        },
    }


def local_record_cases(base: dict, artifacts: dict):
    """Layer local_record (check). base = hand blocked record of ADM_pin_mismatch."""
    out = []
    raw = dumps(base)

    def add(cid, record, result, *, extra=None, sealed=None, raw_bytes=None):
        out.append(
            {
                "case_id": cid,
                "record": raw_bytes if raw_bytes is not None else dumps(record),
                "artifacts": {**artifacts, **(extra or {})},
                "sealed": sealed,
                "result": result,
            }
        )

    def changed(**fields):
        r = json.loads(raw)
        r.update(fields)
        return r

    L = "local_record"
    add("R_ok_base", base, None)
    add(
        "R_neg_blocked_with_prompt",
        changed(prompt=ref("prompt", PROMPT_BYTES), prompt_reason=None),
        ("INPUT_INVALID", L),
        extra={"prompt": PROMPT_BYTES},
    )
    add("R_neg_blocked_without_error", changed(admission_error=None), ("INPUT_INVALID", L))
    err = dict(base["admission_error"], stage="snapshot")
    add("R_neg_stage_enum", changed(admission_error=err), ("TYPE_MISMATCH", L))
    add("R_neg_reason_vocab", changed(prompt_reason="skipped"), ("INPUT_INVALID", L))
    call = base["call"]
    flipped = ("0" if call["sha256"][0] != "0" else "1") + call["sha256"][1:]
    add("R_neg_ref_sha", changed(call=dict(call, sha256=flipped)), ("BUNDLE_HASH_MISMATCH", L))
    add(
        "R_neg_ref_size",
        changed(call=dict(call, size_bytes=call["size_bytes"] + 1)),
        ("BUNDLE_HASH_MISMATCH", L),
    )
    stamp = ('"' + CREATED_AT + '"').encode()
    sealed = raw.replace(stamp, stamp.replace(b"000000Z", b"000001Z"))
    add("R_neg_sealed_changed", base, ("INPUT_INVALID", L), sealed=sealed)
    add("R_neg_noncanonical", base, ("INPUT_INVALID", L), raw_bytes=b" " + raw)
    add(
        "R_neg_server_body_sha",
        changed(server_body_sha256=base["event_body"]["sha256"], server_body_reason=None),
        ("TYPE_MISMATCH", L),
    )
    add("R_neg_server_body_reason", changed(server_body_reason="computed"), ("TYPE_MISMATCH", L))
    for cid, value, result in [
        ("R_neg_created_fullwidth", "２" + CREATED_AT[1:], ("TYPE_MISMATCH", L)),
        ("R_neg_created_trailing_lf", CREATED_AT + "\n", ("TYPE_MISMATCH", L)),
        ("R_neg_created_feb29_2026", "2026-02-29T00:00:00.000000Z", ("INPUT_INVALID", L)),
        ("R_ok_created_feb29_2028", "2028-02-29T00:00:00.000000Z", None),
        ("R_neg_created_second_60", "2026-11-16T00:00:60.000000Z", ("INPUT_INVALID", L)),
        ("R_neg_created_year_0000", "0000-11-16T00:00:00.000000Z", ("INPUT_INVALID", L)),
    ]:
        add(cid, changed(created_at=value), result)
    add(
        "R_neg_sha_trailing_lf",
        changed(validator_artifact_sha256=base["validator_artifact_sha256"] + "\n"),
        ("TYPE_MISMATCH", L),
    )
    body = dumps(base["event_body"])
    add(
        "R_neg_size_float_token",
        base,
        ("TYPE_MISMATCH", L),
        raw_bytes=raw.replace(body, body[:-1] + b".0}"),
    )
    add("R_neg_platform_location", changed(execution_location="app_process"), ("INPUT_INVALID", L))
    add("R_neg_event_identity", changed(event_id=OTHER_UUID), ("CROSS_REQUEST_REF", L))
    add("R_neg_receipt_key", changed(storage_receipt_key=OTHER_UUID), ("CROSS_REQUEST_REF", L))
    add(
        "R_neg_parent_self",
        changed(parent_request_id=REQUEST_ID, parent_reason=None),
        ("CROSS_REQUEST_REF", L),
    )
    add("R_neg_call_not_provided", changed(call=None, call_reason="not_provided"), ("INPUT_INVALID", L))
    add(
        "R_neg_not_built_partial",
        changed(snapshot=None, snapshot_reason="not_built"),
        ("INPUT_INVALID", L),
    )
    return out

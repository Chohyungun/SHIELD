"""[합성] Hand expectations and raw recipes. Standard library only; no implementation calls."""
import json


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def result(code=None, stage=None):
    return {"valid": code is None, "primary_code": code, "stage": stage}


def runtime(code=None, stage=None, phase=None, *, detail=None, post=False, cancel=False, assessed=True):
    checks = ["passed"] * 4 if code is None else ["not_run"] * 4
    if phase is not None:
        checks = ["passed"] * phase + ["failed"] + ["not_run"] * (3 - phase)
    return {**result(code, stage), "raw_validity": "not_assessed" if cancel else "valid" if code is None else "invalid",
            "checks": checks, "draft_present": code is None, "raw_preserved": True,
            "audit_integrity": True, "validation_present": assessed, "reason_safe": True,
            "postcheck_reason": post, "error_detail": detail,
            "generation_state": "cancelled" if cancel else "completed" if code is None else "failed"}


def normal_raw(catalog):
    rows = []
    for key in ("observed", "cause_unknown", "missing_context", "action_hold"):
        entry = next(c for c in catalog if c["key"] == key)
        rows.append({k: entry[k] for k in ("section", "assertion", "text")} |
                    {"detection_handles": ["d0"] if key == "observed" else [],
                     "evidence_handles": [], "limitation_codes": entry["limitations"]})
    return dumps({"statements": rows})


def recipes():
    out = []
    def add(cid, layer, raw, expected, **control):
        out.append({"case_id": "R4_" + cid, "layer": layer, "raw": raw,
                    "expected": expected, "control": control})
    def parse(cid, raw, code=None):
        add(cid, "core_parse", raw, result(code, "parse" if code else None))
    for kind in ("array", "object", "mixed"):
        for n in (63, 64, 65):
            raw = b"0"
            for i in range(n):
                raw = b'{"a":' + raw + b'}' if kind == "object" or kind == "mixed" and i % 2 else b'[' + raw + b']'
            parse(f"depth_{kind}_{n}", raw, "INVALID_JSON" if n > 64 else None)
    for sign in ("", "-"):
        for n in (63, 64, 65):
            parse(f"decimal_{'neg' if sign else 'pos'}_{n}", (sign + "0." + "1" * (n - 2 - len(sign))).encode(),
                  "INVALID_JSON" if n > 64 else None)
    for marker in ("e", "E"):
        for sign in ("+", "-"):
            for n in (4, 5):
                parse(f"exp_{'lower' if marker == 'e' else 'upper'}_{'pos' if sign == '+' else 'neg'}_{n}", ("1" + marker + sign + "0" * n).encode(),
                      "INVALID_JSON" if n > 4 else None)
    for n in (64, 65, 4301):
        parse(f"integer_{n}", b"9" * n, "INVALID_JSON" if n > 64 else None)
    for name, raw, code in [("brackets", b'"' + b"[" * 1100 + b'"', None),
                            ("digits", b'"' + b"9" * 4301 + b'"', None),
                            ("escaped", b'"' + b'\\"' * 80 + b'"', None),
                            ("unterminated", b'"' + b"[" * 1100, "INVALID_JSON")]:
        parse("string_" + name, raw, code)
    for name, raw, code in [
        ("utf8_limit", b"\xff" + b"9" * 65, "INVALID_JSON"),
        ("limit_nan", b"[NaN,1e00000]", "INVALID_JSON"),
        ("limit_duplicate", b'[{"a":0,"a":1},1e00000]', "INVALID_JSON"),
        ("nan_first", b'[NaN,{"a":0,"a":1}]', "NONFINITE_NUMBER"),
        ("duplicate_first", b'[{"a":0,"a":1},NaN]', "DUPLICATE_JSON_KEY"),
        ("inner_first", b'{"a":{"b":0,"b":1},"a":2}', "DUPLICATE_JSON_KEY"),
        ("malformed_long", b"1" + b"." * 64, "INVALID_JSON"),
        ("paired_boundary", b'[' * 63 + b'{"\\ud83d\\ude00":0}' + b']' * 63, None),
    ]:
        parse(name, raw, code)
    for name, raw, code, phase in [
        ("depth64", b"[" * 64 + b"0" + b"]" * 64, "TYPE_MISMATCH", 1),
        ("depth65", b"[" * 65 + b"0" + b"]" * 65, "INVALID_JSON", 0),
        ("int64", b"9" * 64, "TYPE_MISMATCH", 1),
        ("int65", b"9" * 65, "INVALID_JSON", 0),
        ("exp4", b"1e0000", "TYPE_MISMATCH", 1),
        ("exp5", b"1e00000", "INVALID_JSON", 0),
        ("int4301", b"9" * 4301, "INVALID_JSON", 0),
        ("depth1100", b"[" * 1100 + b"0" + b"]" * 1100, "INVALID_JSON", 0),
    ]:
        add("raw_" + name, "core_runtime", raw, runtime(code, "parse" if phase == 0 else "validation", phase))
    for phase in range(4):
        add(f"fault_phase_{phase}", "core_runtime", b"{}", runtime("ADAPTER_FAILURE", "validation", phase),
            fault="RuntimeError", phase=phase)
    for kind, code in [("ValueError", "ADAPTER_FAILURE"), ("RecursionError", "ADAPTER_FAILURE"),
                       ("TimeoutError", "TIMEOUT"), ("MemoryError", "OOM"), ("InterruptedError", "INTERRUPTED")]:
        add("fault_" + kind, "core_runtime", b"{}", runtime(code, "validation", 3), fault=kind, phase=3)
    add("fault_after_checks", "core_runtime", b"{}", runtime("ADAPTER_FAILURE", "validation", 3, post=True),
        fault="RuntimeError", phase=4)
    for name, key, detail in [("high", r"\ud800", r"\ud800"), ("low", r"\udc00", r"\udc00"),
        ("reverse", r"\udc00\ud800", r"\udc00\ud800"), ("highhigh", r"\ud800\ud800", r"\ud800\ud800"),
        ("pair", r"\ud83d\ude00", "😀"), ("ascii", "a", "a")]:
        add("duplicate_" + name, "core_runtime", ('{"' + key + '":0,"' + key + '":1}').encode(),
            runtime("DUPLICATE_JSON_KEY", "parse", 0, detail=detail))
    for name, reason, detail in [("high", "\ud800", r"\ud800"), ("low", "\udc00", r"\udc00"),
                                ("literal", r"[합성] 정상 \ud800", r"[합성] 정상 \ud800")]:
        add("reason_" + name, "core_runtime", b"{}", runtime("INPUT_INVALID", "validation", 2, detail=detail),
            fault="StrictFailure", phase=2, reason=reason)
    add("single_key", "core_runtime", b'{"\\ud800":0}', runtime("UNKNOWN_FIELD", "validation", 1))
    add("single_text", "core_runtime", None, runtime("SUPPORT_UNVERIFIED", "validation", 3), raw_kind="surrogate_text")
    add("serialize_success", "core_runtime", None, runtime("ADAPTER_FAILURE", "validation", 3, post=True),
        raw_kind="normal", serialize_once=True)
    add("serialize_failure", "core_runtime", b"{}", runtime("TYPE_MISMATCH", "validation", 1), serialize_once=True)
    for name in ("VALIDATION.json", "ATTEMPT.json"):
        add("write_" + name.split('.')[0], "core_storage", b"{}",
            {"raised": "OSError", "returned": False, "raw_preserved": True, "failed_file_absent": True}, write_fault=name)
    add("normal_preserved", "core_runtime", None, runtime(), raw_kind="normal")
    for name, raw, options in [("limit", b"9" * 4301, {}), ("exception", b"{}", {"fault":"RuntimeError", "phase":2}),
                               ("duplicate", b'{"\\ud800":0,"\\ud800":1}', {})]:
        add("record_" + name, "core_record", raw, result(), **options)
    for name in ("not_assessed", "trace", "ref_hash"):
        add("record_tamper_" + name, "core_record", b"9" * 4301,
            result("BUNDLE_HASH_MISMATCH" if name == "ref_hash" else "INPUT_INVALID", "local_record"), tamper=name)
    add("priority_cancel", "core_runtime", b"9" * 4301, runtime("CANCELLED", "generation", cancel=True, assessed=False), cancel=True)
    add("priority_length", "core_runtime", b"9" * 4301, runtime("OUTPUT_TOKEN_LIMIT", "generation", assessed=False), finish="length")
    for name, code, stage in [
        ("r2_port", None, None), ("old_port", "UNSUPPORTED_VERSION", "knowledge"),
        ("unsupported_profile", "UNSUPPORTED_VERSION", "knowledge"), ("bad_profile_pin", "BUNDLE_HASH_MISMATCH", "knowledge"),
        ("bad_source_pin", "BUNDLE_HASH_MISMATCH", "knowledge"), ("old_retrieval_pin", "BUNDLE_HASH_MISMATCH", "admission"),
        ("query_surrogate", "K_QUERY", "knowledge"), ("bundle_depth", "K_JSON", "knowledge"),
        ("bundle_time", "K_SCHEMA", "knowledge"), ("validator_source", None, None),
        ("selection_e01", None, None), ("selection_logic_jvm", None, None),
    ]:
        add("source_" + name, "core_provenance", b"", {**result(code, stage), "invariant": None if code else True}, operation=name)
    for name in ("old_to_new", "new_to_old", "new_with_old_ref"):
        add("edition_" + name, "core_edition", b"", result("TYPE_MISMATCH", "local_record"), operation=name)
    assert len(out) == 95
    return out

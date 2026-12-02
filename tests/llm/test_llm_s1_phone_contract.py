"""Check the hand-authored phase-1 contracts without models, knowledge bundles, Android or servers."""

import copy
import json

import pytest

from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.s1_phone_contract import (
    MAX_INTEGER,
    PIN_NAMES,
    RECORD_VERSION,
    REF_NAMES,
    SCHEMAS,
    SNAPSHOT_PROFILE,
    FloatToken,
    IntegerToken,
    admit,
    artifact_ref,
    canonical_bytes,
    derive_snapshot,
    integer,
    parse_json,
    validate_local_record,
    validate_schema,
)
from llm.s1_phone_goldens import (
    EVENT_ID,
    MAP_NAME,
    REQUEST_ID,
    hand_snapshot,
    synthetic_event,
    unit_admission,
)
from llm.statement_validation import parse as core_parse


def rejection(code, stage=None):
    class Check:
        def __enter__(self):
            self.caught = pytest.raises(StrictFailure)
            return self.caught.__enter__()

        def __exit__(self, *args):
            result = self.caught.__exit__(*args)
            assert self.caught.excinfo.value.code == code
            if stage:
                assert self.caught.excinfo.value.stage == stage
            return result

    return Check()


@pytest.mark.parametrize("token", ["0", "-0", "0.750", "7.5E-1", "-0.0", "0e+00"])
def test_number_lexemes_are_unquoted_and_unchanged(token):
    raw = ('{"n":' + token + "}").encode()
    assert canonical_bytes(parse_json(raw)) == raw


@pytest.mark.parametrize("n", [MAX_INTEGER - 1, MAX_INTEGER, -MAX_INTEGER + 1, -MAX_INTEGER, 0])
def test_exact_integer_limits(n):
    assert integer(IntegerToken(str(n))) == n
    assert canonical_bytes(parse_json(str(n).encode())) == str(n).encode()


@pytest.mark.parametrize(
    "value",
    [
        IntegerToken(str(MAX_INTEGER + 1)),
        IntegerToken(str(-MAX_INTEGER - 1)),
        IntegerToken("9" * 5000),
        FloatToken("1.0"),
        FloatToken("1e0"),
        True,
        False,
        1.0,
        "1",
    ],
)
def test_integer_rejects_overflow_and_coercions(value):
    with rejection("TYPE_MISMATCH"):
        integer(value)


@pytest.mark.parametrize(
    "raw,code,detail",
    [
        (b'{"a":0,"a":1,"n":{"b":0,"b":1}}', "DUPLICATE_JSON_KEY", "b"),
        (b'{"a":0,"n":{"b":0},"a":1}', "DUPLICATE_JSON_KEY", "a"),
        (b'{"a":0,"a":1,"n":NaN}', "NONFINITE_NUMBER", None),
        (b'{"a":0,"a":1,}', "INVALID_JSON", None),
        (b'{"a":0,"a":1} trailing', "DUPLICATE_JSON_KEY", "a"),
        (b'[{"a":0,"a":1},NaN]', "DUPLICATE_JSON_KEY", "a"),
        (b'{"a":0,"a":1,"b":"\xff"}', "INVALID_JSON", None),
        (b'{"n":9007199254740992,"a":0,"a":1}', "DUPLICATE_JSON_KEY", "a"),
    ],
)
def test_parser_position_matches_accepted_core(raw, code, detail):
    for parser in (parse_json, core_parse):
        with rejection(code, "parse") as caught:
            parser(raw)
        if detail:
            assert caught.value.reason == detail


@pytest.mark.parametrize("count", range(4))
@pytest.mark.parametrize("hold", [False, True])
def test_handwritten_e01_projection(count, hold):
    assert derive_snapshot(
        synthetic_event(count, hold), class_map={0: 302}, class_map_version=MAP_NAME
    ) == hand_snapshot(count, hold)


def test_snapshot_array_order_excluded_fields_and_no_source_mutation():
    source = synthetic_event(2).replace(b"0.750", b"0.250", 1)
    before = source[:]
    out = derive_snapshot(source, class_map={0: 302}, class_map_version=MAP_NAME)
    assert out == hand_snapshot(2).replace(b"0.750", b"0.250", 1)
    doc = parse_json(out)
    assert list(map(str, [d["detection_index"] for d in doc["observations"]])) == ["0", "1"]
    assert set(doc) == {"event_id", "hold", "observations"}
    assert source == before
    changed = source.replace(b"SYN-frame", b"SYN-other").replace(b"640", b"800")
    assert derive_snapshot(changed, class_map={0: 302}, class_map_version=MAP_NAME) == out
    assert sha(changed) != sha(source)


def test_negative_zero_integer_preserved_but_e_tolerance_not_clipped():
    assert derive_snapshot(
        synthetic_event(ci="-0"), class_map={0: 302}, class_map_version=MAP_NAME
    ) == hand_snapshot(ci="-0")
    assert derive_snapshot(
        synthetic_event(x="-0.25"), class_map={0: 302}, class_map_version=MAP_NAME
    ) == hand_snapshot(x="-0.25")


@pytest.mark.parametrize("count", range(4))
@pytest.mark.parametrize("held", [False, True])
def test_admission_independent_unit_pins_and_immutable_inputs(count, held):
    call, artifacts, pins = unit_admission(count, held)
    original = copy.deepcopy((call, artifacts, pins))
    got = admit(canonical_bytes(call), artifacts=artifacts, trusted_pins=pins, class_map={0: 302})
    assert got == {
        "request_id": REQUEST_ID,
        "event_id": EVENT_ID,
        "event_body_bytes_sha256": sha(artifacts["event"]),
        "snapshot_sha256": sha(hand_snapshot(count, held)),
        "request_sha256": sha(artifacts["request"]),
    }
    assert (call, artifacts, pins) == original


@pytest.mark.parametrize(
    "value", [True, "1", FloatToken("1.0"), FloatToken("1e0"), MAX_INTEGER + 1]
)
def test_admission_reference_sizes_are_integer_tokens(value):
    call, artifacts, pins = unit_admission()
    call["event_body"]["size_bytes"] = value
    # Deliberately bypass the writer's bound check to exercise the reader.
    raw = (
        encoded(call)
        if type(value) is not FloatToken
        else encoded(call).replace(encoded(str(value)), str(value).encode())
    )
    with rejection("TYPE_MISMATCH", "admission"):
        admit(raw, artifacts=artifacts, trusted_pins=pins, class_map={0: 302})


def record_data():
    call, artifacts, pins = unit_admission()
    artifacts["call"] = canonical_bytes(call)
    r = {
        "schema_version": RECORD_VERSION,
        "request_id": REQUEST_ID,
        "parent_request_id": None,
        "parent_reason": "initial_attempt",
        "event_id": EVENT_ID,
        "event_schema_version": "nova508.inspection_event.v0.2",
        "event_body": artifact_ref("event", artifacts["event"]),
        "server_body_sha256": None,
        "server_body_reason": "not_computed_offline",
        "snapshot_profile": SNAPSHOT_PROFILE,
        "created_at": "2026-11-16T00:00:00.000000Z",
        "platform": "jvm_test",
        "execution_location": "test_process",
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "model_sha256": None,
        "model_reason": "not_applicable_synthetic_stub",
        "validator_contract_ref": "L:b23d8dc",
        "validator_artifact_sha256": sha(b"SYN-local-record-checker-identity"),
        **pins,
        "attempt_version": None,
        "validation_version": None,
        "terminal_state": "blocked",
        "admission_error": {
            "stage": "admission",
            "code": "INPUT_INVALID",
            "reason": "SYN rejected",
        },
        "fallback_signal": "blocked",
        "storage_receipt_key": REQUEST_ID,
    }
    for name in REF_NAMES:
        r[name] = artifact_ref(name, artifacts[name]) if name in artifacts else None
        r[name + "_reason"] = None if name in artifacts else "stage_not_run:INPUT_INVALID"
    return r, artifacts


def failed_attempt_record():
    # Hand-authored audit carrier only. No generator/strict/model execution occurs.
    r, artifacts = record_data()
    r.update(
        terminal_state="failed",
        admission_error=None,
        fallback_signal="template_requested",
        attempt_version="nova508.llm.s1-attempt.v2",
    )
    a = {
        "schema": r["attempt_version"],
        "request_id": REQUEST_ID,
        "parent_request_id": None,
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "generation_state": "failed",
        "first_output_valid": False,
        "raw_validity": "not_assessed",
        "draft": None,
        "fallback_signal": "template_requested",
        "errors": [
            {
                "code": "TIMEOUT",
                "stage": "generation",
                "reason": "SYN timeout",
                "path": None,
                "statement_ref": None,
            }
        ],
        "validation_checks": {
            k: "not_run" for k in ("json", "schema", "references", "semantic_support")
        },
        "input_sha256": r["request"]["sha256"],
        "snapshot_sha256": r["snapshot"]["sha256"],
        "policy_sha256": r["generation_pin"]["policy_sha256"],
        "support_ledger_sha256": r["generation_pin"]["support_ledger_sha256"],
        "validation_version": None,
        "retrieval_result_sha256": None,
        "retrieval_result_reason": "stage_not_run",
        "prompt_sha256": None,
        "prompt_reason": "stage_not_run",
        "raw_output_sha256": None,
        "no_output_reason": "TIMEOUT",
        "validation_sha256": None,
        "validation_reason": "stage_not_run",
        "timings": None,
        "memory": None,
        "measurement_reason": "synthetic_not_device_measurement",
        "token_counter_mode": "injected_synthetic_counter_not_model_measurement",
        "budget_status": "proposal_not_resource_gate",
        "tokens": {},
    }
    for prefix in ("query", "retrieval_config", "index", "knowledge_manifest"):
        a[prefix + "_sha256"] = None
        a[prefix + "_reason"] = "stage_not_run"
    artifacts["attempt"] = encoded(a)
    r.update(attempt=artifact_ref("attempt", artifacts["attempt"]), attempt_reason=None)
    return r, artifacts, a


def test_record_blocked_and_first_failure_are_immutable():
    for r, artifacts in (record_data(), failed_attempt_record()[:2]):
        raw = encoded(r)
        assert validate_local_record(raw, artifacts=artifacts, sealed_raw=raw) == r
        changed = dict(r, created_at="2026-11-17T00:00:00.000000Z")
        with rejection("INPUT_INVALID", "local_record"):
            validate_local_record(encoded(changed), artifacts=artifacts, sealed_raw=raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_sha256", "a" * 64),
        ("draft_reason", None),
        ("attempt_version", "nova508.llm.s1-attempt.v2"),
        ("unknown", None),
        ("parent_reason", None),
        ("server_body_reason", None),
        ("created_at", "2026-11-31T00:00:00.000000Z"),
        ("storage_receipt_key", EVENT_ID),
        ("execution_location", "app_process"),
        ("terminal_state", "completed"),
        ("event_id", REQUEST_ID),
        ("fixture_pin", {"manifest_sha256": "a" * 64, "case_id": "other"}),
    ],
)
def test_local_record_rejects_inconsistent_fields(field, value):
    r, artifacts = record_data()
    r[field] = value
    with pytest.raises(StrictFailure):
        validate_local_record(encoded(r), artifacts=artifacts)


@pytest.mark.parametrize(
    "defect",
    [
        "alter_raw",
        "two_errors",
        "no_error",
        "fake_completion",
        "checks_without_validation",
        "wrong_input_hash",
        "wrong_parent",
    ],
)
def test_local_record_checks_artifacts_and_first_error(defect):
    r, artifacts, a = failed_attempt_record()
    if defect == "alter_raw":
        artifacts["attempt"] += b" "
    else:
        if defect == "two_errors":
            a["errors"] *= 2
        elif defect == "no_error":
            a["errors"] = []
        elif defect == "fake_completion":
            a.update(generation_state="completed", first_output_valid=True)
            r.update(terminal_state="completed")
        elif defect == "checks_without_validation":
            a["validation_checks"]["json"] = "passed"
        elif defect == "wrong_input_hash":
            a["input_sha256"] = "a" * 64
        else:
            a["parent_request_id"] = EVENT_ID
        artifacts["attempt"] = encoded(a)
        r["attempt"] = artifact_ref("attempt", artifacts["attempt"])
    with pytest.raises(StrictFailure):
        validate_local_record(encoded(r), artifacts=artifacts)


def test_schema_keyword_coverage_and_s2_boundary():
    supported = {
        "$schema",
        "$id",
        "description",
        "type",
        "properties",
        "required",
        "additionalProperties",
        "const",
        "enum",
        "anyOf",
        "minimum",
        "maximum",
        "minLength",
        "pattern",
        "items",
        "minItems",
        "allOf",
        "if",
        "then",
        "else",
    }

    def walk(rule):
        assert set(rule) <= supported
        for key in ("items", "additionalProperties", "if", "then", "else"):
            if isinstance(rule.get(key), dict):
                walk(rule[key])
        for child in rule.get("properties", {}).values():
            walk(child)
        for key in ("anyOf", "allOf"):
            for child in rule.get(key, []):
                walk(child)

    for path in SCHEMAS.glob("*.json"):
        walk(json.loads(path.read_bytes()))
    call = json.loads((SCHEMAS / "phone_call.v0.1.schema.json").read_bytes())
    assert "S2" in call["description"] and "new envelope version" in call["description"]
    assert set(call["properties"]) >= set(PIN_NAMES)
    r, _ = record_data()
    validate_schema(r, "analysis_local_record", stage="local_record")


def completed_record_carrier():
    # Hand-written record evidence, not a strict/full-pipeline success fixture.
    # The logical checker checks the audit links; it does not rerun the model/strict.
    r, artifacts, a = failed_attempt_record()
    r.update(
        terminal_state="completed",
        fallback_signal="none",
        validation_version="nova508.llm.statement-validation.v2",
    )
    query = {"question_as_data": "SYN record carrier"}
    config = {"purpose": "phase1_unit_control_not_deployment", "name": "retrieval-metadata"}
    retrieval = {
        "query": query,
        "query_sha256": sha(encoded(query)),
        "retrieval_config": config,
        "retrieval_config_sha256": sha(encoded(config)),
    }
    artifacts.update(
        retrieval=encoded(retrieval),
        prompt=b"[SYN] audit carrier",
        raw_output=b'{"audit_carrier":true}',
    )
    draft = {
        "schema_version": "nova508.llm.statement-draft.proposal.v1",
        "status": "draft",
        "request_id": REQUEST_ID,
        "event_id": EVENT_ID,
        "statements": [],
        "event_snapshot_sha256": r["snapshot"]["sha256"],
        "retrieval_result_sha256": sha(artifacts["retrieval"]),
    }
    artifacts["draft"] = encoded(draft)
    a.update(
        generation_state="completed",
        first_output_valid=True,
        raw_validity="valid",
        errors=[],
        fallback_signal="none",
        draft=draft,
        validation_version=r["validation_version"],
        finish_reason="stop",
        tokens={"input": 10, "output": 10},
    )
    for prefix in ("query", "retrieval_config"):
        a[prefix + "_sha256"] = retrieval[prefix + "_sha256"]
        a[prefix + "_reason"] = None
    a.update(
        knowledge_manifest_sha256=r["bundle_pin"]["manifest_sha256"],
        knowledge_manifest_reason=None,
        index_reason="not_applicable_synthetic_id_order_no_embedding_index",
    )
    a["validation_checks"] = dict.fromkeys(a["validation_checks"], "passed")
    for name, prefix in [
        ("raw_output", "raw_output"),
        ("prompt", "prompt"),
        ("retrieval", "retrieval_result"),
    ]:
        a[prefix + "_sha256"] = sha(artifacts[name])
        a["no_output_reason" if name == "raw_output" else prefix + "_reason"] = None
    v = {
        "schema": r["validation_version"],
        "request_id": REQUEST_ID,
        "valid": True,
        "checks": a["validation_checks"],
        "errors": [],
        "canonicalization": "utf8_sorted_keys_compact_no_ascii_escape_no_normalization_v1",
        "validator_sha256": r["validator_artifact_sha256"],
    }
    for prefix in (
        "input",
        "snapshot",
        "prompt",
        "raw_output",
        "retrieval_result",
        "policy",
        "support_ledger",
    ):
        v[prefix + "_sha256"] = a[prefix + "_sha256"]
    artifacts["validation"] = json.dumps(v, ensure_ascii=False, indent=2).encode()
    a.update(validation_sha256=sha(artifacts["validation"]), validation_reason=None)
    artifacts["attempt"] = encoded(a)
    for name in REF_NAMES:
        r[name] = artifact_ref(name, artifacts[name]) if name in artifacts else None
        r[name + "_reason"] = None if name in artifacts else "stage_not_run"
    return r, artifacts, a, v


def test_record_uses_own_validation_bytes_not_python_canonical_hash():
    r, artifacts, _, v = completed_record_carrier()
    assert sha(artifacts["validation"]) != sha(encoded(v))
    assert validate_local_record(encoded(r), artifacts=artifacts) == r


@pytest.mark.parametrize(
    "defect",
    [
        "borrowed_validator_hash",
        "wrong_valid",
        "wrong_raw_hash",
        "wrong_canonicalization",
        "foreign_validation_hash",
        "missing_retrieval",
    ],
)
def test_record_rejects_validation_evidence_mismatch(defect):
    r, artifacts, a, v = completed_record_carrier()
    if defect == "borrowed_validator_hash":
        v["validator_sha256"] = "a" * 64
    elif defect == "wrong_valid":
        v["valid"] = False
    elif defect == "wrong_raw_hash":
        v["raw_output_sha256"] = "b" * 64
    elif defect == "wrong_canonicalization":
        v["canonicalization"] = "other"
    elif defect == "foreign_validation_hash":
        a["validation_sha256"] = sha(encoded(v))
    else:
        r.update(retrieval=None, retrieval_reason="stage_not_run")
        a.update(retrieval_result_sha256=None, retrieval_result_reason="stage_not_run")
    if defect not in ("foreign_validation_hash", "missing_retrieval"):
        artifacts["validation"] = encoded(v)
        r["validation"] = artifact_ref("validation", artifacts["validation"])
        a["validation_sha256"] = sha(artifacts["validation"])
    artifacts["attempt"] = encoded(a)
    r["attempt"] = artifact_ref("attempt", artifacts["attempt"])
    with pytest.raises(StrictFailure):
        validate_local_record(encoded(r), artifacts=artifacts)


def test_admission_missing_external_config_is_a_rejection_not_keyerror():
    call, artifacts, _ = unit_admission()
    with rejection("BUNDLE_HASH_MISMATCH", "admission"):
        admit(canonical_bytes(call), artifacts=artifacts, trusted_pins={}, class_map={0: 302})


@pytest.mark.parametrize(
    "missing",
    [
        "timings",
        "memory",
        "measurement_reason",
        "token_counter_mode",
        "budget_status",
        "tokens",
        "query_sha256",
        "index_reason",
    ],
)
def test_local_record_requires_complete_legacy_audit_fields(missing):
    r, artifacts, a = failed_attempt_record()
    del a[missing]
    artifacts["attempt"] = encoded(a)
    r["attempt"] = artifact_ref("attempt", artifacts["attempt"])
    with rejection("TYPE_MISMATCH", "local_record"):
        validate_local_record(encoded(r), artifacts=artifacts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("measurement_reason", "measured"),
        ("tokens", {"input": True}),
        ("query_sha256", "a" * 64),
        ("index_sha256", "a" * 64),
    ],
)
def test_local_record_rejects_fabricated_measurements_or_retrieval(field, value):
    r, artifacts, a = failed_attempt_record()
    a[field] = value
    artifacts["attempt"] = encoded(a)
    r["attempt"] = artifact_ref("attempt", artifacts["attempt"])
    with pytest.raises(StrictFailure):
        validate_local_record(encoded(r), artifacts=artifacts)

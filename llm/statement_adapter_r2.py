"""Core r2: fail-closed validation completion and UTF-8-safe audit diagnostics."""

from __future__ import annotations

import json
import re
from pathlib import Path

from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.statement_validation_r2 import VALIDATION_VERSION, identifier, request, validate


class Cancelled(Exception):
    pass


def load_policy(path: Path) -> tuple[bytes, str]:
    from llm.statement_validation_r2 import parse

    raw = path.read_bytes()
    policy = parse(raw)
    if (
        policy.get("schema") != "nova508.llm.statement-s1.v1"
        or policy.get("mode") != "synthetic_stub"
    ):
        raise StrictFailure("UNSUPPORTED_VERSION", "S1 고정 정책 필요")
    catalog = policy["catalog"]
    if len({c["key"] for c in catalog}) != len(catalog) or len(
        {(c["section"], c["text"]) for c in catalog}
    ) != len(catalog):
        raise StrictFailure("SUPPORT_UNVERIFIED", "중복 문장 catalog")
    return raw, sha(raw)


def wire_statement(catalog: list, key: str, *, detections=(), evidence=()) -> dict:
    c = next(c for c in catalog if c["key"] == key)
    return {k: c[k] for k in ("section", "assertion", "text")} | {
        "detection_handles": list(detections),
        "evidence_handles": list(evidence),
        "limitation_codes": c["limitations"][:],
    }


def stub_response(prompt: str) -> tuple[bytes, str]:
    data = json.loads(prompt)
    catalog, handles = data["catalog"], data["detection_handles"]
    rows = [
        wire_statement(catalog, "observed" if handles else "empty", detections=handles),
        wire_statement(catalog, "cause_unknown"),
        wire_statement(
            catalog, "missing_context" if data["missing_context"] else "confirm_context"
        ),
        wire_statement(catalog, "action_hold"),
    ]
    return encoded({"statements": rows}), "stop"


class AttemptJournal:
    def __init__(self, root: Path):
        self.root = root

    def begin(self, request_id: str) -> Path:
        identifier(request_id)
        folder = self.root / request_id
        folder.mkdir(parents=True, exist_ok=False)
        return folder

    @staticmethod
    def write(folder: Path, name: str, raw: bytes):
        with (folder / name).open("xb") as stream:
            stream.write(raw)


def analyze(
    *,
    request_id: str,
    request_raw: bytes,
    snapshot_raw: bytes,
    kb,
    policy: bytes,
    policy_sha256: str,
    journal: AttemptJournal,
    generator=stub_response,
    token_counter,
    support=frozenset(),
    cancelled=lambda: False,
    parent_request_id=None,
) -> dict:
    from llm.statement_validation_r2 import parse

    support = frozenset(tuple(row) for row in support)
    if parent_request_id is not None:
        identifier(parent_request_id)
        if parent_request_id == request_id:
            raise StrictFailure("CROSS_REQUEST_REF", "재시도는 새 요청 ID 필요")
    folder = journal.begin(request_id)
    record = {
        "schema": "nova508.llm.s1-attempt.v2",
        "request_id": request_id,
        "parent_request_id": parent_request_id,
        "generator_mode": "synthetic_stub",
        "generator_location": "synthetic_local_stub",
        "generation_state": "failed",
        "raw_output_sha256": None,
        "no_output_reason": None,
        "first_output_valid": False,
        "raw_validity": "not_assessed",
        "draft": None,
        "fallback_signal": "blocked",
        "errors": [],
        "input_sha256": sha(request_raw),
        "snapshot_sha256": sha(snapshot_raw),
        "validation_checks": {
            "json": "not_run",
            "schema": "not_run",
            "references": "not_run",
            "semantic_support": "not_run",
        },
        "policy_sha256": policy_sha256,
        "support_ledger_sha256": sha(encoded(sorted(support))),
        "timings": None,
        "memory": None,
        "measurement_reason": "synthetic_not_device_measurement",
        "token_counter_mode": "injected_synthetic_counter_not_model_measurement",
        "budget_status": "proposal_not_resource_gate",
        "tokens": {},
        "validation_version": None,
    }
    for name in (
        "prompt",
        "validation",
        "query",
        "retrieval_config",
        "retrieval_result",
        "index",
        "knowledge_manifest",
    ):
        record[f"{name}_sha256"] = None
        record[f"{name}_reason"] = "stage_not_run"
    trusted = False
    validation_started = False
    validation_passed = False
    try:
        if sha(policy) != policy_sha256:
            raise StrictFailure("BUNDLE_HASH_MISMATCH", "정책 원본 바이트 hash 불일치")
        policy = parse(policy)
        if policy.get("mode") != "synthetic_stub":
            raise StrictFailure("UNSUPPORTED_VERSION", "실제 모델 실행 경로 없음")
        req = request(
            request_raw,
            snapshot_raw,
            request_id=request_id,
            class_map={
                r["class_index"]: r["category_id"]
                for r in json.loads(kb.class_map_json)["index_to_category"]
            },
            kb=kb,
        )
        if req["generation_config_sha256"] != policy_sha256:
            raise StrictFailure("BUNDLE_HASH_MISMATCH", "생성 설정 pin 불일치")
        trusted = True
        context = {k: v["value"] for k, v in req["context"].items() if v["value"] is not None}
        retrieval = kb.retrieve(
            request_id=request_id,
            category_ids={d["category_id"] for d in req["observations"]},
            context=context,
            query=req["question"],
        )
        record["retrieval_result_sha256"] = sha(encoded(retrieval))
        record["retrieval_result_reason"] = None
        record["knowledge_manifest_sha256"] = kb.manifest_sha256
        record["knowledge_manifest_reason"] = None
        for name in ("query", "retrieval_config", "index"):
            record[f"{name}_sha256"] = retrieval[f"{name}_sha256"]
            record[f"{name}_reason"] = retrieval.get(f"{name}_reason")
        journal.write(folder, "RETRIEVAL.json", encoded(retrieval))
        # JSON 문자열만 전달하므로 generator가 내부 request/retrieval 객체를 바꿀 수 없다.
        prompt = encoded(
            {
                "task": "synthetic_statement_stub",
                "question_as_data": req["question"],
                "detection_handles": [f"d{i}" for i in range(len(req["observations"]))],
                "missing_context": len(context) < 6,
                "catalog": policy["catalog"],
                "scope_questions_as_data": [
                    {
                        "handle": e["handle"],
                        "scope_issues": [
                            {k: v for k, v in issue.items() if k != "entry_id"}
                            for issue in e["scope_issues"]
                        ],
                        "limitation_codes": ["scope_unknown"],
                    }
                    for e in retrieval["items"]
                    if e["applicability"] == "unknown"
                ],
                "evidence_as_data": [
                    {
                        k: e[k]
                        for k in ("handle", "kind", "relation", "area", "applicability", "text")
                    }
                    for e in retrieval["items"]
                    if e["applicability"] == "matched"
                ],
            }
        ).decode()
        budget = policy["budget"]
        count = token_counter(prompt)
        if type(count) is not int or count < 0:
            raise StrictFailure("ADAPTER_FAILURE", "합성 카운터 결과 오류")
        record["tokens"]["input"] = count
        if count > budget["input_tokens"]:
            raise StrictFailure(
                "TOKEN_BUDGET_EXCEEDED", "전체 입력 초과; 절단하지 않음", stage="preflight"
            )
        if cancelled():
            raise Cancelled()
        prompt_raw = prompt.encode("utf-8")
        journal.write(folder, "PROMPT.bin", prompt_raw)
        record["prompt_sha256"] = sha(prompt_raw)
        record["prompt_reason"] = None
        raw, finish = generator(prompt)
        if type(raw) is not bytes:
            raise StrictFailure("TYPE_MISMATCH", "원시 출력 bytes 필요")
        journal.write(folder, "RAW_OUTPUT.bin", raw)
        record["raw_output_sha256"] = sha(raw)
        record["finish_reason"] = finish
        if cancelled():
            raise Cancelled()
        out_count = token_counter(raw.decode("utf-8", errors="replace"))
        if type(out_count) is not int or out_count < 0:
            raise StrictFailure("ADAPTER_FAILURE", "합성 출력 카운터 결과 오류")
        record["tokens"]["output"] = out_count
        if (
            finish == "length"
            or out_count > budget["output_tokens"]
            or count + out_count > budget["total_tokens"]
        ):
            raise StrictFailure("OUTPUT_TOKEN_LIMIT", "부분 출력 채택 금지", stage="generation")
        if finish != "stop":
            raise StrictFailure("INTERRUPTED", "완료되지 않은 출력", stage="generation")
        validation_started = True
        record["draft"] = validate(
            raw,
            req=req,
            retrieval=retrieval,
            catalog=policy["catalog"],
            support=support,
            trace=record["validation_checks"],
        )
        validation_passed = True
    except Exception as exc:  # noqa: BLE001 — 호출 경계에서 원문·명시적 실패를 보존한다.
        error = _error(exc, validation_started=validation_started)
        record["errors"] = [error]
        if validation_started:
            _validation_failure(record, error)
        elif isinstance(exc, StrictFailure) and record["raw_output_sha256"] is not None:
            record["raw_validity"] = "invalid"
        record["fallback_signal"] = (
            "defer" if error["code"] == "CANCELLED"
            else "template_requested" if trusted else "blocked"
        )
        if error["code"] == "CANCELLED":
            record["generation_state"] = "cancelled"
        if record["raw_output_sha256"] is None:
            record["no_output_reason"] = error["code"]
    if validation_started:
        document = _validation_document(record, valid=validation_passed)
        try:
            validation_raw = _encode_validation(document)
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            validation_passed = False
            error = record["errors"][0] if record["errors"] else _error(exc, validation_started=True)
            record["errors"] = [error]
            _validation_failure(record, error)
            # One bounded retry, using only the closed validation fields.
            validation_raw = _encode_validation(_validation_document(record, valid=False))
        journal.write(folder, "VALIDATION.json", validation_raw)
        record["validation_version"] = VALIDATION_VERSION
        record["validation_sha256"] = sha(validation_raw)
        record["validation_reason"] = None
        if validation_passed:
            record.update(first_output_valid=True, raw_validity="valid",
                          generation_state="completed", fallback_signal="none")
    for name in (
        "prompt",
        "validation",
        "query",
        "retrieval_config",
        "retrieval_result",
        "index",
        "knowledge_manifest",
    ):
        if record[f"{name}_reason"] == "stage_not_run":
            record[f"{name}_reason"] += ":" + record["errors"][0]["code"]
    journal.write(folder, "ATTEMPT.json", encoded(record))
    return record



def _safe_reason(value):
    """Escape only isolated surrogate code points; never rewrite any input bytes."""
    return "".join(f"\\u{ord(c):04x}" if 0xD800 <= ord(c) <= 0xDFFF else c for c in str(value)) or "unspecified"


def _error(exc, *, validation_started):
    if isinstance(exc, StrictFailure):
        code, stage, reason = exc.code, exc.stage, exc.reason
    else:
        kinds = ((TimeoutError, "TIMEOUT"), (MemoryError, "OOM"), (InterruptedError, "INTERRUPTED"))
        code = next((value for kind, value in kinds if isinstance(exc, kind)), "ADAPTER_FAILURE")
        if isinstance(exc, Cancelled) and not validation_started:
            code = "CANCELLED"
        stage = "validation" if validation_started else "generation"
        reason = type(exc).__name__
    return {"stage": stage, "code": code, "reason": _safe_reason(reason),
            "path": None, "statement_ref": None}


def _validation_failure(record, error):
    names = ("json", "schema", "references", "semantic_support")
    checks = record["validation_checks"]
    if all(checks.get(name) == "passed" for name in names):
        error["reason"] = "검사 뒤 구성 실패"
        failed = 3
    else:
        failed = next((i for i, name in enumerate(names) if checks.get(name) != "passed"), 0)
    checks.update({name: "passed" if i < failed else "failed" if i == failed else "not_run"
                   for i, name in enumerate(names)})
    record.update(first_output_valid=False, raw_validity="invalid", draft=None,
                  generation_state="failed", fallback_signal="template_requested")


def _validation_document(record, *, valid):
    document = {
        "schema": VALIDATION_VERSION,
        "canonicalization": "utf8_sorted_keys_compact_no_ascii_escape_no_normalization_v1",
        "validator_sha256": sha(Path(__file__).with_name("statement_validation_r2.py").read_bytes()),
        "request_id": record["request_id"],
        "checks": record["validation_checks"], "errors": record["errors"], "valid": valid,
    }
    for name in ("input", "snapshot", "prompt", "raw_output", "retrieval_result", "policy", "support_ledger"):
        document[name + "_sha256"] = record[name + "_sha256"]
    return document


def _encode_validation(document):
    return encoded(document)


def metrics(attempts: list[dict], c_fallback_receipts: dict | None = None) -> dict:
    receipts = c_fallback_receipts or {}
    ids = [a["request_id"] for a in attempts]
    if len(ids) != len(set(ids)):
        raise StrictFailure("UNKNOWN_ID", "같은 시도를 두 번 집계할 수 없음")
    if set(receipts) - set(ids):
        raise StrictFailure("UNKNOWN_ID", "미등록 C 서식 영수증")
    raw = sum(a["raw_output_sha256"] is not None for a in attempts)
    invalid_raw = sum(
        a["raw_output_sha256"] is not None and a["raw_validity"] == "invalid" for a in attempts
    )
    unassessed = sum(
        a["raw_output_sha256"] is not None and a["raw_validity"] == "not_assessed" for a in attempts
    )
    first = sum(a["first_output_valid"] for a in attempts)
    requested = sum(a["fallback_signal"] == "template_requested" for a in attempts)
    done, valid = 0, 0
    for a in attempts:
        if a["request_id"] not in receipts:
            continue
        r = receipts[a["request_id"]]
        if (
            a["fallback_signal"] != "template_requested"
            or set(r) != {"request_id", "mode", "valid", "validation_sha256"}
            or r["request_id"] != a["request_id"]
            or r["mode"] != "template"
            or type(r["valid"]) is not bool
            or not isinstance(r["validation_sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", r["validation_sha256"])
        ):
            raise StrictFailure("TYPE_MISMATCH", "C 서식 검증 영수증 필요")
        done += 1
        valid += r["valid"]

    def ratio(n, d):
        return {
            "numerator": n,
            "denominator": d,
            "value": n / d if d else None,
            "missing_reason": None if d else "zero_denominator",
        }

    output_error = ratio(invalid_raw, raw)
    if unassessed:
        output_error.update(value=None, missing_reason="unassessed_raw_outputs")
    return {
        "scope": "synthetic_stub_not_phone_fallback_measurement",
        "first_output_error_rate": output_error,
        "unassessed_raw": unassessed,
        "first_attempt_failure_rate": ratio(len(attempts) - first, len(attempts)),
        "final_valid_rate": ratio(first + valid, len(attempts)),
        "fallback_valid_rate": ratio(valid, done),
        "fallback_requested": requested,
        "fallback_completed": done,
        "cancelled": sum(a["generation_state"] == "cancelled" for a in attempts),
    }

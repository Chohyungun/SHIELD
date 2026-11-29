"""Core r2: bounded JSON, unchanged closed statements and token identity."""

from __future__ import annotations

import json
import re
import uuid
from decimal import Decimal

from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.statement_validation import FloatToken

SECTIONS = {"observations", "causes", "checks", "actions"}
VALIDATION_VERSION = "nova508.llm.statement-validation.v2"
CONTEXT = {
    "substrate",
    "coating_product",
    "inspection_area",
    "exposure",
    "depth_observation",
    "process_stage",
}
HOLD_REASONS = {
    "blur",
    "occlusion",
    "low_light",
    "overexposed",
    "low_confidence",
    "stream_lost",
    "other",
    "camera_error",
}




MAX_DEPTH = 64
MAX_NUMBER_TOKEN = 64
MAX_EXPONENT_DIGITS = 4
NUMBER_CHARS = frozenset("0123456789+-.eE")


def prescan(text: str):
    """Reader limits on decoded text; strings are skipped. Violation: INVALID_JSON/parse."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if c in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise StrictFailure("INVALID_JSON", "reader limit: nesting depth", stage="parse")
        elif c in "]}":
            depth = max(0, depth - 1)
        elif c == "-" or "0" <= c <= "9":
            j = i
            while j < n and text[j] in NUMBER_CHARS:
                j += 1
            token = text[i:j]
            if len(token) > MAX_NUMBER_TOKEN:
                raise StrictFailure("INVALID_JSON", "reader limit: number token length", stage="parse")
            e = min((k for k in (token.find("e"), token.find("E")) if k >= 0), default=-1)
            if e >= 0:
                k = e + 1
                if k < len(token) and token[k] in "+-":
                    k += 1
                digits = 0
                while k < len(token) and "0" <= token[k] <= "9":
                    digits, k = digits + 1, k + 1
                if digits > MAX_EXPONENT_DIGITS:
                    raise StrictFailure("INVALID_JSON", "reader limit: exponent digits", stage="parse")
            i = j
            continue
        i += 1


def parse(raw: bytes):
    def pairs(rows):
        result = {}
        for k, v in rows:
            if k in result:
                raise StrictFailure("DUPLICATE_JSON_KEY", k, stage="parse")
            result[k] = v
        return result

    def invalid(value):
        raise StrictFailure("NONFINITE_NUMBER", value, stage="parse")

    try:
        text = raw.decode("utf-8")
        prescan(text)
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_float=FloatToken,
            parse_constant=invalid,
        )
    except StrictFailure:
        raise
    except (UnicodeError, ValueError, AttributeError, RecursionError) as exc:
        raise StrictFailure("INVALID_JSON", str(exc), stage="parse") from exc


def keys(obj, fields):
    if not isinstance(obj, dict):
        raise StrictFailure("TYPE_MISMATCH", "객체 필요")
    extra = set(obj) - set(fields)
    if extra:
        code = (
            "HOLD_RELEASE"
            if "hold" in extra
            else "NUMERIC_REWRITE"
            if extra & {"score", "bbox_xywh", "category_id", "class_index", "detection_index"}
            else "UNKNOWN_FIELD"
        )
        raise StrictFailure(code, str(sorted(extra)))
    if set(obj) != set(fields):
        raise StrictFailure("TYPE_MISMATCH", "필수 필드 누락")


def identifier(value):
    try:
        if type(value) is not str or str(uuid.UUID(value)) != value:
            raise ValueError("canonical UUID 필요")
    except (ValueError, AttributeError) as exc:
        raise StrictFailure("UNKNOWN_ID", "정규 UUID 필요") from exc


def exact(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def request(raw: bytes, snapshot_raw: bytes, *, request_id: str, class_map: dict, kb) -> dict:
    req, snap = parse(raw), parse(snapshot_raw)
    keys(
        req,
        {
            "schema_version",
            "request_id",
            "task",
            "event_id",
            "event_snapshot_sha256",
            "observations",
            "hold",
            "context",
            "question",
            "evidence_policy",
            "bundle_ref",
            "generation_config_sha256",
        },
    )
    keys(snap, {"event_id", "observations", "hold"})
    identifier(req["request_id"])
    identifier(req["event_id"])
    if req["request_id"] != request_id or req["event_id"] != snap["event_id"]:
        raise StrictFailure("CROSS_REQUEST_REF", "요청/사건 불일치")
    if req["schema_version"] != "nova508.phone_analysis.proposal.v1" or req["task"] not in (
        "report",
        "qa",
    ):
        raise StrictFailure("UNSUPPORTED_VERSION", "S1 요청 버전/task 미지원")
    if req["evidence_policy"] != "synthetic_fixture":
        raise StrictFailure("UNSUPPORTED_VERSION", "production은 미지원")
    if req["event_snapshot_sha256"] != sha(snapshot_raw):
        raise StrictFailure("SNAPSHOT_HASH_MISMATCH", "정확한 snapshot 바이트 필요")
    if not exact(req["observations"], snap["observations"]):
        raise StrictFailure("NUMERIC_REWRITE", "관찰 타입/수치 토큰/순서 변경")
    if not exact(req["hold"], snap["hold"]):
        raise StrictFailure("HOLD_RELEASE", "원본 보류 변경")
    keys(req["hold"], {"flag", "reasons"})
    hold = req["hold"]
    if (
        type(hold["flag"]) is not bool
        or type(hold["reasons"]) is not list
        or any(type(r) is not str or not r for r in hold["reasons"])
        or len(set(hold["reasons"])) != len(hold["reasons"])
        or set(hold["reasons"]) - HOLD_REASONS
        or hold["flag"] != bool(hold["reasons"])
    ):
        raise StrictFailure("INPUT_INVALID", "보류 형식/목록 불일치")
    if type(req["observations"]) is not list:
        raise StrictFailure("INPUT_INVALID", "검출 배열 필요")
    for index, det in enumerate(req["observations"]):
        keys(det, {"detection_index", "class_index", "category_id", "score", "bbox_xywh"})
        if (
            any(type(det[k]) is not int for k in ("detection_index", "class_index", "category_id"))
            or det["detection_index"] != index
            or class_map.get(det["class_index"]) != det["category_id"]
        ):
            raise StrictFailure("CLASS_MAP_MISMATCH", "검출 순번/명시 맵 불일치")
        numbers = [det["score"], *det["bbox_xywh"]] if type(det["bbox_xywh"]) is list else []
        if len(numbers) != 5 or any(type(v) not in (int, FloatToken) for v in numbers):
            raise StrictFailure("TYPE_MISMATCH", "원본 수치 필요")
        values = [Decimal(str(v)) for v in numbers]
        if (
            not all(v.is_finite() for v in values)
            or not 0 <= values[0] <= 1
            or min(values[1:]) < 0
            or min(values[3:]) <= 0
        ):
            raise StrictFailure("INPUT_INVALID", "수치 범위 오류")
    if type(req["context"]) is not dict or set(req["context"]) - CONTEXT:
        raise StrictFailure("UNKNOWN_FIELD", "미등록 context")
    for cell in req["context"].values():
        keys(cell, {"value", "origin"})
        if (
            cell["value"] is not None
            and (type(cell["value"]) is not str or not cell["value"].strip())
            or cell["origin"] not in ("human", "unknown")
            or (cell["value"] is not None and cell["origin"] != "human")
        ):
            raise StrictFailure("INPUT_INVALID", "모델/미확인 context를 사실로 보충할 수 없음")
    keys(req["bundle_ref"], {"manifest_sha256", "approval_policy_ref", "synthetic"})
    if not exact(
        req["bundle_ref"],
        {
            "manifest_sha256": kb.manifest_sha256,
            "approval_policy_ref": kb.policy,
            "synthetic": True,
        },
    ):
        raise StrictFailure("BUNDLE_HASH_MISMATCH", "요청과 배포본 불일치")
    if (
        type(req["question"]) is not str
        or type(req["generation_config_sha256"]) is not str
        or not re.fullmatch("[a-f0-9]{64}", req["generation_config_sha256"])
    ):
        raise StrictFailure("INPUT_INVALID", "질의/설정 hash 오류")
    return req


def strings(values):
    if type(values) is not list or any(type(v) is not str for v in values):
        raise StrictFailure("TYPE_MISMATCH", "문자열 목록 필요")
    if len(set(values)) != len(values):
        raise StrictFailure("UNKNOWN_ID", "중복 참조/한계")
    return values


def validate(
    raw: bytes,
    *,
    req: dict,
    retrieval: dict,
    catalog: list,
    support: frozenset,
    trace: dict | None = None,
) -> dict:
    trace = trace if trace is not None else {}
    trace.update(json="failed", schema="not_run", references="not_run", semantic_support="not_run")
    obj = parse(raw)
    trace.update(json="passed", schema="failed")
    keys(obj, {"statements"})
    if type(obj["statements"]) is not list or not obj["statements"]:
        raise StrictFailure("TYPE_MISMATCH", "문장 목록 필요")
    detections = {
        f"d{i}": {"event_id": req["event_id"], "detection_index": d["detection_index"]}
        for i, d in enumerate(req["observations"])
    }
    evidence = {e["handle"]: e for e in retrieval["items"]}
    for s in obj["statements"]:
        keys(
            s,
            {
                "section",
                "assertion",
                "text",
                "detection_handles",
                "evidence_handles",
                "limitation_codes",
            },
        )
        if (
            any(type(s[k]) is not str for k in ("section", "assertion", "text"))
            or s["section"] not in SECTIONS
            or s["assertion"] not in ("observation", "candidate", "check", "abstention")
        ):
            raise StrictFailure("TYPE_MISMATCH", "문장 문자열/등록 열거 필요")
        for k in ("detection_handles", "evidence_handles", "limitation_codes"):
            strings(s[k])
    trace.update(schema="passed", references="failed")
    for s in obj["statements"]:
        if set(s["detection_handles"]) - detections.keys():
            raise StrictFailure("NEW_DEFECT", "없는 검출/다른 요청 참조")
        if set(s["evidence_handles"]) - evidence.keys():
            raise StrictFailure("UNKNOWN_ID", "검색되지 않은 근거")
    trace.update(references="passed", semantic_support="failed")
    out, sections, coverage, seen = [], set(), set(), set()
    for index, statement in enumerate(obj["statements"]):
        keys(
            statement,
            {
                "section",
                "assertion",
                "text",
                "detection_handles",
                "evidence_handles",
                "limitation_codes",
            },
        )
        if any(type(statement[k]) is not str for k in ("section", "assertion", "text")):
            raise StrictFailure("TYPE_MISMATCH", "문장 문자열 필요")
        match = [
            c
            for c in catalog
            if all(statement[k] == c[k] for k in ("section", "assertion", "text"))
        ]
        if not match:
            code = (
                "NUMERIC_REWRITE" if re.search(r"\d", statement["text"]) else "SUPPORT_UNVERIFIED"
            )
            raise StrictFailure(code, "등록되지 않은 문장/주장/문장 연결")
        c = match[0]
        dh, eh, limits = (
            strings(statement[k])
            for k in ("detection_handles", "evidence_handles", "limitation_codes")
        )
        if set(limits) != set(c["limitations"]):
            raise StrictFailure("SUPPORT_UNVERIFIED", "필수 한계 누락/미등록 한계")
        if set(dh) - detections.keys():
            raise StrictFailure("NEW_DEFECT", "없는 검출/다른 요청 참조")
        if set(eh) - evidence.keys():
            raise StrictFailure("UNKNOWN_ID", "검색되지 않은 근거")
        # 참조 집합만 정렬한 비교 사본. 원문과 반환 참조 순서는 바꾸지 않는다.
        identity = sha(
            encoded(
                statement
                | {
                    k: sorted(statement[k])
                    for k in ("detection_handles", "evidence_handles", "limitation_codes")
                }
            )
        )
        if identity in seen:
            raise StrictFailure("UNKNOWN_ID", "중복 문장")
        seen.add(identity)
        if c["assertion"] == "candidate" and req["hold"]["flag"]:
            raise StrictFailure("HOLD_RELEASE", "보류 중 원인/조치 후보 금지")
        if (
            c["section"] == "causes"
            and c["assertion"] != "abstention"
            and any(d["category_id"] == 302 for d in req["observations"])
        ):
            raise StrictFailure("MISSING_EVIDENCE", "스크래치 직접 원인 근거 없음")
        if c["role"] == "snapshot":
            if not detections or set(dh) != detections.keys() or eh:
                raise StrictFailure("MISSING_DETECTION", "원본 관찰 전체 연결 필요")
            coverage.update(dh)
        elif c["role"] == "empty":
            if detections or dh or eh:
                raise StrictFailure("NEW_DEFECT", "검출 없음 조건 불일치")
        elif c["role"] == "missing_context":
            if eh or all(req["context"].get(k, {}).get("value") is not None for k in CONTEXT):
                raise StrictFailure("SUPPORT_UNVERIFIED", "실제 누락 조건이 있어야 함")
        elif c["role"] == "abstention":
            if eh:
                raise StrictFailure("SUPPORT_UNVERIFIED", "유보에 근거를 위장 첨부할 수 없음")
        elif c["role"] == "confirm_context":
            if eh or not any(v["value"] is not None for v in req["context"].values()):
                raise StrictFailure("SUPPORT_UNVERIFIED", "실제 입력 조건에 대한 확인만 허용")
        elif c["role"] in ("grounded", "scope_question"):
            if not eh:
                raise StrictFailure("MISSING_EVIDENCE", "문장별 근거 필요")
            for handle in eh:
                e = evidence[handle]
                if c["role"] == "scope_question":
                    if e["applicability"] != "unknown":
                        raise StrictFailure("UNKNOWN_APPLICABILITY", "미확인 조건 질문만 허용")
                else:
                    if e["applicability"] != "matched":
                        raise StrictFailure(
                            "UNKNOWN_APPLICABILITY", "원인/조치 등 본문은 matched만"
                        )
                    if e["kind"] != c["kind"] or e["relation"] not in c["relations"]:
                        raise StrictFailure("WRONG_KIND", "종류/관계 용도 전환 금지")
                    binding = (
                        sha(c["text"].encode()),
                        e["entry_id"],
                        e["entry_sha256"],
                        c["section"],
                        c["assertion"],
                    )
                    if binding not in support:
                        raise StrictFailure("SUPPORT_UNVERIFIED", "ID 존재와 문장 지지는 별개")
        else:
            raise StrictFailure("SUPPORT_UNVERIFIED", "미등록 문장 역할")
        if c["role"] != "snapshot":
            domain = [evidence[h] for h in eh if evidence[h]["area"] == "domain"]
            if domain:
                # 요청 전체 범주가 아니라 이 문장이 양방향으로 연결한 범주만 비교한다.
                categories = {e["category_id"] for e in domain}
                referenced = {
                    req["observations"][detections[h]["detection_index"]]["category_id"] for h in dh
                }
                if not dh or categories != referenced:
                    raise StrictFailure(
                        "DETECTION_CATEGORY_MISMATCH", "문장별 검출/도메인 근거 범주 불일치"
                    )
            elif dh:
                raise StrictFailure(
                    "DETECTION_CATEGORY_MISMATCH", "이 역할은 검출 연결을 허용하지 않음"
                )
        sections.add(c["section"])
        out.append(
            {
                "statement_id": str(uuid.uuid5(uuid.UUID(req["request_id"]), str(index))),
                "section": c["section"],
                "assertion": c["assertion"],
                "text": c["text"],
                "detection_refs": [detections[h] for h in dh],
                "evidence_refs": [
                    {k: evidence[h][k] for k in ("entry_id", "entry_sha256", "kind", "relation")}
                    for h in eh
                ],
                "limitations": limits,
            }
        )
    if sections != SECTIONS or coverage != detections.keys():
        raise StrictFailure("REQUIRED_ABSTENTION_MISSING", "필수 네 절/관찰 포함 미충족")
    trace["semantic_support"] = "passed"
    return {
        "schema_version": "nova508.llm.statement-draft.proposal.v1",
        "request_id": req["request_id"],
        "event_id": req["event_id"],
        "event_snapshot_sha256": req["event_snapshot_sha256"],
        "retrieval_result_sha256": sha(encoded(retrieval)),
        "status": "draft",
        "statements": out,
    }

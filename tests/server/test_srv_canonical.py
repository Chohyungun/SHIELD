"""본문 정규화 · body_sha256 — 시험 벡터(경계 사례) 와 골든 해시."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from server.canonical import body_digest, canonical_json, quantize
from server.schemas.event_v0 import parse_event

VECTORS = Path(__file__).resolve().parents[2] / "server/schemas/vectors/hash_vectors_v0.json"


def _vectors():
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def _apply(ev: dict, op: dict) -> bytes:
    """시험 벡터 연산을 적용해 보낼 원문 바이트를 만든다."""
    ev = copy.deepcopy(ev)
    kind = op["op"]
    if kind == "set":
        cur = ev
        keys = op["path"].split(".")
        for k in keys[:-1]:
            cur = cur[int(k)] if k.isdigit() else cur[k]
        last = keys[-1]
        if last.isdigit():
            cur[int(last)] = op["value"]
        else:
            cur[last] = op["value"]
        return json.dumps(ev).encode()
    if kind == "drop":
        cur = ev
        keys = op["path"].split(".")
        for k in keys[:-1]:
            cur = cur[k]
        del cur[keys[-1]]
        return json.dumps(ev).encode()
    if kind == "reformat":
        # 키 순서를 뒤집고 들여쓰기를 넣는다(의미는 같음)
        def rev(o):
            if isinstance(o, dict):
                return {k: rev(o[k]) for k in reversed(list(o))}
            if isinstance(o, list):
                return [rev(x) for x in o]
            return o

        return json.dumps(rev(ev), indent=3, ensure_ascii=False).encode()
    raise AssertionError(kind)


def test_base_hash_is_golden():
    v = _vectors()
    _, digest = body_digest(parse_event(json.dumps(v["base"]).encode()))
    assert digest == v["base_body_sha256"]


@pytest.mark.parametrize("case", _vectors()["cases"], ids=lambda c: c["name"])
def test_hash_vector_cases(case):
    v = _vectors()
    _, base_digest = body_digest(parse_event(json.dumps(v["base"]).encode()))
    raw = v["base"]
    for op in case["ops"]:
        raw_bytes = _apply(raw, op)
        raw = json.loads(raw_bytes)
    _, digest = body_digest(parse_event(raw_bytes))
    if case["expect"] == "duplicate":
        assert digest == base_digest
    else:
        assert case["expect"] == "conflict"
        assert digest != base_digest


@pytest.mark.parametrize("x,places,expected", [
    (0.1234565, 6, "0.123457"),
    (0.1234564, 6, "0.123456"),
    (0.8730004, 6, "0.873"),
    (640.5005, 3, "640.501"),
    (-0.0000001, 6, "0.0"),
    (-0.0, 3, "0.0"),
    (1210, 3, "1210.0"),
])
def test_quantize_boundaries(x, places, expected):
    assert repr(quantize(x, places)) == expected


def test_normalized_body_excludes_delivery_and_uses_utc():
    v = _vectors()
    norm, _ = body_digest(parse_event(json.dumps(v["base"]).encode()))
    assert "delivery" not in norm
    assert norm["capture"]["captured_at"].endswith("Z")
    assert norm["capture"]["captured_at"] == "2026-11-20T05:03:12.481000Z"


def test_canonical_json_is_compact_sorted_utf8():
    out = canonical_json({"b": 1, "a": "구역", "c": [1.5, None]})
    assert out == '{"a":"구역","b":1,"c":[1.5,null]}'.encode()


@pytest.mark.parametrize("x", [1e30, 1.7976931348623157e308, -1e300, 5e-324])
def test_quantize_any_finite_float(x):
    """1024d M6: 유한 실수면 크기와 상관없이 정규화가 실패하지 않는다."""
    import math

    v = quantize(x, 6)
    assert math.isfinite(v) and abs(v) <= abs(x) + 1  # 유한 · 크기 보존(반올림 오차 안)

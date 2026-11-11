"""본문 정규화와 body_sha256 — 중복 판정의 기준(구현 규약).

- delivery 블록(전송 메타) 은 빼고 해시한다.
- 시각은 UTC 마이크로초 'Z' 표기로 바꾼다(같은 순간 · 다른 오프셋 → 같은 해시).
- 실수는 최단 10진 표기(repr) 에 ROUND_HALF_UP: 좌표 3자리, 그 밖 6자리. -0.0 은 0.0.
- 정규 JSON: 키 정렬 · 구분자 ',' ':' · 공백 없음 · UTF-8.
해시는 서버만 계산한다(폰은 계산하지 않음).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any

from server.schemas.event_v0 import InspectionEvent

COORD_KEYS = frozenset({"bbox_xywh", "crop_xywh"})
# 유한 float 의 최대 크기(약 1.8e308) 도 소수 자리까지 담는 정밀도 — 정규화가 실패하지 않게(1024d M6)
_CTX = Context(prec=400, rounding=ROUND_HALF_UP)
COORD_PLACES = 3
DEFAULT_PLACES = 6


def quantize(x: float, places: int) -> float:
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), context=_CTX)
    v = float(q)
    return 0.0 if v == 0 else v


def utc_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _walk(obj: Any, places: int) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return quantize(obj, places)
    if isinstance(obj, dict):
        return {k: _walk(v, COORD_PLACES if k in COORD_KEYS else places) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk(v, places) for v in obj]
    raise TypeError(f"정규화할 수 없는 값: {type(obj)!r}")


def normalize_body(event: InspectionEvent) -> dict:
    d = event.model_dump(mode="json", exclude={"delivery"})
    d["capture"]["captured_at"] = utc_iso(event.capture.captured_at)
    return _walk(d, DEFAULT_PLACES)


def canonical_json(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def body_digest(event: InspectionEvent) -> tuple[dict, str]:
    """(정규화된 본문, body_sha256)."""
    norm = normalize_body(event)
    return norm, hashlib.sha256(canonical_json(norm)).hexdigest()

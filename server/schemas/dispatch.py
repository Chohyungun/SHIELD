"""버전 선택과 손실 없는 중복 키 검사. v0 원문은 기존 parser에 그대로 전달한다."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from server.schemas.event_v0 import SCHEMA_VERSION as V0
from server.schemas.event_v0 import InspectionEvent
from server.schemas.event_v0 import parse_event as parse_v0
from server.schemas.event_v02 import SCHEMA_VERSION as V02
from server.schemas.event_v02 import InspectionEventV02

Event = InspectionEvent | InspectionEventV02


class EventParseError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _Object(list):
    """배열과 구분되는 순서 있는 객체 쌍. 키의 JSON escape는 decoder가 이미 해제한다."""


def _read(raw: bytes | str):
    try:
        return json.loads(raw, object_pairs_hook=_Object)
    except (ValueError, UnicodeDecodeError) as exc:
        raise EventParseError('invalid_json', 'JSON 으로 읽을 수 없다') from exc


def _plain(node):
    if isinstance(node, _Object):
        return {key: _plain(value) for key, value in node}
    if isinstance(node, list):
        return [_plain(value) for value in node]
    return node


def _is_v02(node) -> bool:
    return isinstance(node, _Object) and any(k == 'schema_version' and v == V02 for k, v in node)


def _repeated_keys(node) -> bool:
    return isinstance(node, _Object) and len({k for k, _ in node}) != len(node)


def _has_duplicates(node) -> bool:
    if isinstance(node, _Object):
        return _repeated_keys(node) or any(_has_duplicates(v) for _, v in node)
    return isinstance(node, list) and any(_has_duplicates(v) for v in node)


def _require_utf8(raw: bytes | str):
    if isinstance(raw, bytes):
        try:
            raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise EventParseError('invalid_json', 'UTF-8 JSON 이어야 한다') from exc


def parse_event(raw: bytes | str) -> Event:
    node = _read(raw)
    if _is_v02(node):
        _require_utf8(raw)
        if _has_duplicates(node):
            raise EventParseError('duplicate_key', 'v0.2 JSON 에 중복 키가 있다')
        return InspectionEventV02.model_validate_json(raw)
    if isinstance(node, _Object) and dict(node).get('schema_version') == V0:
        return parse_v0(raw)
    raise EventParseError('schema', '지원하지 않거나 누락된 schema_version')


def _encoded(node) -> str:
    """오류 항목도 중복 키를 잃지 않은 채 크기를 셀 수 있는 JSON 표현."""
    if isinstance(node, _Object):
        return '{' + ', '.join(json.dumps(k, ensure_ascii=False) + ': ' + _encoded(v)
                               for k, v in node) + '}'
    if isinstance(node, list):
        return '[' + ', '.join(_encoded(v) for v in node) + ']'
    return json.dumps(node, ensure_ascii=False)


@dataclass(frozen=True)
class BatchItem:
    value: Any
    error: EventParseError | None
    encoded_bytes: int


def decode_batch(raw: bytes, *, max_events: int | None = None) -> list[BatchItem]:
    node = _read(raw)
    # 모든 events 후보를 살핀다. 앞 배열에 v0.2를 숨긴 envelope도 strict 경계다.
    contains_v02 = isinstance(node, _Object) and any(
        k == 'events' and isinstance(v, list) and not isinstance(v, _Object)
        and any(_is_v02(item) for item in v) for k, v in node)
    if contains_v02:
        _require_utf8(raw)
        if _repeated_keys(node):
            raise EventParseError('duplicate_key', 'v0.2 묶음 envelope 에 중복 키가 있다')
    if not isinstance(node, _Object) or {k for k, _ in node} != {'events'}:
        raise EventParseError('invalid_envelope', '묶음은 {"events": [...]} 꼴이어야 한다')
    # envelope 구조를 확인한 뒤 원래 객체 노드로 돌아간다. v0-only는 마지막 events를 쓴다.
    events = dict(node)['events']
    if not isinstance(events, list) or isinstance(events, _Object):
        raise EventParseError('invalid_envelope', '묶음은 {"events": [...]} 꼴이어야 한다')
    if max_events is not None and len(events) > max_events:
        raise EventParseError('too_many_events', f'묶음은 {max_events}건 이하여야 한다')
    items = []
    for item in events:
        error = (EventParseError('duplicate_key', 'v0.2 JSON 에 중복 키가 있다')
                 if _is_v02(item) and _has_duplicates(item) else None)
        # 중복 판정을 끝낸 뒤에만 일반 객체로 변환한다.
        value = _plain(item)
        encoded = _encoded(item) if _is_v02(item) else json.dumps(value, ensure_ascii=False)
        try:
            size = len(encoded.encode('utf-8'))
        except UnicodeEncodeError:
            if not _is_v02(item):
                raise
            error = error or EventParseError('invalid_json', '유효하지 않은 Unicode 문자열')
            size = len(json.dumps(value, ensure_ascii=True).encode('ascii'))
        items.append(BatchItem(value, error, size))
    return items

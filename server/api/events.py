"""수집(단건 · 묶음) 과 이벤트 조회 API."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from server import queries
from server.api.common import (
    PayloadTooLarge,
    error_response,
    new_request_id,
    read_body_limited,
    record,
    services,
    token_error,
)
from server.ledger import LedgerEntry, LedgerItem

router = APIRouter()


def _item(i: int, outcome) -> LedgerItem:
    return LedgerItem(i, outcome.event_id, outcome.status, outcome.http_status,
                      outcome.delivery_attempt, outcome.session_id, outcome.delivery_mode)


async def _reject(request, rid, route, nbytes, resp: JSONResponse) -> JSONResponse:
    body = json.loads(resp.body)
    await record(request, LedgerEntry(rid, route, nbytes, resp.status_code, body["status"]))
    return resp


@router.post("/api/v1/events")
async def post_event(request: Request):
    svc = services(request)
    rid = new_request_id()
    if (resp := token_error(request)) is not None:
        return await _reject(request, rid, "events", 0, resp)
    try:
        raw = await read_body_limited(request, svc.config.max_event_bytes)
    except PayloadTooLarge as exc:
        return await _reject(request, rid, "events", exc.bytes_read, error_response(
            413, "invalid", "too_large", f"이벤트 본문이 {svc.config.max_event_bytes} 바이트를 넘는다"))
    try:
        outcome = await run_in_threadpool(svc.ingest.ingest_bytes, raw, request_id=rid)
    except Exception:
        # 5xx 로 끝나는 요청도 원장에 남긴다(재시도 포함 세션 바이트, D2). 처리된 항목은 없다
        await record(request, LedgerEntry(rid, "events", len(raw), 500, "server_error"))
        raise
    await record(request, LedgerEntry(rid, "events", len(raw), outcome.http_status, outcome.status,
                                      session_id=outcome.session_id, items=[_item(0, outcome)]))
    return JSONResponse(outcome.to_json(), status_code=outcome.http_status)


@router.post("/api/v1/sync/batch")
async def post_batch(request: Request):
    svc = services(request)
    rid = new_request_id()
    route = "sync/batch"
    if (resp := token_error(request)) is not None:
        return await _reject(request, rid, route, 0, resp)
    limit = svc.config.max_event_bytes * svc.config.max_batch_events
    try:
        raw = await read_body_limited(request, limit)
    except PayloadTooLarge as exc:
        return await _reject(request, rid, route, exc.bytes_read, error_response(
            413, "invalid", "too_large", "묶음 본문이 상한을 넘는다"))
    try:
        envelope = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return await _reject(request, rid, route, len(raw), error_response(
            422, "invalid", "invalid_json", "JSON 으로 읽을 수 없다"))
    if (not isinstance(envelope, dict) or set(envelope) != {"events"}
            or not isinstance(envelope["events"], list)):
        return await _reject(request, rid, route, len(raw), error_response(
            422, "invalid", "invalid_envelope", '묶음은 {"events": [...]} 꼴이어야 한다'))
    items = envelope["events"]
    if len(items) > svc.config.max_batch_events:
        return await _reject(request, rid, route, len(raw), error_response(
            413, "invalid", "too_many_events",
            f"묶음은 {svc.config.max_batch_events}건 이하여야 한다"))
    results, ledger_items = [], []
    for i, obj in enumerate(items):
        try:
            outcome = await run_in_threadpool(svc.ingest.ingest_obj, obj, request_id=rid)
        except Exception:
            # 앞 항목은 이미 각자 커밋됐다. 원장에는 처리된 항목까지 남기고 500 으로 끝낸다
            await record(request, LedgerEntry(rid, route, len(raw), 500, "server_error",
                                              items=ledger_items))
            raise
        results.append({"index": i, "http_status": outcome.http_status, **outcome.to_json()})
        ledger_items.append(_item(i, outcome))
    await record(request, LedgerEntry(rid, route, len(raw), 200, "batch", items=ledger_items))
    return JSONResponse({"results": results}, status_code=200)


@router.get("/api/v1/events")
def list_events(
    request: Request,
    cursor: int | None = Query(None, ge=1),
    limit: int = Query(50, ge=1, le=200),
    site_id: str | None = None,
    class_index: int | None = Query(None, ge=0),
    hold: bool | None = None,
    review_status: str | None = None,
    model_status: Literal["current", "stale"] | None = None,
):
    filters = queries.EventFilters(site_id=site_id, class_index=class_index, hold=hold,
                                   review_status=review_status, model_status=model_status)
    items, next_cursor = queries.list_events(services(request).engine, filters, cursor, limit)
    return {"items": items, "next_cursor": next_cursor}


@router.get("/api/v1/events/{event_id}")
def get_event(request: Request, event_id: str):
    found = queries.get_event(services(request).engine, event_id)
    if found is None:
        return error_response(404, "not_found", "not_found", "이벤트가 없다")
    return found

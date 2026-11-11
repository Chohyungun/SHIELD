"""측정 세션 내보내기 — 원장 · 항목 · 요청 측정 · 클라이언트 시각 원자료 + 합계 + content_sha256.

세션 합계는 요청 원장 행을 한 번씩 더한다(검증 항목). 두 합계를 낸다:
- logical_payload_bytes_all: 그 세션의 모든 요청(재시도 · 중복 · 거부 포함)
- logical_payload_bytes_first_success: 새 이벤트를 하나 이상 만들었거나 새 blob 을 저장한 요청만
content_sha256 = sha256(정규 JSON(data)). generated_at 은 해시에서 뺀다. 받는 쪽은 data 로 다시 계산한다.
세션 소속: 이벤트는 본문 measurement.session_id(묶음은 모든 항목이 같은 세션일 때), blob 은
X-Nova508-Session 헤더. 클라이언트 시각 업로드는 이벤트 바이트 합계에 넣지 않는다.
"""

from __future__ import annotations

import hashlib

from sqlalchemy import Engine, select

from server import db
from server.canonical import canonical_json

METRIC_NOTE = ("논리 payload 바이트 = 앱이 읽은 HTTP 요청 본문 길이. HTTP 헤더(별도 근사 열) · "
               "TCP · TLS · 재전송 · 무선 오버헤드는 들어 있지 않다. wire 바이트가 아니다.")


def _rows(conn, q) -> list[dict]:
    return [dict(r._mapping) for r in conn.execute(q)]


def export_session(engine: Engine, session_id: str) -> dict | None:
    ir, it, rm, ct = db.ingest_requests, db.ingest_items, db.request_metrics, db.client_timings
    with engine.connect() as conn:
        reqs = _rows(conn, select(ir.c.request_id, ir.c.route, ir.c.http_status, ir.c.result,
                                  ir.c.logical_payload_bytes, ir.c.blob_sha256, ir.c.received_at,
                                  ir.c.client_request_id)
                     .where(ir.c.session_id == session_id).order_by(ir.c.seq))
        ids = [r["request_id"] for r in reqs]
        items = _rows(conn, select(it).where(it.c.request_id.in_(ids))
                      .order_by(it.c.request_id, it.c.item_index)) if ids else []
        metrics = _rows(conn, select(rm).where(rm.c.request_id.in_(ids))
                        .order_by(rm.c.received_at, rm.c.request_id)) if ids else []
        timings = _rows(conn, select(ct.c.device_id, ct.c.event_id, ct.c.stage, ct.c.t_ns,
                                     ct.c.clock, ct.c.offset_json, ct.c.upload_request_id)
                        .where(ct.c.session_id == session_id).order_by(ct.c.id))
    if not reqs and not timings:
        return None
    items_by_req: dict[str, list[dict]] = {}
    for x in items:
        items_by_req.setdefault(x["request_id"], []).append(x)
    first_success = 0
    by_route: dict[str, int] = {}
    by_mode_bytes: dict[str, int] = {}
    by_mode_items: dict[str, int] = {}
    for r in reqs:
        b = r["logical_payload_bytes"]
        by_route[r["route"]] = by_route.get(r["route"], 0) + b
        its = items_by_req.get(r["request_id"], [])
        if any(x["result"] == "created" for x in its) or (r["route"] == "blobs"
                                                          and r["result"] == "created"):
            first_success += b
        modes = {x["delivery_mode"] or "unspecified" for x in its}
        if its:
            key = modes.pop() if len(modes) == 1 else "mixed"
            by_mode_bytes[key] = by_mode_bytes.get(key, 0) + b
        for x in its:
            m = x["delivery_mode"] or "unspecified"
            by_mode_items[m] = by_mode_items.get(m, 0) + 1
    data = {"requests": reqs, "items": items, "request_metrics": metrics,
            "client_timings": timings}
    totals = {
        "requests": len(reqs),
        "logical_payload_bytes_all": sum(r["logical_payload_bytes"] for r in reqs),
        "logical_payload_bytes_first_success": first_success,
        "logical_payload_bytes_by_route": dict(sorted(by_route.items())),
        "logical_payload_bytes_by_mode": dict(sorted(by_mode_bytes.items())),
        "items_by_delivery_mode": dict(sorted(by_mode_items.items())),
        "header_bytes_in_approx": sum(m["header_bytes_in"] for m in metrics),
        "events_created": sum(1 for x in items if x["result"] == "created"),
        "duplicates": sum(1 for x in items if x["result"] == "duplicate"),
        "conflicts": sum(1 for x in items if x["result"] == "conflict"),
        "blobs_created": sum(1 for r in reqs if r["route"] == "blobs" and r["result"] == "created"),
        "client_timing_records": len(timings),
    }
    return {
        "session_id": session_id,
        "generated_at": db.utcnow_iso(),
        "metric_name": "logical_payload_bytes",
        "metric_note": METRIC_NOTE,
        "label": "원자료 — 채점 · 집계 해석은 평가 모듈 소관",
        "totals": totals,
        "data": data,
        "content_sha256": hashlib.sha256(canonical_json(data)).hexdigest(),
    }

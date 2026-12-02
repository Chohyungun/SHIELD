"""수집과 blob 요청은 요청당 한 행, 묶음의 항목은 항목당 한 행을 기록한다.

세션의 논리 payload 바이트는 서버 앱이 읽은 HTTP 요청 본문 길이의 합이다.
재시도 요청의 본문도 더한다. HTTP 헤더와 TCP, TLS, 무선 계층의
오버헤드는 합계에서 뺀다.
수집 커밋과 기록 사이에 프로세스가 종료되면 해당 요청 행이 빠질 수 있다.
이벤트의 attempt_count는 수집 트랜잭션에 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import Engine, insert

from server import db


@dataclass
class LedgerItem:
    item_index: int
    event_id: str | None
    result: str
    http_status: int
    delivery_attempt: int | None = None
    session_id: str | None = None
    delivery_mode: str | None = None


@dataclass
class LedgerEntry:
    request_id: str
    route: str
    logical_payload_bytes: int
    http_status: int
    result: str
    blob_sha256: str | None = None
    session_id: str | None = None
    client_request_id: str | None = None
    items: list[LedgerItem] = field(default_factory=list)


def record(engine: Engine, entry: LedgerEntry) -> None:
    now = db.utcnow_iso()
    session = entry.session_id
    if session is None:
        sessions = {it.session_id for it in entry.items if it.session_id}
        session = sessions.pop() if len(sessions) == 1 else None
    with engine.begin() as conn:
        conn.execute(insert(db.ingest_requests).values(
            request_id=entry.request_id,
            route=entry.route,
            blob_sha256=entry.blob_sha256,
            logical_payload_bytes=entry.logical_payload_bytes,
            http_status=entry.http_status,
            result=entry.result,
            session_id=session,
            client_request_id=entry.client_request_id,
            received_at=now,
        ))
        if entry.items:
            conn.execute(insert(db.ingest_items), [
                {
                    "request_id": entry.request_id,
                    "item_index": it.item_index,
                    "event_id": it.event_id,
                    "result": it.result,
                    "http_status": it.http_status,
                    "delivery_attempt": it.delivery_attempt,
                    "delivery_mode": it.delivery_mode,
                    "session_id": it.session_id,
                }
                for it in entry.items
            ])

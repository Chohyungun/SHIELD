"""요청 원장(D2) — 수집 · blob 요청마다 1행, 묶음 항목마다 1행.

세션 바이트 합계는 이 원장의 요청 행을 한 번씩 더해 낸다. 지표 이름은 논리 payload 바이트
(앱이 읽은 HTTP 요청 본문 길이) 이며 wire 바이트가 아니다.
원장 쓰기는 수집 트랜잭션과 분리돼 있다: 수집 커밋 뒤 · 원장 기록 전에 프로세스가 죽으면
그 요청 1건이 원장에서 빠질 수 있다(이벤트 행의 attempt_count 는 남는다).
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

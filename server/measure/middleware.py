"""측정 미들웨어(순수 ASGI) — 수집 · 묶음 · blob 업로드 요청마다 request_metrics 1행.

- body_bytes_in: 앱이 실제로 읽은 요청 본문 바이트(= 원장 logical_payload_bytes 와 같아야 한다).
- header_bytes_in: 요청 헤더 '이름: 값\\r\\n' 길이 합(근사). 요청 줄 · TCP · TLS · 무선 오버헤드는 빠진다.
- body_bytes_out: 응답 본문 바이트.
- 단계 시각: 요청 시작부터 body_read · validated · committed · report_ready · notify_logged · 끝(ms).
wire 바이트가 아니다(검증 항목). 측정 행 쓰기 실패는 요청 결과를 바꾸지 않는다.
"""

from __future__ import annotations

import logging
import time

import anyio
from sqlalchemy import Engine, insert

from server import db
from server.measure import timings

log = logging.getLogger("nova508.measure")


def _route(method: str, path: str) -> str | None:
    if method == "POST" and path == "/api/v1/events":
        return "events"
    if method == "POST" and path == "/api/v1/sync/batch":
        return "sync/batch"
    if method == "PUT" and path.startswith("/api/v1/blobs/"):
        return "blobs"
    return None


class MeasureMiddleware:
    def __init__(self, app, engine: Engine):
        self.app = app
        self.engine = engine

    async def __call__(self, scope, receive, send):
        route = _route(scope.get("method", ""), scope.get("path", "")) \
            if scope["type"] == "http" else None
        if route is None:
            return await self.app(scope, receive, send)
        ctx, token = timings.start()
        headers = scope.get("headers") or []
        tally = {"in": 0, "out": 0, "status": 500}
        session = next((v.decode("latin-1") for k, v in headers if k == b"x-nova508-session"), None)

        async def recv():
            msg = await receive()
            if msg["type"] == "http.request":
                tally["in"] += len(msg.get("body", b""))
            return msg

        async def snd(msg):
            if msg["type"] == "http.response.start":
                tally["status"] = msg["status"]
            elif msg["type"] == "http.response.body":
                tally["out"] += len(msg.get("body", b""))
            await send(msg)

        try:
            await self.app(scope, recv, snd)
        finally:
            timings.reset(token)
            total = round((time.monotonic_ns() - ctx["t0"]) / 1e6, 3)
            row = {
                "request_id": ctx["request_id"], "route": route, "status": tally["status"],
                "header_bytes_in": sum(len(k) + len(v) + 4 for k, v in headers),
                "body_bytes_in": tally["in"], "body_bytes_out": tally["out"],
                "session_header": session, "total_ms": total, "received_at": db.utcnow_iso(),
                **{f"{s}_ms": timings.elapsed_ms(ctx, s) for s in timings.STAGES},
            }
            try:
                await anyio.to_thread.run_sync(self._write, row)
            except Exception:  # 측정 기록 실패가 응답을 바꾸면 안 된다 — 경고만 남긴다
                log.warning("request_metrics 기록 실패: %s", row["request_id"], exc_info=True)

    def _write(self, row: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(db.request_metrics).values(**row))

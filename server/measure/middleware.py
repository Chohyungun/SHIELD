"""이벤트 수집, 묶음 동기화, blob 업로드의 ASGI 요청을 하나씩 측정한다.

body_bytes_in은 앱이 읽은 요청 본문의 길이다. 본문을 읽은 수집 경로는
같은 길이를 요청 기록의 logical_payload_bytes에도 남긴다.
body_bytes_out은 응답 본문의 길이다. header_bytes_in은 각 헤더를
'이름: 값\\r\\n'으로 보았을 때의 길이 합으로 근사하며, 요청 줄과 TCP,
TLS, 무선 계층 오버헤드는 빠진다.

본문 읽기(body_read), 검증(validated), 커밋(committed), 보고서 준비(report_ready),
알림 기록(notify_logged), 요청 종료까지 걸린 시간을 시작점부터 밀리초로 잰다.
본문 길이와 시각은 request_metrics에 저장한다. 측정 저장이 실패해도 원래
요청의 결과를 반환한다.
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

"""API 공통 — 토큰 검사 · 본문 크기 제한 읽기 · 오류 응답 · 원장 기록."""

from __future__ import annotations

import hmac
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from server import ledger
from server.measure import timings


class PayloadTooLarge(Exception):
    """bytes_read = 거부하기 전에 이미 읽은 본문 바이트(Content-Length 로 읽기 전 거부하면 0)."""

    def __init__(self, bytes_read: int = 0):
        super().__init__(bytes_read)
        self.bytes_read = bytes_read


def services(request: Request):
    return request.app.state.services


def new_request_id() -> str:
    # 측정 미들웨어가 연 요청이면 그 id 를 쓴다(원장 · request_metrics 를 잇는다)
    return timings.current_request_id() or str(uuid.uuid4())


def error_response(http_status: int, status: str, code: str, message: str,
                   detail=None) -> JSONResponse:
    error = {"code": code, "message": message}
    if detail is not None:
        error["detail"] = detail
    return JSONResponse({"status": status, "error": error}, status_code=http_status)


def token_error(request: Request) -> JSONResponse | None:
    """쓰기 API 의 Bearer 토큰. 서버에 토큰이 없으면 503(토큰 없이 열어 두지 않는다)."""
    expected = services(request).config.ingest_token
    if expected is None:
        return error_response(503, "unavailable", "token_not_configured",
                              "서버에 수집 토큰이 설정되지 않았다(NOVA508_INGEST_TOKEN)")
    got = request.headers.get("authorization", "")
    scheme, _, token = got.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), expected.encode()):
        return error_response(401, "unauthorized", "unauthorized", "Bearer 토큰이 없거나 틀리다")
    return None


async def read_body_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise PayloadTooLarge(0)
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > limit:
            raise PayloadTooLarge(len(buf))  # 원장에 읽은 양을 남긴다(1024d I3)
    timings.mark("body_read")
    return bytes(buf)


async def record(request: Request, entry: ledger.LedgerEntry) -> None:
    entry.client_request_id = entry.client_request_id or request.headers.get("x-request-id")
    await run_in_threadpool(ledger.record, services(request).engine, entry)


async def parse_json_body(request: Request, model, limit: int = 256 * 1024):
    """(검증된 모델, None) 또는 (None, 422 응답). 토큰 검사 뒤에 부른다."""
    try:
        raw = await read_body_limited(request, limit)
    except PayloadTooLarge:
        return None, error_response(413, "invalid", "too_large", "본문이 상한을 넘는다")
    try:
        return model.model_validate_json(raw), None
    except ValidationError as exc:
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                  for e in exc.errors()]
        return None, error_response(422, "invalid", "schema", "요청 본문 검증 실패", detail)

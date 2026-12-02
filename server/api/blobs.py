"""blob 업로드 · 조회 API. 업로드는 X-Nova508-Data-Origin 헤더 필수(fail-closed)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from server.api.common import (
    PayloadTooLarge,
    error_response,
    new_request_id,
    read_body_limited,
    record,
    services,
    token_error,
)
from server.blobs import ALLOWED_CONTENT_TYPES, BlobError, BlobStore
from server.ledger import LedgerEntry
from server.measure import timings

router = APIRouter()
DATA_ORIGINS = frozenset({"synthetic", "aihub_71447", "own_capture"})


@router.put("/api/v1/blobs/{sha256}")
async def put_blob(sha256: str, request: Request):
    svc = services(request)
    rid = new_request_id()
    session = request.headers.get("x-nova508-session")

    async def done(resp, nbytes=0, result=None):
        status = result or ("rejected" if resp.status_code >= 400 else "ok")
        await record(request, LedgerEntry(rid, "blobs", nbytes, resp.status_code, status,
                                          blob_sha256=sha256 if len(sha256) == 64 else None,
                                          session_id=session))
        return resp

    if (resp := token_error(request)) is not None:
        return await done(resp)
    if svc.config.own_camera_live:
        return await done(error_response(403, "forbidden", "outside_camera_scope",
                                         "직접 촬영 알림 세션은 사진을 업로드하지 않는다"))
    try:
        BlobStore.check_sha(sha256)
    except BlobError as exc:
        return await done(error_response(exc.http_status, "invalid", exc.code, exc.message))
    origin = request.headers.get("x-nova508-data-origin")
    if origin != "synthetic" and not svc.config.real_data_allowed:
        return await done(error_response(
            403, "forbidden", "real_data_not_approved",
            "X-Nova508-Data-Origin 이 synthetic 이 아니면(없음 포함) 실데이터로 보고 거부한다"))
    if origin not in DATA_ORIGINS:
        return await done(error_response(422, "invalid", "origin_required",
                                         "X-Nova508-Data-Origin 헤더가 필요하다"))
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype not in ALLOWED_CONTENT_TYPES:
        return await done(error_response(415, "invalid", "unsupported_media_type",
                                         f"허용하지 않는 content-type {ctype!r}"))
    try:
        data = await read_body_limited(request, svc.config.max_blob_bytes)
    except PayloadTooLarge as exc:
        return await done(error_response(413, "invalid", "too_large",
                                         f"blob 이 {svc.config.max_blob_bytes} 바이트를 넘는다"),
                          exc.bytes_read)
    try:
        result = await run_in_threadpool(svc.blobs.put, sha256, data, ctype, origin)
    except BlobError as exc:
        return await done(error_response(exc.http_status, "invalid", exc.code, exc.message),
                          len(data))
    except Exception:
        await done(Response(status_code=500), len(data), "server_error")
        raise
    timings.mark("committed")
    http = 201 if result == "created" else 200
    resp = Response(
        content=f'{{"status":"{result}","sha256":"{sha256}","bytes":{len(data)}}}',
        media_type="application/json", status_code=http,
    )
    return await done(resp, len(data), result)


@router.head("/api/v1/blobs/{sha256}")
def head_blob(sha256: str, request: Request):
    try:
        row = services(request).blobs.lookup(sha256)
    except BlobError:
        return Response(status_code=422)
    return Response(status_code=200 if row is not None else 404)


@router.get("/api/v1/blobs/{sha256}")
def get_blob(sha256: str, request: Request):
    store = services(request).blobs
    try:
        row = store.lookup(sha256)
    except BlobError as exc:
        return error_response(exc.http_status, "invalid", exc.code, exc.message)
    if row is None:
        return error_response(404, "not_found", "not_found", "blob 이 없다")
    return FileResponse(store.path(sha256), media_type=row.content_type,
                        headers={"X-Content-Type-Options": "nosniff",
                                 "Cache-Control": "private, max-age=3600"})

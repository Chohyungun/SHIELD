"""Receive v1 bundle manifests and JPEGs over the Report6 loopback listener.

The phone reaches this listener over USB forwarding. The API checks that both
ends of the connection are on 127.0.0.1, then checks the ingestion token.
"""
from __future__ import annotations

import re
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from server.api.common import (
    PayloadTooLarge,
    error_response,
    parse_json_body,
    read_body_limited,
    services,
    token_error,
)
from server.report.bundles import BundleError
from server.schemas.report_bundle import Commit

router = APIRouter(prefix="/api/v1/bundles")
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
SHA256 = re.compile(r"[a-f0-9]{64}")


def _guard(request):
    svc = services(request)
    local = request.scope.get("server")
    peer = request.scope.get("client")
    if svc.bundles is None or not local or not peer or local[0] != "127.0.0.1" \
            or peer[0] != "127.0.0.1":
        return error_response(404, "not_found", "not_found", "USB 수신 경로가 없다")
    return token_error(request)


def _error(exc):
    return error_response(exc.status, "error", exc.code, exc.message, exc.detail)


@router.put("/{bundle_id}/manifest")
async def put_manifest(request: Request, bundle_id: UUID):
    if (response := _guard(request)) is not None:
        return response
    try:
        raw = await read_body_limited(request, MAX_MANIFEST_BYTES)
        result, created = await run_in_threadpool(
            services(request).bundles.stage, str(bundle_id), raw)
    except PayloadTooLarge:
        return error_response(413, "invalid", "manifest_too_large", "manifest가 상한을 넘는다")
    except (ValueError, RecursionError):
        return error_response(422, "invalid", "manifest_schema", "묶음 또는 설명 형식을 확인해야 한다")
    except BundleError as exc:
        return _error(exc)
    return JSONResponse(result, status_code=201 if created else 200)


@router.get("/{bundle_id}/status")
def status(request: Request, bundle_id: UUID):
    if (response := _guard(request)) is not None:
        return response
    try:
        return services(request).bundles.status(str(bundle_id))
    except BundleError as exc:
        return _error(exc)


@router.put("/{bundle_id}/frames/{frame_sha256}")
async def put_frame(request: Request, bundle_id: UUID, frame_sha256: str):
    if (response := _guard(request)) is not None:
        return response
    if not SHA256.fullmatch(frame_sha256):
        return error_response(422, "invalid", "bad_sha256", "사진 SHA-256 형식이 다르다")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "image/jpeg":
        return error_response(415, "invalid", "jpeg_required", "image/jpeg 형식이 필요하다")
    bundle_id = str(bundle_id)
    svc = services(request).bundles
    try:
        frame = await run_in_threadpool(svc.frame_contract, bundle_id, frame_sha256)
        data = await read_body_limited(request, frame["bytes"])
        created = await run_in_threadpool(svc.put_frame, bundle_id, frame_sha256, frame, data)
    except PayloadTooLarge:
        return error_response(413, "invalid", "image_too_large", "선언된 사진 크기를 넘는다")
    except BundleError as exc:
        return _error(exc)
    except OSError:
        return error_response(503, "unavailable", "storage_failure", "사진을 저장할 수 없다")
    return JSONResponse({"frame_sha256": frame_sha256}, status_code=201 if created else 200)


@router.post("/{bundle_id}/commit")
async def commit(request: Request, bundle_id: UUID):
    if (response := _guard(request)) is not None:
        return response
    body, response = await parse_json_body(request, Commit, limit=1024)
    if response is not None:
        return response
    try:
        return await run_in_threadpool(
            services(request).bundles.commit, str(bundle_id), body.manifest_sha256)
    except BundleError as exc:
        return _error(exc)
    except OSError:
        return error_response(503, "unavailable", "storage_failure", "사진을 확인할 수 없다")

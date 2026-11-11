"""모델 등록 · 현재 배포 모델 API. 쓰기는 Bearer 토큰 필요. 폰도 GET current 로 조회할 수 있다."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.concurrency import run_in_threadpool

from server import models_registry
from server.api.common import error_response, parse_json_body, services, token_error
from server.schemas.event_v0 import Sha256Hex, ShortText

router = APIRouter()
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class ModelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: ShortText
    model_version: ShortText
    artifact_sha256: Sha256Hex
    class_map_version: ShortText
    precision: Literal["fp32", "fp16", "int8"] | None = None
    note: Annotated[str, StringConstraints(max_length=1000)] | None = None


class DeployIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: ShortText
    model_version: ShortText
    artifact_sha256: Sha256Hex
    set_by: Name
    note: Annotated[str, StringConstraints(max_length=1000)] | None = None


@router.get("/api/v1/models")
def list_models(request: Request):
    return models_registry.listing(services(request).engine)


@router.post("/api/v1/models")
async def post_model(request: Request):
    if (resp := token_error(request)) is not None:
        return resp
    body, resp = await parse_json_body(request, ModelIn)
    if resp is not None:
        return resp
    result = await run_in_threadpool(models_registry.register, services(request).engine,
                                     **body.model_dump())
    return JSONResponse({"status": result}, status_code=201 if result == "created" else 200)


@router.get("/api/v1/models/current")
def get_current(request: Request):
    cur = models_registry.current(services(request).engine)
    if cur is None:
        return error_response(404, "none", "no_deployment", "배포 모델이 지정되지 않았다")
    return {"current": cur}


@router.put("/api/v1/models/current")
async def put_current(request: Request):
    if (resp := token_error(request)) is not None:
        return resp
    body, resp = await parse_json_body(request, DeployIn)
    if resp is not None:
        return resp
    try:
        cur = await run_in_threadpool(models_registry.deploy, services(request).engine,
                                      **body.model_dump())
    except models_registry.ModelError as exc:
        return error_response(exc.http_status, "invalid", exc.code, exc.message)
    return {"current": cur}

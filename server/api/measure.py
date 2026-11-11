"""측정 API — 서버 시각(시계 차 추정용) · 폰 쪽 시각 업로드 · 세션 내보내기.

두 기기 시계를 단순히 빼지 않는다(연구설계 §8). 폰은 GET /api/v1/time 왕복으로 시계 차를 추정하고
오차 한계 ±RTT/2 를 함께 올린다. 서버는 받은 값을 원자료로만 보관한다.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import insert
from starlette.concurrency import run_in_threadpool

from server import db
from server.api.common import error_response, parse_json_body, services, token_error
from server.measure.export import export_session
from server.schemas.event_v0 import Ident

router = APIRouter()
BOOT_ID = str(uuid.uuid4())  # 프로세스마다 다르다 — monotonic 값은 같은 boot_id 안에서만 비교
Stage = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]


class OffsetEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    offset_ms: float
    rtt_ms: Annotated[float, Field(ge=0)]
    method: Annotated[str, StringConstraints(min_length=1, max_length=64)]


class TimingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: Annotated[str, StringConstraints(max_length=64)] | None = None
    stage: Stage
    t_ns: Annotated[int, Field(ge=0)]


class ClientTimingsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: Ident
    device_id: Ident
    clock: Literal["phone_monotonic"]
    offset_estimate: OffsetEstimate | None = None
    records: Annotated[list[TimingRecord], Field(min_length=1, max_length=1000)]


@router.get("/api/v1/time")
def server_time():
    return {
        "server_wall_utc": db.utcnow_iso(),
        "server_monotonic_ns": time.monotonic_ns(),
        "boot_id": BOOT_ID,
        "note": "서버 시계 값이다. 폰 시계와 단순히 빼지 말고 왕복 시간(RTT) 으로 시계 차를 추정해 ±RTT/2 를 함께 적는다.",
    }


@router.post("/api/v1/measure/client-timings")
async def post_client_timings(request: Request):
    if (resp := token_error(request)) is not None:
        return resp
    body, resp = await parse_json_body(request, ClientTimingsIn)
    if resp is not None:
        return resp
    upload_id = str(uuid.uuid4())
    offset = json.dumps(body.offset_estimate.model_dump(), sort_keys=True) \
        if body.offset_estimate else None
    now = db.utcnow_iso()

    def store():
        with services(request).engine.begin() as conn:
            conn.execute(insert(db.client_timings), [
                {"session_id": body.session_id, "device_id": body.device_id,
                 "event_id": r.event_id, "stage": r.stage, "t_ns": r.t_ns, "clock": body.clock,
                 "offset_json": offset, "upload_request_id": upload_id, "received_at": now}
                for r in body.records
            ])

    await run_in_threadpool(store)
    return JSONResponse({"stored": len(body.records), "upload_request_id": upload_id},
                        status_code=201)


@router.get("/api/v1/measure/sessions/{session_id}")
def get_session(request: Request, session_id: str):
    found = export_session(services(request).engine, session_id)
    if found is None:
        return error_response(404, "not_found", "not_found", "측정 세션 기록이 없다")
    return found

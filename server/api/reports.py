"""보고서 조회 · 수정 판 · 검토 행위 · 다시 생성 API. 쓰기는 Bearer 토큰 필요."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from server.api.common import error_response, parse_json_body, services, token_error
from server.report.service import ReportError

router = APIRouter()

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
SectionText = Annotated[str, StringConstraints(max_length=20000)]
SectionKey = Literal["observations", "causes", "checks", "actions"]


class EditIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_revision: Annotated[int, Field(ge=1)]
    sections: Annotated[dict[SectionKey, SectionText], Field(min_length=1)]
    editor: Name
    note: Note


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "reject", "retake", "reopen"]
    reviewer: Name
    note: Note
    revision: Annotated[int, Field(ge=1)]  # 검토자가 읽은 판(최신판과 다르면 409)
    review_duration_ms: Annotated[int, Field(ge=0)] | None = None


def _err(exc: ReportError):
    return error_response(exc.http_status, "error", exc.code, exc.message)


@router.get("/api/v1/events/{event_id}/report")
def get_report(request: Request, event_id: str):
    found = services(request).reports.get_for_event(event_id)
    if found is None:
        return error_response(404, "not_found", "not_found", "이벤트 · 보고서가 없다")
    return found


@router.get("/api/v1/reports/{report_id}/revisions")
def get_revisions(request: Request, report_id: int):
    found = services(request).reports.history(report_id)
    if found is None:
        return error_response(404, "not_found", "not_found", "보고서가 없다")
    return found


@router.post("/api/v1/reports/{report_id}/revisions", status_code=201)
async def post_revision(request: Request, report_id: int):
    if (resp := token_error(request)) is not None:
        return resp
    body, resp = await parse_json_body(request, EditIn)
    if resp is not None:
        return resp
    try:
        rev = await run_in_threadpool(
            services(request).reports.edit, report_id, base_revision=body.base_revision,
            sections=dict(body.sections), editor=body.editor, note=body.note)
    except ReportError as exc:
        return _err(exc)
    return {"report_id": report_id, "revision": rev}


@router.post("/api/v1/reports/{report_id}/review")
async def post_review(request: Request, report_id: int):
    if (resp := token_error(request)) is not None:
        return resp
    body, resp = await parse_json_body(request, ReviewIn)
    if resp is not None:
        return resp
    try:
        status = await run_in_threadpool(
            services(request).reports.review, report_id, action=body.action,
            reviewer=body.reviewer, note=body.note, revision=body.revision,
            review_duration_ms=body.review_duration_ms)
    except ReportError as exc:
        return _err(exc)
    return {"report_id": report_id, "status": status}


@router.post("/api/v1/reports/{report_id}/regenerate")
async def post_regenerate(request: Request, report_id: int):
    if (resp := token_error(request)) is not None:
        return resp
    try:
        status = await run_in_threadpool(services(request).reports.regenerate, report_id)
    except ReportError as exc:
        return _err(exc)
    return {"report_id": report_id, "status": status}

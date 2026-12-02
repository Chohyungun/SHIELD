"""검사 이벤트와 보고서의 서버 렌더링 화면.

기본 서버는 인증 없이 127.0.0.1에서 접근한다. 쓰기 폼은 Origin 또는
Referer가 같은 출처인 요청만 받는다. Jinja2의 자동 이스케이프를 사용하며
외부 스크립트와 글꼴을 불러오지 않는다.
화면의 main[data-state] 값은 loading, empty, filtered-empty, error, ready 중 하나다.
"""

from __future__ import annotations

import difflib
import itertools
import json
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from server import db, models_registry, queries
from server.notify.bundles import NAMES as BUNDLE_CLASSES
from server.notify.status import listing as notification_listing
from server.notify.worker import resume_failed
from server.report.bundle_view import explanation_evidence, report_fields
from server.report.gradcam import CHECKPOINT_SHA, METHOD, MODEL_SHA
from server.report.service import TRANSITIONS, ReportError
from server.report.template_v02 import TIME_BASIS_KO
from server.report.template_v1 import HOLD_REASON_KO, SECTION_KEYS, SECTION_TITLES
from webapp.report_view import SYSTEM_GENERATORS, blocks
from webapp.report_view import present as present_report

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
templates = Jinja2Templates(directory=HERE / "templates")
router = APIRouter()

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
       "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
REPORT_STATUS_KO = {
    "pending": "생성 대기", "draft": "초안", "approved": "승인됨", "rejected": "반려됨",
    "retake_requested": "재촬영 요청됨", "failed": "생성 실패", None: "없음",
}
ACTION_KO = {"approve": "승인", "reject": "반려", "retake": "재촬영 요청", "reopen": "재개"}
MODEL_STATUS_KO = {"current": "현재 모델", "stale": "이전 모델", "unknown": "배포 미지정"}
POLICY_KO = {"full": "원본", "roi": "ROI", "metadata": "메타데이터"}
SOURCE_KO = {
    "phone_camera_airborne": "드론 탑재 폰(비행)", "phone_camera_handheld": "손에 든 폰(지상)",
    "file_replay": "파일 재생", "synthetic": "합성", "phone_camera": "폰 카메라(v0)",
    "drone_stream": "드론 영상 수신(v0)",
}


def _utc(s: str | None) -> str:
    if not s:
        return "—"
    return s.replace("T", " ").split(".")[0].rstrip("Z") + " UTC"


def _phone(s: str | None) -> str:
    if not s:
        return "—"
    date, _, rest = s.partition("T")
    clock, offset = rest[:8], rest[-6:]
    return f"{date} {clock} {offset}"


templates.env.filters.update(utc=_utc, phone=_phone)
templates.env.globals.update(REPORT_STATUS_KO=REPORT_STATUS_KO, ACTION_KO=ACTION_KO,
                             MODEL_STATUS_KO=MODEL_STATUS_KO, POLICY_KO=POLICY_KO,
                             SOURCE_KO=SOURCE_KO, SECTION_TITLES=SECTION_TITLES,
                             SECTION_KEYS=SECTION_KEYS,
                             HOLD_REASON_KO={**HOLD_REASON_KO, "overexposed": "과노출",
                                             "camera_error": "카메라 오류"},
                             TIME_BASIS_KO=TIME_BASIS_KO)


def _svc(request: Request):
    return request.app.state.services


def _common(request: Request) -> dict:
    svc = _svc(request)
    with svc.engine.connect() as conn:
        current = queries.current_deployment(conn)
    cfg = svc.config
    return {"current_model": current, "model_unknown": False,
            "notify_requested_mode": cfg.notify_mode if cfg.notify_mode in ("live", "dry_run")
                                     else "invalid",
            "notify_effective_mode": cfg.effective_notify_mode,
            "notify_warnings": cfg.notify_warnings,
            "notify_worker_error": getattr(svc.notify_sink, "last_error", None) is not None,
            "synthetic_only": not svc.config.real_data_allowed,
            "bundle_workspace": svc.config.report6_enabled}


def _page(request: Request, name: str, ctx: dict, status: int = 200) -> HTMLResponse:
    resp = templates.TemplateResponse(request, name, ctx, status_code=status)
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "same-origin"
    return resp


def _error(request: Request, status: int, title: str, message: str,
           with_common: bool = True) -> HTMLResponse:
    ctx = {"page_state": "error", "code": status, "title": title, "message": message,
           "current_model": None, "model_unknown": True,
           "synthetic_only": not _svc(request).config.real_data_allowed}
    if with_common:
        try:
            ctx.update(_common(request))
        except SQLAlchemyError:
            pass
    return _page(request, "error.html", ctx, status)


def _db_down(request: Request) -> HTMLResponse:
    # 내부 오류 문구 · 스택 트레이스를 화면에 내보내지 않는다
    return _error(request, 503, "저장소를 읽을 수 없다",
                  "서버 저장소(SQLite) 에 접근하지 못했다. 잠시 뒤 다시 시도하거나 운영자 로그를 본다.",
                  with_common=False)


def _origin_error(request: Request) -> HTMLResponse | None:
    expected = f"{request.url.scheme}://{request.url.netloc}"
    origin = request.headers.get("origin")
    if origin is not None:
        ok = origin == expected
    else:
        ref = request.headers.get("referer")
        ok = ref is not None and (ref == expected or ref.startswith(expected + "/"))
    if ok:
        return None
    return _error(request, 403, "요청을 받지 않았다", "같은 출처의 화면에서 보낸 폼만 받는다.")


def _opt_int(v: str | None) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def _filters(request: Request) -> tuple[queries.EventFilters, dict]:
    q = request.query_params
    hold = {"true": True, "false": False}.get(q.get("hold", ""))
    review = q.get("review_status") or None
    model_status = q.get("model_status") if q.get("model_status") in ("current", "stale") else None
    f = queries.EventFilters(site_id=q.get("site_id") or None,
                             class_index=_opt_int(q.get("class_index")), hold=hold,
                             review_status=review if review in REPORT_STATUS_KO else None,
                             model_status=model_status)
    raw = {k: q.get(k, "") for k in ("site_id", "class_index", "hold", "review_status",
                                     "model_status")}
    return f, raw


def _class_summary(svc, item: dict) -> list[tuple[str, int]]:
    cmap = svc.class_maps.get(item["class_map_version"])
    return [(cmap.name(int(k)) if cmap else f"클래스 {k}", v)
            for k, v in item["class_counts"].items()]


def _list_ctx(request: Request) -> dict:
    svc = _svc(request)
    filters, raw = _filters(request)
    cursor = _opt_int(request.query_params.get("cursor"))
    limit = min(max(_opt_int(request.query_params.get("limit")) or 50, 1), 200)
    items, next_cursor = queries.list_events(svc.engine, filters, cursor, limit)
    for it in items:
        it["class_summary"] = _class_summary(svc, it)
    total = queries.count_events(svc.engine)
    if total == 0:
        state = "empty"
    elif not items:
        state = "filtered-empty"
    else:
        state = "ready"
    keep = {k: v for k, v in raw.items() if v}
    if limit != 50:
        keep["limit"] = str(limit)
    next_url = f"/?{urlencode({**keep, 'cursor': next_cursor})}" if next_cursor else None
    return {"page_state": state, "items": items, "filters": raw, "total": total,
            "filtered": filters.active() or cursor is not None, "next_url": next_url,
            "first_url": f"/?{urlencode(keep)}" if cursor else None,
            "refresh_seconds": svc.config.list_refresh_seconds,
            "query_string": request.url.query}


@router.get("/", response_class=HTMLResponse)
def events_page(request: Request):
    try:
        ctx = {**_common(request), **_list_ctx(request)}
    except SQLAlchemyError:
        return _db_down(request)
    name = "events_list_v02.html" if any(it.get("time_basis") for it in ctx["items"]) else "events_list.html"
    return _page(request, name, ctx)


@router.get("/fragments/events-table", response_class=HTMLResponse)
def events_fragment(request: Request):
    try:
        ctx = _list_ctx(request)
    except SQLAlchemyError:
        return HTMLResponse("저장소를 읽을 수 없다", status_code=503)
    name = "_events_table_v02.html" if any(it.get("time_basis") for it in ctx["items"]) else "_events_table.html"
    return _page(request, name, ctx)


def _event_ctx(request: Request, event_id: str) -> dict | None:
    svc = _svc(request)
    found = queries.get_event(svc.engine, event_id)
    if found is None:
        return None
    ev, srv = found["event"], found["server"]
    cmap = svc.class_maps.get(ev["model"]["class_map_version"])
    dets = [{"idx": i, "name": cmap.name(d["class_index"]) if cmap else str(d["class_index"]),
             "class_index": d["class_index"], "category_id": d["category_id"],
             "score": d["score"], "bbox": d["bbox_xywh"]}
            for i, d in enumerate(ev["detections"])]
    policy = ev["transfer"]["policy"]
    uploads = srv["uploads"]
    if policy == "metadata":
        image_state = "not-sent"
    elif policy == "full":
        image_state = "full" if uploads and uploads[0]["present"] else "pending"
    else:
        image_state = "roi"
    with svc.engine.connect() as conn:
        attempts = conn.execute(
            select(db.ingest_items.c.result, db.ingest_items.c.http_status,
                   db.ingest_items.c.delivery_attempt, db.ingest_items.c.delivery_mode,
                   db.ingest_requests.c.received_at, db.ingest_requests.c.route)
            .select_from(db.ingest_items.join(
                db.ingest_requests,
                db.ingest_requests.c.request_id == db.ingest_items.c.request_id))
            .where(db.ingest_items.c.event_id == event_id)
            .order_by(db.ingest_requests.c.seq)).all()
    notifs = notification_listing(svc.engine, event_id)
    return {"ev": ev, "srv": srv, "dets": dets, "image_state": image_state,
            "roi_uploads": [u for u in uploads if u["role"] == "roi"],
            "full_upload": uploads[0] if policy == "full" and uploads else None,
            "attempts": attempts, "notifications": notifs,
            "declared_total": sum(u["declared_bytes"] for u in uploads),
            "stored_total": sum(u["stored_bytes"] or 0 for u in uploads)}


@router.get("/events/{event_id}", response_class=HTMLResponse)
def event_page(request: Request, event_id: str):
    try:
        e = _event_ctx(request, event_id)
        if e is None:
            return _error(request, 404, "이벤트가 없다", f"이벤트 {event_id} 를 찾지 못했다.")
        ctx = {**_common(request), **e, "page_state": "ready"}
    except SQLAlchemyError:
        return _db_down(request)
    name = ("event_detail_v02.html" if e["ev"]["schema_version"] == "nova508.inspection_event.v0.2"
            else "event_detail.html")
    return _page(request, name, ctx)


def _report_page(request: Request, event_id: str, message: str | None = None,
                 status: int = 200, *, mode_override: str | None = None,
                 form_values: dict | None = None) -> HTMLResponse:
    try:
        e = _event_ctx(request, event_id)
        if e is None:
            return _error(request, 404, "이벤트가 없다", f"이벤트 {event_id} 를 찾지 못했다.")
        rep = _svc(request).reports.get_for_event(event_id)
        st = rep["status"] if rep else None
        if st == "pending":
            state = "loading"
        elif st in ("failed", None):
            state = "error"
        else:
            state = "ready"
        original, facts = None, None
        if rep and rep["revision"]:
            with _svc(request).engine.connect() as conn:
                first = conn.execute(select(db.report_revisions.c.generator,
                                            db.report_revisions.c.sections_json,
                                            db.report_revisions.c.facts_json).where(
                    db.report_revisions.c.report_id == rep["report_id"],
                    db.report_revisions.c.revision == 1)).first()
            if first and first.generator in SYSTEM_GENERATORS:
                original = json.loads(first.sections_json)
                facts = json.loads(first.facts_json) if first.facts_json else None
        actions = [a for (frm, a) in TRANSITIONS if frm == st]
        mode = mode_override or request.query_params.get("mode", "read")
        if mode not in ("read", "edit", "review", "evidence", "analysis"):
            mode = "read"
        if mode == "edit" and st != "draft" and not form_values:
            mode = "read"
        view = present_report(rep, e, original, facts)
        values = form_values or {}
        edit_blocks = {k: blocks(values[f"section_{k}"]) if f"section_{k}" in values
                       else view["sections"].get(k, []) for k in SECTION_KEYS}
        ctx = {**_common(request), **e, "page_state": state, "rep": rep, "actions": actions,
               "editable": st == "draft", "message": message,
               "report_view": view, "report_mode": mode,
               "form_values": values, "edit_blocks": edit_blocks}
    except SQLAlchemyError:
        return _db_down(request)
    name = ("report_review_v02.html" if e["ev"]["schema_version"] == "nova508.inspection_event.v0.2"
            else "report_review.html")
    return _page(request, name, ctx, status)


@router.get("/events/{event_id}/report", response_class=HTMLResponse)
def report_page(request: Request, event_id: str):
    return _report_page(request, event_id)


def _norm_text(s: str) -> str:
    return s.replace("\r\n", "\n").strip("\n") + "\n"


def _subject_report(request, subject_id, is_bundle):
    reports = _svc(request).reports
    return (reports.get_for_bundle if is_bundle else reports.get_for_event)(subject_id)


def _report_url(subject_id, is_bundle):
    collection = "bundles" if is_bundle else "events"
    return f"/{collection}/{subject_id}/report"


@router.post("/events/{event_id}/report/edit", response_class=HTMLResponse)
async def report_edit(request: Request, event_id: str):
    return await _report_edit(request, event_id)


async def _report_edit(request, event_id, *, is_bundle=False):
    if (resp := _origin_error(request)) is not None:
        return resp
    form = await request.form()
    svc = _svc(request)
    rep = await run_in_threadpool(_subject_report, request, event_id, is_bundle)
    page = _bundle_report if is_bundle else _report_page
    if rep is None or rep["revision"] is None:
        return page(request, event_id, "고칠 보고서 판이 없다.", 409)
    values = {str(k): str(v) for k, v in form.items()}

    def failed(message, status):
        return page(request, event_id, message, status, mode_override="edit", form_values=values)

    editor = str(form.get("editor") or "").strip()
    note = str(form.get("note") or "").strip()
    if not editor or not note:
        return failed("검토자 이름과 변경 사유를 적어야 한다.", 422)
    head = rep["revision"]["sections"]
    changed = {}
    for key in SECTION_KEYS:
        value = form.get(f"section_{key}")
        if value is None:
            continue
        text = _norm_text(str(value))
        if text != _norm_text(head.get(key, "")):
            changed[key] = text
    if not changed:
        return failed("바뀐 절이 없다.", 422)
    base = _opt_int(str(form.get("base_revision") or ""))
    if base is None:
        return failed("기준 판 번호가 없다.", 422)
    try:
        await run_in_threadpool(svc.reports.edit, rep["report_id"], base_revision=base,
                                sections=changed, editor=editor[:64], note=note[:1000])
    except ReportError as exc:
        return failed(exc.message, exc.http_status)
    return RedirectResponse(_report_url(event_id, is_bundle), status_code=303)


@router.post("/events/{event_id}/report/review", response_class=HTMLResponse)
async def report_review(request: Request, event_id: str):
    return await _report_review(request, event_id)


async def _report_review(request, event_id, *, is_bundle=False):
    if (resp := _origin_error(request)) is not None:
        return resp
    form = await request.form()
    svc = _svc(request)
    rep = await run_in_threadpool(_subject_report, request, event_id, is_bundle)
    page = _bundle_report if is_bundle else _report_page
    if rep is None:
        return _error(request, 404, "보고서가 없다", f"이벤트 {event_id} 의 보고서가 없다.")
    values = {str(k): str(v) for k, v in form.items()}

    def failed(message, status):
        return page(request, event_id, message, status, mode_override="review", form_values=values)

    action = str(form.get("action") or "")
    reviewer = str(form.get("reviewer") or "").strip()
    note = str(form.get("note") or "").strip()
    if action not in ACTION_KO:
        return failed("알 수 없는 검토 행위다.", 422)
    if not reviewer or not note:
        return failed("검토자 이름과 사유를 적어야 한다.", 422)
    revision = _opt_int(str(form.get("revision") or ""))
    if revision is None:
        return failed("검토한 판 번호가 없다 — 화면을 새로 고친 뒤 검토한다.", 422)
    duration = _opt_int(str(form.get("review_duration_ms") or ""))
    try:
        await run_in_threadpool(svc.reports.review, rep["report_id"], action=action,
                                reviewer=reviewer[:64], note=note[:1000], revision=revision,
                                review_duration_ms=duration if duration and duration >= 0 else None)
    except ReportError as exc:
        return failed(exc.message, exc.http_status)
    return RedirectResponse(_report_url(event_id, is_bundle), status_code=303)


@router.post("/events/{event_id}/report/regenerate", response_class=HTMLResponse)
async def report_regenerate(request: Request, event_id: str):
    return await _report_regenerate(request, event_id)


async def _report_regenerate(request, event_id, *, is_bundle=False):
    if (resp := _origin_error(request)) is not None:
        return resp
    svc = _svc(request)
    rep = await run_in_threadpool(_subject_report, request, event_id, is_bundle)
    if rep is None:
        return _error(request, 404, "보고서가 없다", f"이벤트 {event_id} 의 보고서가 없다.")
    try:
        await run_in_threadpool(svc.reports.regenerate, rep["report_id"])
    except ReportError as exc:
        page = _bundle_report if is_bundle else _report_page
        return page(request, event_id, exc.message, exc.http_status)
    return RedirectResponse(_report_url(event_id, is_bundle), status_code=303)


@router.get("/bundles", response_class=HTMLResponse)
def bundle_list(request: Request):
    svc = _svc(request)
    if svc.bundles is None:
        return _error(request, 404, "묶음 보고서가 없다", "묶음 보고서가 설정되지 않았다.")
    try:
        with svc.engine.connect() as conn:
            r = db.reports
            rows = conn.execute(select(r.c.bundle_id, r.c.report_id, r.c.status, r.c.created_at)
                                .where(r.c.bundle_id.is_not(None))
                                .order_by(r.c.report_id.desc())).all()
        ctx = {**_common(request), "rows": rows, "page_state": "ready" if rows else "empty"}
    except SQLAlchemyError:
        return _db_down(request)
    return _page(request, "bundle_list.html", ctx)


def _bundle_report(request, bundle_id, message=None, status=200, *, mode_override=None,
                   form_values=None):
    svc = _svc(request)
    try:
        found = svc.bundles.get(bundle_id) if svc.bundles else None
        rep = svc.reports.get_for_bundle(bundle_id) if found else None
        if rep is None:
            return _error(request, 404, "묶음 보고서가 없다", "접수한 보고서를 찾지 못했다.")
        manifest, facts = found
        mode = mode_override or request.query_params.get("mode", "read")
        state = {"pending": "loading", "failed": "error"}.get(rep["status"], "ready")
        local = request.scope.get("server") or (None, None)
        editable = local[0] == "127.0.0.1"
        ctx = {**_common(request), "manifest": manifest, "facts": facts, "rep": rep,
               "evidence": explanation_evidence(manifest.get("explanation"),
                                                facts.get("citations", [])),
               "page_state": state, "bundle_classes": BUNDLE_CLASSES,
               "report_fields": report_fields(manifest["bundle"]),
               "legacy_checkpoint": CHECKPOINT_SHA if manifest["bundle"]["model_sha"] == MODEL_SHA else None,
               "cam_method": METHOD,
               "actions": [a for frm, a in TRANSITIONS if frm == rep["status"]],
               "message": message, "mode": mode, "form_values": form_values or {},
               "can_modify": editable, "report_url": _report_url(bundle_id, is_bundle=True)}
    except SQLAlchemyError:
        return _db_down(request)
    return _page(request, "bundle_report.html", ctx, status)


@router.get("/bundles/{bundle_id}/report", response_class=HTMLResponse)
def bundle_report(request: Request, bundle_id: UUID):
    return _bundle_report(request, str(bundle_id))


@router.post("/bundles/{bundle_id}/report/edit", response_class=HTMLResponse)
async def bundle_edit(request: Request, bundle_id: UUID):
    return await _report_edit(request, str(bundle_id), is_bundle=True)


@router.post("/bundles/{bundle_id}/report/review", response_class=HTMLResponse)
async def bundle_review(request: Request, bundle_id: UUID):
    return await _report_review(request, str(bundle_id), is_bundle=True)


@router.post("/bundles/{bundle_id}/report/regenerate", response_class=HTMLResponse)
async def bundle_regenerate(request: Request, bundle_id: UUID):
    return await _report_regenerate(request, str(bundle_id), is_bundle=True)


@router.get("/bundles/{bundle_id}/report/history", response_class=HTMLResponse)
def bundle_history(request: Request, bundle_id: UUID):
    svc = _svc(request)
    rep = svc.reports.get_for_bundle(str(bundle_id)) if svc.bundles else None
    if rep is None:
        return _error(request, 404, "묶음 보고서가 없다", "접수한 보고서를 찾지 못했다.")
    return history_page(request, rep["report_id"])


@router.get("/bundles/{bundle_id}/report/frames/{sha}/cam/{box_index}", response_class=FileResponse)
def bundle_heatmap(request: Request, bundle_id: UUID, sha: str, box_index: int):
    return _bundle_media(request, bundle_id, sha, box_index)


@router.get("/bundles/{bundle_id}/report/frames/{sha}", response_class=FileResponse)
def bundle_photo(request: Request, bundle_id: UUID, sha: str):
    return _bundle_media(request, bundle_id, sha)


def _bundle_media(request, bundle_id, sha, box_index=None):
    from server.report.bundles import BundleError

    svc = _svc(request)
    try:
        path = svc.bundles.media(str(bundle_id), sha, box_index) if svc.bundles else None
    except BundleError:
        path = None
    if path is None:
        return _error(request, 404, "보고서 자료가 없다", "등록된 사진 또는 Grad-CAM을 찾지 못했다.")
    return FileResponse(path, media_type="image/jpeg" if box_index is None else "image/png",
                        headers={"X-Content-Type-Options": "nosniff",
                                 "Cache-Control": "private, no-store"})

def _diff(prev: str, cur: str) -> list[tuple[str, str]]:
    out = []
    for line in difflib.unified_diff(prev.splitlines(), cur.splitlines(), lineterm="", n=1):
        if line.startswith(("---", "+++")):
            continue
        kind = {"+": "diff-add", "-": "diff-del", "@": "diff-hunk"}.get(line[:1], "diff-ctx")
        out.append((kind, line))
    return out


@router.get("/reports/{report_id}/history", response_class=HTMLResponse)
def history_page(request: Request, report_id: int):
    try:
        h = _svc(request).reports.history(report_id)
        if h is None:
            return _error(request, 404, "보고서가 없다", f"보고서 {report_id} 를 찾지 못했다.")
        revs = h["revisions"]
        changes = []
        for prev, cur in itertools.pairwise(revs):
            secs = [(k, _diff(prev["sections"].get(k, ""), cur["sections"].get(k, "")))
                    for k in SECTION_KEYS if prev["sections"].get(k) != cur["sections"].get(k)]
            changes.append({"rev": cur, "sections": secs})
        state = "empty" if len(revs) <= 1 and not h["review_actions"] else "ready"
        is_bundle = "bundle_id" in h
        subject_id = h["bundle_id"] if is_bundle else h["event_id"]
        ctx = {**_common(request), "page_state": state, "h": h, "changes": changes,
               "report_url": _report_url(subject_id, is_bundle)}
    except SQLAlchemyError:
        return _db_down(request)
    return _page(request, "report_history.html", ctx)


@router.get("/models", response_class=HTMLResponse)
def models_page(request: Request):
    try:
        listing = models_registry.listing(_svc(request).engine)
        ctx = {**_common(request), **listing,
               "page_state": "ready" if listing["models"] else "empty"}
    except SQLAlchemyError:
        return _db_down(request)
    return _page(request, "models.html", ctx)


@router.get("/ops", response_class=HTMLResponse)
def ops_page(request: Request):
    try:
        engine = _svc(request).engine
        with engine.connect() as conn:
            conflicts = conn.execute(select(db.sync_conflicts)
                                     .order_by(desc(db.sync_conflicts.c.id)).limit(50)).all()
            reqs = conn.execute(select(db.ingest_requests)
                                .order_by(desc(db.ingest_requests.c.seq)).limit(30)).all()
            sessions = conn.execute(select(db.ingest_requests.c.session_id).distinct()
                                    .where(db.ingest_requests.c.session_id.is_not(None))
                                    ).scalars().all()
        notifs = notification_listing(engine)
        ctx = {**_common(request), "page_state": "ready", "conflicts": conflicts,
               "notifications": notifs, "requests": reqs, "sessions": sorted(sessions)}
    except SQLAlchemyError:
        return _db_down(request)
    return _page(request, "ops.html", ctx)


@router.post("/ops/notifications/{kind}/{notif_id}/resume")
def resume_notification(request: Request, kind: str, notif_id: int):
    if (response := _origin_error(request)) is not None:
        return response
    svc = _svc(request)
    if kind not in ("event", "report"):
        return _error(request, 404, "알림이 없다", "알림 종류를 확인한다.")
    if svc.config.effective_notify_mode != "live":
        return _error(request, 403, "전송 게이트가 닫혀 있다", "먼저 알림 설정과 운영 경고를 확인한다.")
    try:
        if not resume_failed(svc.engine, report=kind == "report", notif_id=notif_id):
            return _error(request, 409, "재개할 수 없다", "실패한 실전송 알림만 재개할 수 있다.")
        svc.notify_sink.drain()
    except SQLAlchemyError:
        return _db_down(request)
    return RedirectResponse("/ops", status_code=303)

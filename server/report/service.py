"""보고서 생성 · 복구 · 판 · 검토 상태.

생성은 reports.status='pending' 일 때만 1판을 쓴다(확인과 삽입을 한 트랜잭션에서 — 두 번 생성되지 않음).
pending 행은 수집 트랜잭션에서 이벤트와 함께 생기므로(게이트 D1), 커밋 뒤 · 생성 전에 프로세스가 죽어도
남아 있다가 기동 복구 스캐너(recover_pending) 나 중복 재전송에서 생성된다.
생성 중 예외는 failed + 오류 문구로 남긴다. 자동 재시도는 pending 에만 한다(기동 반복 사고 방지).
"""

from __future__ import annotations

import json

from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from server import db
from server.classmap import ClassMapRegistry
from server.notify.reports import enqueue_report
from server.report.knowledge import Knowledge
from server.report.template_v1 import (
    AUTHOR,
    GENERATOR,
    SECTION_KEYS,
    build_facts,
    generate,
    render_document,
)

TRANSITIONS = {
    ("draft", "approve"): "approved",
    ("draft", "reject"): "rejected",
    ("draft", "retake"): "retake_requested",
    ("approved", "reopen"): "draft",
    ("rejected", "reopen"): "draft",
    ("retake_requested", "reopen"): "draft",
}


class ReportError(Exception):
    def __init__(self, http_status: int, code: str, message: str):
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message


def _revision_json(row) -> dict:
    return {
        "revision": row.revision,
        "generator": row.generator,
        "author": row.author,
        "created_at": row.created_at,
        "note": row.note,
        "template_version": row.template_version,
        "knowledge_sha256": row.knowledge_sha256,
        "class_map_digest": row.class_map_digest,
        "header_md": row.header_md,
        "sections": json.loads(row.sections_json),
        "rendered_md": row.rendered_md,
    }


class ReportService:
    def __init__(self, engine: Engine, class_maps: ClassMapRegistry, knowledge: Knowledge,
                 *, notify_config=None, after_review=None):
        self.engine = engine
        self.class_maps = class_maps
        self.knowledge = knowledge
        self.notify_config = notify_config
        self.after_review = after_review

    # ---- 생성 ----------------------------------------------------------------
    def generate_if_pending(self, event_id: str) -> str:
        r, e = db.reports, db.events
        with self.engine.connect() as conn:
            row = conn.execute(
                select(r.c.report_id, r.c.status, e.c.body_json, e.c.body_sha256,
                       e.c.captured_tz_offset_min, e.c.class_map_version)
                .select_from(r.join(e, e.c.event_id == r.c.event_id))
                .where(r.c.event_id == event_id)
            ).first()
        if row is None:
            raise ReportError(404, "not_found", "보고서가 없다")
        if row.status != "pending":
            return row.status
        try:
            cmap = self.class_maps.get(row.class_map_version)
            if cmap is None:
                raise RuntimeError(f"클래스 맵 {row.class_map_version!r} 가 등록돼 있지 않다")
            norm = json.loads(row.body_json)
            if norm["schema_version"] == "nova508.inspection_event.v0.2":
                from server.report import template_v02

                facts = template_v02.build_facts(norm, body_sha256=row.body_sha256,
                                                tz_offset_min=row.captured_tz_offset_min,
                                                class_map=cmap, knowledge=self.knowledge)
                draft = template_v02.generate(facts)
                generator, author = template_v02.GENERATOR, template_v02.AUTHOR
            else:
                facts = build_facts(norm, body_sha256=row.body_sha256,
                                    tz_offset_min=row.captured_tz_offset_min, class_map=cmap,
                                    knowledge=self.knowledge)
                draft = generate(facts)
                generator, author = GENERATOR, AUTHOR
        except Exception as exc:  # noqa: BLE001 — 생성 실패는 이벤트를 지우지 않고 보고서에 남긴다
            with self.engine.begin() as conn:
                conn.execute(update(r).where(r.c.report_id == row.report_id)
                             .where(r.c.status == "pending")
                             .values(status="failed", last_error=f"{type(exc).__name__}: {exc}"[:500],
                                     updated_at=db.utcnow_iso()))
            return "failed"
        now = db.utcnow_iso()
        try:
            with self.engine.begin() as conn:
                cur = conn.execute(select(r.c.status).where(r.c.report_id == row.report_id)
                                   ).scalar_one()
                if cur != "pending":
                    return cur
                conn.execute(insert(db.report_revisions).values(
                    report_id=row.report_id, revision=1, generator=generator, author=author,
                    created_at=now, header_md=draft.header_md,
                    sections_json=json.dumps(draft.sections, ensure_ascii=False),
                    rendered_md=render_document(draft.header_md, draft.sections),
                    facts_json=json.dumps(draft.facts, ensure_ascii=False, sort_keys=True),
                    note=None, template_version=draft.template_version,
                    knowledge_sha256=draft.knowledge_sha256,
                    class_map_digest=draft.class_map_digest,
                ))
                conn.execute(update(r).where(r.c.report_id == row.report_id).values(
                    status="draft", head_revision=1, last_error=None, updated_at=now))
        except IntegrityError:
            with self.engine.connect() as conn:
                return conn.execute(select(r.c.status).where(r.c.report_id == row.report_id)
                                    ).scalar_one()
        return "draft"

    def recover_pending(self) -> int:
        """기동 복구 스캐너. pending 보고서를 모두 생성하고 draft 가 된 수를 돌려준다."""
        with self.engine.connect() as conn:
            ids = conn.execute(select(db.reports.c.event_id)
                               .where(db.reports.c.status == "pending")
                               .order_by(db.reports.c.report_id)).scalars().all()
        return sum(1 for eid in ids if self.generate_if_pending(eid) == "draft")

    def regenerate(self, report_id: int) -> str:
        r = db.reports
        with self.engine.begin() as conn:
            row = conn.execute(select(r.c.event_id, r.c.status).where(r.c.report_id == report_id)
                               ).first()
            if row is None:
                raise ReportError(404, "not_found", "보고서가 없다")
            if row.status not in ("failed", "pending"):
                raise ReportError(409, "not_regenerable",
                                  f"{row.status} 상태의 보고서는 다시 생성하지 않는다(실패 · 대기만)")
            conn.execute(update(r).where(r.c.report_id == report_id)
                         .values(status="pending", updated_at=db.utcnow_iso()))
        return self.generate_if_pending(row.event_id)

    # ---- 조회 ----------------------------------------------------------------
    def _head(self, conn, report_id: int, revision: int):
        if revision <= 0:
            return None
        row = conn.execute(select(db.report_revisions)
                           .where(db.report_revisions.c.report_id == report_id)
                           .where(db.report_revisions.c.revision == revision)).first()
        return _revision_json(row) if row else None

    def get_for_event(self, event_id: str) -> dict | None:
        r = db.reports
        with self.engine.connect() as conn:
            row = conn.execute(select(r).where(r.c.event_id == event_id)).first()
            if row is None:
                return None
            head = self._head(conn, row.report_id, row.head_revision)
            n_actions = conn.execute(select(func.count()).select_from(db.review_actions)
                                     .where(db.review_actions.c.report_id == row.report_id)
                                     ).scalar_one()
        return {"report_id": row.report_id, "event_id": row.event_id, "status": row.status,
                "head_revision": row.head_revision, "last_error": row.last_error,
                "updated_at": row.updated_at, "review_action_count": n_actions,
                "revision": head}

    def history(self, report_id: int) -> dict | None:
        with self.engine.connect() as conn:
            rep = conn.execute(select(db.reports).where(db.reports.c.report_id == report_id)
                               ).first()
            if rep is None:
                return None
            revs = conn.execute(select(db.report_revisions)
                                .where(db.report_revisions.c.report_id == report_id)
                                .order_by(db.report_revisions.c.revision)).all()
            acts = conn.execute(select(db.review_actions)
                                .where(db.review_actions.c.report_id == report_id)
                                .order_by(db.review_actions.c.id)).all()
        return {
            "report_id": rep.report_id, "event_id": rep.event_id, "status": rep.status,
            "head_revision": rep.head_revision,
            "revisions": [_revision_json(x) for x in revs],
            "review_actions": [
                {"action": a.action, "reviewer": a.reviewer, "note": a.note,
                 "from_status": a.from_status, "to_status": a.to_status, "revision": a.revision,
                 "review_duration_ms": a.review_duration_ms, "created_at": a.created_at}
                for a in acts
            ],
        }

    # ---- 수정 · 검토 -----------------------------------------------------------
    def edit(self, report_id: int, *, base_revision: int, sections: dict[str, str], editor: str,
             note: str) -> int:
        unknown = set(sections) - set(SECTION_KEYS)
        if unknown or not sections:
            raise ReportError(422, "invalid_sections", f"고칠 수 있는 절: {list(SECTION_KEYS)}")
        r, rv = db.reports, db.report_revisions
        now = db.utcnow_iso()
        with self.engine.begin() as conn:
            rep = conn.execute(select(r).where(r.c.report_id == report_id)).first()
            if rep is None:
                raise ReportError(404, "not_found", "보고서가 없다")
            if rep.status != "draft":
                raise ReportError(409, "status_not_editable",
                                  f"{rep.status} 상태에서는 고칠 수 없다(재개 뒤 수정)")
            if base_revision != rep.head_revision:
                raise ReportError(409, "stale_revision",
                                  f"최신판은 {rep.head_revision} 이다(기준 {base_revision})")
            head = conn.execute(select(rv).where(rv.c.report_id == report_id)
                                .where(rv.c.revision == rep.head_revision)).one()
            merged = {**json.loads(head.sections_json), **sections}
            new_rev = rep.head_revision + 1
            conn.execute(insert(rv).values(
                report_id=report_id, revision=new_rev, generator="human", author=editor,
                created_at=now, header_md=head.header_md,
                sections_json=json.dumps(merged, ensure_ascii=False),
                rendered_md=render_document(head.header_md, merged), facts_json=None,
                note=note, template_version=None, knowledge_sha256=head.knowledge_sha256,
                class_map_digest=head.class_map_digest,
            ))
            conn.execute(update(r).where(r.c.report_id == report_id)
                         .values(head_revision=new_rev, updated_at=now))
        return new_rev

    def review(self, report_id: int, *, action: str, reviewer: str, note: str, revision: int,
               review_duration_ms: int | None = None) -> str:
        """revision = 검토자가 읽은 판. 그 사이 새 판이 저장됐으면 409(보지 않은 판을 승인하지 않게)."""
        r = db.reports
        now = db.utcnow_iso()
        with self.engine.begin() as conn:
            rep = conn.execute(select(r).where(r.c.report_id == report_id)).first()
            if rep is None:
                raise ReportError(404, "not_found", "보고서가 없다")
            if revision != rep.head_revision:
                raise ReportError(409, "stale_revision",
                                  f"새 판 있음 — 최신판은 {rep.head_revision} 이다(검토한 판 {revision}). "
                                  "새 판을 읽고 다시 검토한다")
            to = TRANSITIONS.get((rep.status, action))
            if to is None:
                raise ReportError(409, "invalid_transition",
                                  f"{rep.status} 상태에서 {action} 할 수 없다")
            review = conn.execute(insert(db.review_actions).values(
                report_id=report_id, action=action, reviewer=reviewer, note=note,
                from_status=rep.status, to_status=to, revision=rep.head_revision,
                review_duration_ms=review_duration_ms, created_at=now,
            ))
            conn.execute(update(r).where(r.c.report_id == report_id)
                         .values(status=to, updated_at=now))
            if self.notify_config is not None:
                enqueue_report(conn, self.notify_config, rep, to, review.inserted_primary_key[0], now)
        if self.after_review is not None:
            self.after_review()
        return to

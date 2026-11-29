"""조회 — 이벤트 목록 · 상세 · 현재 배포 모델. API 와 웹 화면이 같이 쓴다."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

from sqlalchemy import Engine, and_, exists, select

from server import db


@dataclass(frozen=True)
class EventFilters:
    site_id: str | None = None
    class_index: int | None = None
    hold: bool | None = None
    review_status: str | None = None
    model_status: str | None = None  # current | stale

    def active(self) -> bool:
        return any(v is not None for v in vars(self).values())


def local_capture_time(captured_at_utc: str, offset_min: int) -> str:
    """폰이 보낸 오프셋으로 되돌린 촬영 시각(표시용)."""
    dt = datetime.strptime(captured_at_utc, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    local = dt.astimezone(timezone(timedelta(minutes=offset_min)))
    return local.isoformat(timespec="milliseconds")


def current_deployment(conn) -> dict | None:
    row = conn.execute(select(db.deployments).order_by(db.deployments.c.id.desc()).limit(1)).first()
    return dict(row._mapping) if row else None


def _model_status(row, current: dict | None) -> str:
    if current is None:
        return "unknown"
    same = (row.model_id, row.model_version, row.model_sha256) == (
        current["model_id"], current["model_version"], current["artifact_sha256"])
    return "current" if same else "stale"


def _summary(row, counts: dict[int, int], current) -> dict:
    result = {
        "server_seq": row.server_seq,
        "event_id": row.event_id,
        "captured_at": local_capture_time(row.captured_at_utc, row.captured_tz_offset_min),
        "received_at": row.received_at,
        "data_origin": row.data_origin,
        "site_id": row.site_id,
        "site_kind": row.site_kind,
        "zone_id": row.zone_id,
        "source": row.source,
        "policy": row.policy,
        "hold": bool(row.hold_flag),
        "n_det": row.n_det,
        "max_score": row.max_score,
        "class_counts": {str(k): v for k, v in sorted(counts.items())},
        "model": {"model_id": row.model_id, "model_version": row.model_version,
                  "artifact_sha256": row.model_sha256},
        "model_status": _model_status(row, current),
        "class_map_version": row.class_map_version,
        "blob_status": row.blob_status,
        "attempt_count": row.attempt_count,
        "report_id": row.report_id,
        "report_status": row.report_status,
    }
    if row.schema_version == "nova508.inspection_event.v0.2":
        body = json.loads(row.body_json)
        result.update(schema_version=row.schema_version, time_basis=body["capture"]["time_basis"])
    return result


def list_events(engine: Engine, filters: EventFilters, cursor: int | None, limit: int):
    e, r = db.events, db.reports
    with engine.connect() as conn:
        current = current_deployment(conn)
        q = (select(e, r.c.report_id, r.c.status.label("report_status"))
             .select_from(e.outerjoin(r, r.c.event_id == e.c.event_id)))
        conds = []
        if cursor is not None:
            conds.append(e.c.server_seq < cursor)
        if filters.site_id is not None:
            conds.append(e.c.site_id == filters.site_id)
        if filters.hold is not None:
            conds.append(e.c.hold_flag == filters.hold)
        if filters.review_status is not None:
            conds.append(r.c.status == filters.review_status)
        if filters.class_index is not None:
            d = db.detections
            conds.append(exists().where(and_(d.c.event_id == e.c.event_id,
                                             d.c.class_index == filters.class_index)))
        if filters.model_status in ("current", "stale"):
            if current is None:
                conds.append(e.c.server_seq < 0)  # 배포 모델 미지정 → current · stale 둘 다 없음
            else:
                same = and_(e.c.model_id == current["model_id"],
                            e.c.model_version == current["model_version"],
                            e.c.model_sha256 == current["artifact_sha256"])
                conds.append(same if filters.model_status == "current" else ~same)
        if conds:
            q = q.where(and_(*conds))
        rows = conn.execute(q.order_by(e.c.server_seq.desc()).limit(limit + 1)).all()
        page = rows[:limit]
        ids = [row.event_id for row in page]
        counts: dict[str, dict[int, int]] = {i: {} for i in ids}
        if ids:
            d = db.detections
            for det in conn.execute(select(d.c.event_id, d.c.class_index)
                                    .where(d.c.event_id.in_(ids))):
                c = counts[det.event_id]
                c[det.class_index] = c.get(det.class_index, 0) + 1
    items = [_summary(row, counts[row.event_id], current) for row in page]
    next_cursor = page[-1].server_seq if len(rows) > limit else None
    return items, next_cursor


def count_events(engine: Engine) -> int:
    from sqlalchemy import func

    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(db.events)).scalar_one()


def get_event(engine: Engine, event_id: str) -> dict | None:
    e, r = db.events, db.reports
    with engine.connect() as conn:
        row = conn.execute(
            select(e, r.c.report_id, r.c.status.label("report_status"),
                   r.c.last_error.label("report_error"))
            .select_from(e.outerjoin(r, r.c.event_id == e.c.event_id))
            .where(e.c.event_id == event_id)
        ).first()
        if row is None:
            return None
        current = current_deployment(conn)
        ups = conn.execute(
            select(db.event_blobs, db.blobs.c.bytes.label("stored_bytes"))
            .select_from(db.event_blobs.outerjoin(
                db.blobs, db.blobs.c.sha256 == db.event_blobs.c.sha256))
            .where(db.event_blobs.c.event_id == event_id)
            .order_by(db.event_blobs.c.id)
        ).all()
        n_conflicts = conn.execute(
            select(db.sync_conflicts.c.id).where(db.sync_conflicts.c.event_id == event_id)
        ).all()
    body = json.loads(row.body_json)
    return {
        "event": body,
        "server": {
            "server_seq": row.server_seq,
            "body_sha256": row.body_sha256,
            "received_at": row.received_at,
            "last_received_at": row.last_received_at,
            "attempt_count": row.attempt_count,
            "captured_tz_offset_min": row.captured_tz_offset_min,
            "captured_at_local": local_capture_time(row.captured_at_utc,
                                                    row.captured_tz_offset_min),
            "first_delivery": json.loads(row.first_delivery_json),
            "blob_status": row.blob_status,
            "model_status": _model_status(row, current),
            "report_id": row.report_id,
            "report_status": row.report_status,
            "report_error": row.report_error,
            "conflict_count": len(n_conflicts),
            "uploads": [
                {"role": u.role, "sha256": u.sha256, "detection_index": u.detection_index,
                 "declared_bytes": u.declared_bytes, "stored_bytes": u.stored_bytes,
                 "present": u.stored_bytes is not None}
                for u in ups
            ],
        },
    }

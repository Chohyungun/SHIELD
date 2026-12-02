"""같은 검사 이벤트를 여러 번 받아도 한 번만 저장한다.

새 event_id는 created(201)로 처리한다. event_id와 body_sha256이 같으면
duplicate(200)로 기록하고 attempt_count를 올린다. 해시가 다르면 저장본을
유지하고 sync_conflicts에 기록한 뒤 conflict(409)를 돌려준다.
이벤트, 검출, blob 참조, 보고서 pending 행은 한 트랜잭션에 쓴다.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Connection, Engine, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from server import db
from server.canonical import body_digest, canonical_json
from server.classmap import ClassMapRegistry
from server.config import ServerConfig
from server.measure import timings
from server.schemas.dispatch import BatchItem, Event, EventParseError, parse_event

HTTP_STATUS = {"created": 201, "duplicate": 200, "conflict": 409, "invalid": 422, "forbidden": 403,
               "too_large": 413}


@dataclass
class IngestOutcome:
    status: str
    event_id: str | None = None
    server_seq: int | None = None
    body_sha256: str | None = None
    received_at: str | None = None
    error: dict | None = None
    delivery_attempt: int | None = None
    delivery_mode: str | None = None
    session_id: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def http_status(self) -> int:
        return HTTP_STATUS[self.status]

    def to_json(self) -> dict:
        out: dict[str, Any] = {"status": self.status, "event_id": self.event_id}
        for k in ("server_seq", "body_sha256", "received_at", "error"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        return out


def _err(status: str, code: str, message: str, detail: Any = None, **kw) -> IngestOutcome:
    error = {"code": code, "message": message}
    if detail is not None:
        error["detail"] = detail
    return IngestOutcome(status=status, error=error, **kw)


def _schema_detail(exc: ValidationError) -> list[dict]:
    # 검증 오류에서 요청 원문을 제외한다.
    return [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]


def _insert_report_pending(conn: Connection, event_id: str, now: str) -> None:
    conn.execute(insert(db.reports).values(
        event_id=event_id, status="pending", head_revision=0, created_at=now, updated_at=now,
    ))


def _blob_status_for(conn: Connection, shas: list[str]) -> str:
    if not shas:
        return "none"
    present = conn.execute(
        select(func.count()).select_from(db.blobs).where(db.blobs.c.sha256.in_(set(shas)))
    ).scalar_one()
    return "complete" if present == len(set(shas)) else "pending"


class IngestService:
    def __init__(
        self,
        engine: Engine,
        config: ServerConfig,
        class_maps: ClassMapRegistry,
        on_stored: Callable[[str], None] | None = None,
        notifier=None,
        after_commit: Callable[[], object] | None = None,
    ):
        self.engine = engine
        self.config = config
        self.class_maps = class_maps
        # 새 이벤트나 보고서가 pending인 재전송에서 초안을 만든다.
        self.on_stored = on_stored
        # 알림 outbox는 수집 트랜잭션에 함께 쓴다.
        self.notifier = notifier
        # outbox는 수집 커밋 뒤에 처리한다.
        self.after_commit = after_commit

    def _context_error(self, ev: Event) -> IngestOutcome | None:
        eid = ev.event_id
        if self.config.own_camera_live and (
            ev.data_origin != "own_capture" or ev.capture.source not in {"phone_camera_handheld", "phone_camera_airborne"}
            or ev.transfer.policy != "metadata" or ev.transfer.uploads
        ):
            return _err("forbidden", "outside_camera_scope", "이 세션은 직접 촬영 카메라 메타데이터만 받는다",
                        event_id=eid)
        if ev.data_origin != "synthetic" and not self.config.real_data_allowed:
            return _err("forbidden", "real_data_not_approved",
                        "실데이터 이벤트는 승인 설정(real_data.approved_root) 없이 받지 않는다",
                        event_id=eid)
        sites = self.config.accepted_sites
        if sites is not None and ev.site.site_id not in sites:
            return _err("forbidden", "site_not_accepted",
                        f"이 서버는 사이트 {ev.site.site_id!r} 를 받지 않는다", event_id=eid)
        cmap = self.class_maps.get(ev.model.class_map_version)
        if cmap is None:
            return _err("invalid", "unknown_class_map",
                        f"등록되지 않은 class_map_version {ev.model.class_map_version!r}",
                        detail={"registered": self.class_maps.versions()}, event_id=eid)
        for i, d in enumerate(ev.detections):
            entry = cmap.by_index.get(d.class_index)
            if entry is None or entry.category_id != d.category_id:
                return _err("invalid", "class_mismatch",
                            f"detections[{i}]: class_index {d.class_index} 와 category_id "
                            f"{d.category_id} 가 맵 {cmap.version} 과 맞지 않는다", event_id=eid)
        return None

    def parse(self, raw: bytes) -> tuple[Event | None, IngestOutcome | None]:
        try:
            json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None, _err("invalid", "invalid_json", "JSON 으로 읽을 수 없다")
        try:
            ev = parse_event(raw)
        except EventParseError as exc:
            obj = json.loads(raw)
            eid = obj.get("event_id") if isinstance(obj, dict) else None
            return None, _err("invalid", exc.code, str(exc),
                              event_id=eid if isinstance(eid, str) else None)
        except ValidationError as exc:
            eid = None
            try:
                obj = json.loads(raw)
                eid = obj.get("event_id") if isinstance(obj, dict) else None
                eid = eid if isinstance(eid, str) else None
            except ValueError:
                pass
            return None, _err("invalid", "schema", "스키마 위반", _schema_detail(exc), event_id=eid)
        return ev, self._context_error(ev)

    def ingest_bytes(self, raw: bytes, *, request_id: str) -> IngestOutcome:
        ev, error = self.parse(raw)
        if error is not None:
            return error
        assert ev is not None
        timings.mark("validated")
        return self.store(ev, request_id=request_id)

    def ingest_obj(self, obj: Any, *, request_id: str) -> IngestOutcome:
        """묶음 항목을 JSON으로 다시 써서 단건과 같은 strict 검증을 거친다.

        max_event_bytes는 UTF-8로 다시 직렬화한 크기에 적용한다. 구분자 뒤
        공백 때문에 공백 없이 직렬화한 원문보다 조금 클 수 있다.
        """
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        if len(raw) > self.config.max_event_bytes:
            eid = obj.get("event_id") if isinstance(obj, dict) else None
            return _err("too_large", "too_large",
                        f"묶음 항목이 이벤트 상한 {self.config.max_event_bytes} 바이트를 넘는다",
                        event_id=eid if isinstance(eid, str) else None)
        return self.ingest_bytes(raw, request_id=request_id)

    def ingest_batch_item(self, item: BatchItem, *, request_id: str) -> IngestOutcome:
        eid = item.value.get("event_id") if isinstance(item.value, dict) else None
        eid = eid if isinstance(eid, str) else None
        if item.encoded_bytes > self.config.max_event_bytes:
            return _err("too_large", "too_large", "이벤트 본문이 상한을 넘는다", event_id=eid)
        if item.error is not None:
            return _err("invalid", item.error.code, str(item.error), event_id=eid)
        return self.ingest_obj(item.value, request_id=request_id)

    def store(self, ev: Event, *, request_id: str) -> IngestOutcome:
        try:
            norm, sha = body_digest(ev)
        except (ArithmeticError, ValueError, TypeError) as exc:
            # 다시 보내도 처리할 수 없는 값이므로 422를 반환한다.
            return _err("invalid", "unnormalizable", f"본문을 정규화할 수 없다: {type(exc).__name__}",
                        event_id=ev.event_id)
        try:
            outcome, report_pending = self._store_tx(ev, norm, sha, request_id)
        except IntegrityError:
            # BEGIN IMMEDIATE 로 직렬화돼 있어 보통 오지 않는다. 오면 한 번 다시 읽어 판정한다.
            outcome, report_pending = self._store_tx(ev, norm, sha, request_id)
        timings.mark("committed")
        outcome.delivery_attempt = ev.delivery.attempt
        outcome.delivery_mode = ev.delivery.mode
        outcome.session_id = ev.measurement.session_id if ev.measurement else None
        if report_pending and self.on_stored is not None:
            self.on_stored(ev.event_id)
        timings.mark("report_ready")
        if self.after_commit is not None:
            self.after_commit()
        timings.mark("notify_logged")
        return outcome

    def _store_tx(self, ev, norm: dict, sha: str, request_id: str) -> tuple[IngestOutcome, bool]:
        eid = ev.event_id
        now = db.utcnow_iso()
        with self.engine.begin() as conn:
            row = conn.execute(
                select(db.events.c.server_seq, db.events.c.body_sha256, db.events.c.received_at,
                       db.events.c.device_id)
                .where(db.events.c.event_id == eid)
            ).first()
            if row is not None:
                if row.body_sha256 == sha:
                    conn.execute(
                        update(db.events).where(db.events.c.event_id == eid).values(
                            attempt_count=db.events.c.attempt_count + 1, last_received_at=now)
                    )
                    status = conn.execute(
                        select(db.reports.c.status).where(db.reports.c.event_id == eid)
                    ).scalar_one_or_none()
                    return IngestOutcome(
                        status="duplicate", event_id=eid, server_seq=row.server_seq,
                        body_sha256=sha, received_at=row.received_at,
                    ), status == "pending"
                conn.execute(insert(db.sync_conflicts).values(
                    event_id=eid, stored_sha256=row.body_sha256, received_sha256=sha,
                    device_id=ev.device.device_id, request_id=request_id, received_at=now,
                ))
                if self.notifier is not None:
                    self.notifier.on_conflict(conn, ev, norm, row.server_seq, now)
                out = _err("conflict", "conflict",
                           "같은 event_id 에 내용이 다른 이벤트가 이미 저장돼 있다 — 재시도하지 말 것",
                           detail={"stored_body_sha256": row.body_sha256}, event_id=eid,
                           server_seq=row.server_seq, body_sha256=sha)
                return out, False

            shas = [u.sha256 for u in ev.transfer.uploads]
            offset = ev.capture.captured_at.utcoffset()
            res = conn.execute(insert(db.events).values(
                event_id=eid,
                schema_version=ev.schema_version,
                body_json=canonical_json(norm).decode("utf-8"),
                body_sha256=sha,
                first_delivery_json=canonical_json(ev.delivery.model_dump(mode="json")).decode(),
                data_origin=ev.data_origin,
                site_id=ev.site.site_id,
                site_kind=ev.site.kind,
                device_id=ev.device.device_id,
                captured_at_utc=norm["capture"]["captured_at"],
                captured_tz_offset_min=int(offset.total_seconds() // 60) if offset else 0,
                zone_id=ev.capture.zone_id,
                source=ev.capture.source,
                policy=ev.transfer.policy,
                hold_flag=ev.hold.flag,
                n_det=len(ev.detections),
                max_score=max((d["score"] for d in norm["detections"]), default=None),
                model_id=ev.model.model_id,
                model_version=ev.model.model_version,
                model_sha256=ev.model.artifact_sha256,
                class_map_version=ev.model.class_map_version,
                blob_status=_blob_status_for(conn, shas),
                attempt_count=1,
                received_at=now,
                last_received_at=now,
            ))
            seq = res.inserted_primary_key[0]
            if norm["detections"]:
                conn.execute(insert(db.detections), [
                    {"event_id": eid, "detection_index": i, "class_index": d["class_index"],
                     "category_id": d["category_id"], "score": d["score"],
                     "x": d["bbox_xywh"][0], "y": d["bbox_xywh"][1],
                     "w": d["bbox_xywh"][2], "h": d["bbox_xywh"][3]}
                    for i, d in enumerate(norm["detections"])
                ])
            if ev.transfer.uploads:
                conn.execute(insert(db.event_blobs), [
                    {"event_id": eid, "sha256": u.sha256, "role": u.role,
                     "detection_index": u.detection_index, "declared_bytes": u.bytes}
                    for u in ev.transfer.uploads
                ])
            _insert_report_pending(conn, eid, now)
            if self.notifier is not None:
                self.notifier.on_created(conn, ev, norm, seq, now)
        return IngestOutcome(status="created", event_id=eid, server_seq=seq, body_sha256=sha,
                             received_at=now), True

"""모델 등록과 현재 배포 모델 지정(append-only 배포 이력). 장면 ⑤: 교체 전후 식별자 비교."""

from __future__ import annotations

from sqlalchemy import Engine, and_, func, insert, select
from sqlalchemy.exc import IntegrityError

from server import db
from server.queries import current_deployment


class ModelError(Exception):
    def __init__(self, http_status: int, code: str, message: str):
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message


def register(engine: Engine, *, model_id: str, model_version: str, artifact_sha256: str,
             class_map_version: str, precision: str | None, note: str | None) -> str:
    try:
        with engine.begin() as conn:
            conn.execute(insert(db.models).values(
                model_id=model_id, model_version=model_version, artifact_sha256=artifact_sha256,
                class_map_version=class_map_version, precision=precision, note=note,
                registered_at=db.utcnow_iso()))
    except IntegrityError:
        return "exists"
    return "created"


def deploy(engine: Engine, *, model_id: str, model_version: str, artifact_sha256: str,
           set_by: str, note: str | None) -> dict:
    m = db.models
    with engine.begin() as conn:
        found = conn.execute(select(m.c.id).where(and_(
            m.c.model_id == model_id, m.c.model_version == model_version,
            m.c.artifact_sha256 == artifact_sha256))).first()
        if found is None:
            raise ModelError(422, "model_not_registered", "등록되지 않은 모델은 배포 지정할 수 없다")
        conn.execute(insert(db.deployments).values(
            model_id=model_id, model_version=model_version, artifact_sha256=artifact_sha256,
            set_by=set_by, note=note, set_at=db.utcnow_iso()))
        return current_deployment(conn)


def listing(engine: Engine) -> dict:
    m, e = db.models, db.events
    with engine.connect() as conn:
        counts = {
            (r.model_id, r.model_version, r.model_sha256): r.n
            for r in conn.execute(select(e.c.model_id, e.c.model_version, e.c.model_sha256,
                                         func.count().label("n"))
                                  .group_by(e.c.model_id, e.c.model_version, e.c.model_sha256))
        }
        models = [
            {**dict(r._mapping),
             "event_count": counts.get((r.model_id, r.model_version, r.artifact_sha256), 0)}
            for r in conn.execute(select(m).order_by(m.c.id))
        ]
        deployments = [dict(r._mapping) for r in
                       conn.execute(select(db.deployments).order_by(db.deployments.c.id))]
        current = current_deployment(conn)
    return {"models": models, "deployments": deployments, "current": current}


def current(engine: Engine) -> dict | None:
    with engine.connect() as conn:
        return current_deployment(conn)

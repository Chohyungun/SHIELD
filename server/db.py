"""SQLite 테이블 정의와 SQLAlchemy 2 Core 엔진 설정.

WAL과 외래 키를 켜고 busy_timeout은 5초로 둔다. BEGIN IMMEDIATE로 쓰기를
직렬화해 같은 event_id가 동시에 들어와도 먼저 저장한 행을 확인할 수 있다.
기록 시각은 UTC 벽시계 문자열로 저장한다. 측정 구간은 monotonic clock으로 잰다.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    insert,
    select,
)
from sqlalchemy.schema import CreateTable

DB_SCHEMA_VERSION = "server-db-v0"

metadata = MetaData()

meta = Table(
    "meta", metadata,
    Column("key", String, primary_key=True),
    Column("value", String, nullable=False),
)

events = Table(
    "events", metadata,
    Column("server_seq", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, nullable=False, unique=True),
    Column("schema_version", String, nullable=False),
    Column("body_json", Text, nullable=False),  # 정규화 본문(해시 대상 그대로)
    Column("body_sha256", String(64), nullable=False),
    Column("first_delivery_json", Text, nullable=False),
    Column("data_origin", String, nullable=False),
    Column("site_id", String, nullable=False),
    Column("site_kind", String, nullable=False),
    Column("device_id", String, nullable=False),
    Column("captured_at_utc", String, nullable=False),
    Column("captured_tz_offset_min", Integer, nullable=False),
    Column("zone_id", String, nullable=False),
    Column("source", String, nullable=False),
    Column("policy", String, nullable=False),
    Column("hold_flag", Boolean, nullable=False),
    Column("n_det", Integer, nullable=False),
    Column("max_score", Float),
    Column("model_id", String, nullable=False),
    Column("model_version", String, nullable=False),
    Column("model_sha256", String(64), nullable=False),
    Column("class_map_version", String, nullable=False),
    Column("blob_status", String, nullable=False),  # none | pending | complete
    Column("attempt_count", Integer, nullable=False),
    Column("received_at", String, nullable=False),
    Column("last_received_at", String, nullable=False),
)

detections = Table(
    "detections", metadata,
    Column("event_id", String, ForeignKey("events.event_id"), primary_key=True),
    Column("detection_index", Integer, primary_key=True),
    Column("class_index", Integer, nullable=False),
    Column("category_id", Integer, nullable=False),
    Column("score", Float, nullable=False),
    Column("x", Float, nullable=False),
    Column("y", Float, nullable=False),
    Column("w", Float, nullable=False),
    Column("h", Float, nullable=False),
)

blobs = Table(
    "blobs", metadata,
    Column("sha256", String(64), primary_key=True),
    Column("bytes", Integer, nullable=False),
    Column("content_type", String, nullable=False),
    Column("data_origin", String, nullable=False),
    Column("rel_path", String, nullable=False),
    Column("received_at", String, nullable=False),
)

event_blobs = Table(
    "event_blobs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, ForeignKey("events.event_id"), nullable=False, index=True),
    Column("sha256", String(64), nullable=False, index=True),
    Column("role", String, nullable=False),
    Column("detection_index", Integer),
    Column("declared_bytes", Integer, nullable=False),
)

bundles = Table(
    "bundles", metadata,
    Column("bundle_id", String, primary_key=True),
    Column("body_json", Text, nullable=False),
    Column("body_sha256", String(64), nullable=False),
    Column("staged_at", String, nullable=False),
    Column("committed_at", String),
)

bundle_frames = Table(
    "bundle_frames", metadata,
    Column("bundle_id", String, ForeignKey("bundles.bundle_id"), primary_key=True),
    Column("sha256", String(64), primary_key=True),
    Column("content_type", String, nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
)

reports = Table(
    "reports", metadata,
    Column("report_id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, ForeignKey("events.event_id"), unique=True),
    Column("bundle_id", String, ForeignKey("bundles.bundle_id"), unique=True),
    # pending | draft | approved | rejected | retake_requested | failed
    Column("status", String, nullable=False),
    Column("head_revision", Integer, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("last_error", Text),
    CheckConstraint("(event_id IS NULL) <> (bundle_id IS NULL)", name="report_subject"),
)

report_revisions = Table(
    "report_revisions", metadata,
    Column("report_id", Integer, ForeignKey("reports.report_id"), primary_key=True),
    Column("revision", Integer, primary_key=True),
    Column("generator", String, nullable=False),  # template_v1 | human
    Column("author", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("header_md", Text, nullable=False),
    Column("sections_json", Text, nullable=False),
    Column("rendered_md", Text, nullable=False),
    Column("facts_json", Text),
    Column("note", Text),
    Column("template_version", String),
    Column("knowledge_sha256", String(64)),
    Column("class_map_digest", String(64)),
)

review_actions = Table(
    "review_actions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("report_id", Integer, ForeignKey("reports.report_id"), nullable=False, index=True),
    Column("action", String, nullable=False),
    Column("reviewer", String, nullable=False),
    Column("note", Text, nullable=False),
    Column("from_status", String, nullable=False),
    Column("to_status", String, nullable=False),
    Column("revision", Integer, nullable=False),
    Column("review_duration_ms", Integer),
    Column("created_at", String, nullable=False),
)

models = Table(
    "models", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_id", String, nullable=False),
    Column("model_version", String, nullable=False),
    Column("artifact_sha256", String(64), nullable=False),
    Column("class_map_version", String, nullable=False),
    Column("precision", String),
    Column("note", Text),
    Column("registered_at", String, nullable=False),
    UniqueConstraint("model_id", "model_version", "artifact_sha256"),
)

deployments = Table(  # append-only. 현재 배포 모델 = 마지막 행
    "deployments", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_id", String, nullable=False),
    Column("model_version", String, nullable=False),
    Column("artifact_sha256", String(64), nullable=False),
    Column("set_by", String, nullable=False),
    Column("note", Text),
    Column("set_at", String, nullable=False),
)

notifications = Table(  # 알림 outbox
    "notifications", metadata,
    Column("notif_id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, index=True),
    Column("rule_id", String, nullable=False),
    Column("dedup_key", String, nullable=False),
    Column("status", String, nullable=False),  # pending | logged | suppressed
    Column("payload_json", Text),
    Column("payload_bytes", Integer),
    Column("created_at", String, nullable=False),
    Column("delivery_mode", String, nullable=False, server_default="dry_run"),
    Column("attempt_count", Integer, nullable=False, server_default="0"),
    Column("last_status_code", Integer),
    Column("last_attempt_at", String),
    Column("next_attempt_at", String),
    Column("sent_at", String),
    Column("last_error", String),
    Column("lease_until", String),
    UniqueConstraint("event_id", "rule_id"),
)

report_notifications = Table(
    "report_notifications", metadata,
    Column("notif_id", Integer, primary_key=True, autoincrement=True),
    Column("review_action_id", Integer, ForeignKey("review_actions.id"), nullable=False,
           unique=True),
    Column("event_id", String, ForeignKey("events.event_id"), nullable=False, index=True),
    Column("report_id", Integer, ForeignKey("reports.report_id"), nullable=False),
    Column("revision", Integer, nullable=False),
    Column("report_status", String, nullable=False),
    Column("status", String, nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
    Column("delivery_mode", String, nullable=False, server_default="dry_run"),
    Column("attempt_count", Integer, nullable=False, server_default="0"),
    Column("last_status_code", Integer),
    Column("last_attempt_at", String),
    Column("next_attempt_at", String),
    Column("sent_at", String),
    Column("last_error", String),
    Column("lease_until", String),
)

bundle_notifications = Table(
    "bundle_notifications", metadata,
    Column("notif_id", Integer, primary_key=True, autoincrement=True),
    Column("bundle_id", String, ForeignKey("bundles.bundle_id"), nullable=False),
    Column("rule_id", String, nullable=False),
    Column("review_action_id", Integer, ForeignKey("review_actions.id")),
    Column("status", String, nullable=False),
    Column("delivery_mode", String, nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
    Column("attempt_count", Integer, nullable=False, server_default="0"),
    Column("last_status_code", Integer),
    Column("last_attempt_at", String),
    Column("next_attempt_at", String),
    Column("sent_at", String),
    Column("last_error", String),
    Column("lease_until", String),
    UniqueConstraint("bundle_id", "rule_id"),
)

alert_windows = Table(  # 반복 알림 억제 창(키 = 규칙:site:zone[:category]), 기준 시각은 폰 촬영 시각
    "alert_windows", metadata,
    Column("key", String, primary_key=True),
    Column("window_start_utc", String, nullable=False),
    Column("suppressed_count", Integer, nullable=False),
)

sync_conflicts = Table(
    "sync_conflicts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String, nullable=False, index=True),
    Column("stored_sha256", String(64), nullable=False),
    Column("received_sha256", String(64), nullable=False),
    Column("device_id", String, nullable=False),
    Column("request_id", String, nullable=False),
    Column("received_at", String, nullable=False),
)

ingest_requests = Table(  # 거부한 요청도 행을 남긴다.
    "ingest_requests", metadata,
    Column("seq", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String, nullable=False, unique=True),
    Column("route", String, nullable=False),
    Column("blob_sha256", String(64), index=True),
    Column("logical_payload_bytes", Integer, nullable=False),
    Column("http_status", Integer, nullable=False),
    Column("result", String, nullable=False),
    Column("session_id", String, index=True),
    Column("client_request_id", String),
    Column("received_at", String, nullable=False),
)

ingest_items = Table(
    "ingest_items", metadata,
    Column("request_id", String, ForeignKey("ingest_requests.request_id"), primary_key=True),
    Column("item_index", Integer, primary_key=True),
    Column("event_id", String, index=True),
    Column("result", String, nullable=False),
    Column("http_status", Integer, nullable=False),
    Column("delivery_attempt", Integer),
    Column("delivery_mode", String),
    Column("session_id", String),
)


request_metrics = Table(  # 수집과 blob 요청당 한 행. request_id로 요청 기록과 연결한다.
    "request_metrics", metadata,
    Column("request_id", String, primary_key=True),
    Column("route", String, nullable=False),
    Column("status", Integer, nullable=False),
    Column("header_bytes_in", Integer, nullable=False),  # 근사(이름 + 값 + 4)
    Column("body_bytes_in", Integer, nullable=False),
    Column("body_bytes_out", Integer, nullable=False),
    Column("session_header", String),
    Column("body_read_ms", Float),
    Column("validated_ms", Float),
    Column("committed_ms", Float),
    Column("report_ready_ms", Float),
    Column("notify_logged_ms", Float),
    Column("total_ms", Float, nullable=False),
    Column("received_at", String, nullable=False),
)

client_timings = Table(  # 폰 쪽 시각 원자료(폰 monotonic). 서버 시계와 빼지 않는다
    "client_timings", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String, nullable=False, index=True),
    Column("device_id", String, nullable=False),
    Column("event_id", String),
    Column("stage", String, nullable=False),
    Column("t_ns", Integer, nullable=False),
    Column("clock", String, nullable=False),
    Column("offset_json", Text),
    Column("upload_request_id", String, nullable=False),
    Column("received_at", String, nullable=False),
)


def utcnow_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _migrate_report_subject(engine: Engine) -> None:
    # SQLite는 NOT NULL을 제자리에서 풀 수 없다. 자식 외래 키가 계속 reports를
    # 가리키도록 기존 테이블의 이름을 바꾸지 않고 복사한다.
    borrowed = engine.raw_connection()
    conn = borrowed.driver_connection
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("BEGIN IMMEDIATE")
        columns = [row[1] for row in conn.execute("PRAGMA table_info(reports)")]
        if "bundle_id" not in columns:
            migration = MetaData()
            events.to_metadata(migration)
            bundles.to_metadata(migration)
            replacement = reports.to_metadata(migration, name="reports_e1")
            conn.execute(str(CreateTable(replacement).compile(dialect=engine.dialect)))
            names = ", ".join(col.name for col in reports.c if col.name != "bundle_id")
            conn.execute(f"INSERT INTO reports_e1 ({names}) SELECT {names} FROM reports")
            conn.execute("DROP TABLE reports")
            conn.execute("ALTER TABLE reports_e1 RENAME TO reports")
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("보고서 DB 외래키 검증 실패")
        conn.commit()
    finally:
        conn.rollback()
        conn.execute("PRAGMA foreign_keys=ON")
        borrowed.close()


def make_engine(db_path: Path) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 5},
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn, _record):
        # pysqlite의 암묵 트랜잭션을 끄고 BEGIN을 직접 실행한다.
        dbapi_conn.isolation_level = None
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    @event.listens_for(engine, "begin")
    def _on_begin(conn):
        conn.exec_driver_sql("BEGIN IMMEDIATE")

    metadata.create_all(engine)
    _migrate_report_subject(engine)
    with engine.begin() as conn:
        # 알림 전달 열을 추가한다. 기존 행에는 dry-run을 적용한다.
        existing = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(notifications)")}
        additions = {
            "delivery_mode": "VARCHAR NOT NULL DEFAULT 'dry_run'",
            "attempt_count": "INTEGER NOT NULL DEFAULT 0",
            "last_status_code": "INTEGER", "last_attempt_at": "VARCHAR",
            "next_attempt_at": "VARCHAR", "sent_at": "VARCHAR", "last_error": "VARCHAR",
            "lease_until": "VARCHAR",
        }
        for name, sql_type in additions.items():
            if name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE notifications ADD COLUMN {name} {sql_type}")
        if conn.execute(select(meta.c.value).where(meta.c.key == "schema_version")).first() is None:
            conn.execute(insert(meta).values(key="schema_version", value=DB_SCHEMA_VERSION))
        if conn.execute(select(meta.c.key).where(meta.c.key == "notify_schema_version")).first() is None:
            conn.execute(insert(meta).values(key="notify_schema_version", value="notify-v1"))
    return engine

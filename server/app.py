"""앱 팩토리.

    <저장소 .venv 의 python> -m uvicorn \
        server.app:create_app --factory --host 127.0.0.1 --port 8000

설정 검사(fail-closed) 에 걸리면 앱을 만들지 않는다. Swagger UI(/docs) 는 CDN 스크립트를
불러오므로 끈다(외부 호출 0).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, text

from server.api import blobs as blobs_api
from server.api import events as events_api
from server.api import measure as measure_api
from server.api import models as models_api
from server.api import reports as reports_api
from server.blobs import BlobStore
from server.classmap import ClassMapError, ClassMapRegistry
from server.config import ConfigError, ServerConfig, load_config, validate_config
from server.db import make_engine
from server.ingest import IngestService
from server.measure.middleware import MeasureMiddleware
from server.notify.dryrun import DryRunSink
from server.notify.rules import Notifier
from server.notify.worker import OutboxWorker
from server.report.knowledge import Knowledge, KnowledgeError, load_knowledge
from server.report.service import ReportService
from server.schemas.event_v0 import SCHEMA_VERSION
from webapp import pages as web_pages


@dataclass
class Services:
    config: ServerConfig
    engine: Engine
    class_maps: ClassMapRegistry
    blobs: BlobStore
    ingest: IngestService
    knowledge: Knowledge
    reports: ReportService
    notify_sink: DryRunSink | OutboxWorker


def build_services(config: ServerConfig) -> Services:
    validate_config(config)
    try:
        registry = ClassMapRegistry.from_paths(config.class_map_paths)
    except (ClassMapError, OSError) as exc:
        raise ConfigError(f"클래스 맵을 읽지 못했다: {exc}") from exc
    try:
        knowledge = load_knowledge(config.knowledge_path)
    except (KnowledgeError, OSError) as exc:
        raise ConfigError(f"지식표를 읽지 못했다(출처 없는 항목 포함): {exc}") from exc
    config.state_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(config.db_path)
    store = BlobStore(config.blob_dir, engine)
    sink = (OutboxWorker(engine, config) if config.effective_notify_mode == "live"
            else DryRunSink(engine, config.notify_log_path))
    reports = ReportService(engine, registry, knowledge, notify_config=config,
                            after_review=sink.drain)
    ingest = IngestService(engine, config, registry, on_stored=reports.generate_if_pending,
                           notifier=Notifier(config, registry), after_commit=sink.drain)
    return Services(config=config, engine=engine, class_maps=registry, blobs=store, ingest=ingest,
                    knowledge=knowledge, reports=reports, notify_sink=sink)


def create_app(config: ServerConfig | None = None) -> FastAPI:
    services = build_services(config if config is not None else load_config())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.reports.recover_pending()  # 검증 항목: 커밋 뒤 · 생성 전 종료로 남은 pending 복구
        if isinstance(services.notify_sink, OutboxWorker):
            services.notify_sink.start()
        else:
            services.notify_sink.drain()  # dry-run pending 복구
        try:
            yield
        finally:
            if isinstance(services.notify_sink, OutboxWorker):
                services.notify_sink.close()
            services.engine.dispose()

    app = FastAPI(title="NOVA508 현장 서버", version="0.1.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.services = services
    app.add_middleware(MeasureMiddleware, engine=services.engine)
    app.include_router(events_api.router)
    app.include_router(blobs_api.router)
    app.include_router(reports_api.router)
    app.include_router(models_api.router)
    app.include_router(measure_api.router)
    app.include_router(web_pages.router)
    app.mount("/static", StaticFiles(directory=web_pages.STATIC_DIR), name="static")

    @app.get("/healthz")
    def healthz():
        with services.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ok", "schema_version": SCHEMA_VERSION,
                "class_maps": services.class_maps.versions()}

    return app

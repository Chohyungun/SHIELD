"""NOVA508 FastAPI 앱.

    python -m uvicorn \
        server.app:create_app --factory --host 127.0.0.1 --port 8000

설정 검사를 통과해야 앱을 띄운다. Swagger UI(/docs)는 CDN 스크립트를 불러오므로 끈다.
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, text

from server.api import blobs as blobs_api
from server.api import bundles as bundles_api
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
from server.report.bundles import BundleService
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
    bundles: BundleService | None = None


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
            and not config.report6_enabled
            else DryRunSink(engine, config.notify_log_path))
    reports = ReportService(engine, registry, knowledge, notify_config=config,
                            after_review=sink.drain)
    ingest = IngestService(engine, config, registry, on_stored=reports.generate_if_pending,
                           notifier=Notifier(config, registry), after_commit=sink.drain)
    bundles = None
    if config.report6_enabled:
        bundles = BundleService(config, engine, reports, sink)
        reports.after_bundle_pending = bundles.wake
    return Services(config=config, engine=engine, class_maps=registry, blobs=store, ingest=ingest,
                    knowledge=knowledge, reports=reports, notify_sink=sink, bundles=bundles)


def create_app(config: ServerConfig | None = None, *, report6_ready: threading.Event | None = None,
               report6_instance: str | None = None) -> FastAPI:
    config = config if config is not None else load_config()
    if config.report6_enabled and (report6_ready is None or report6_instance is None):
        raise ConfigError("Report6은 python -m server.serve_report6으로 시작해야 한다")
    services = build_services(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services.bundles is not None:
            services.bundles.start()
        else:
            services.reports.recover_pending()
        if isinstance(services.notify_sink, OutboxWorker):
            services.notify_sink.start()
        else:
            services.notify_sink.drain()  # dry-run pending 복구
        try:
            yield
        finally:
            if isinstance(services.notify_sink, OutboxWorker):
                services.notify_sink.close()
            if services.bundles is not None:
                services.bundles.close()
            services.engine.dispose()

    app = FastAPI(title="NOVA508 현장 서버", version="0.1.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.services = services
    app.add_middleware(MeasureMiddleware, engine=services.engine)
    app.include_router(events_api.router)
    app.include_router(blobs_api.router)
    app.include_router(bundles_api.router)
    app.include_router(reports_api.router)
    app.include_router(models_api.router)
    app.include_router(measure_api.router)
    app.include_router(web_pages.router)
    app.mount("/static", StaticFiles(directory=web_pages.STATIC_DIR), name="static")

    if config.report6_enabled:
        @app.middleware("http")
        async def report6_scope(request, call_next):
            path = request.url.path
            if path == "/healthz":
                return await call_next(request)
            if not report6_ready.is_set():
                return Response(status_code=503)
            local = request.scope.get("server") or (None, None)
            loopback = local[0] == "127.0.0.1"
            if path == "/" and request.method in ("GET", "HEAD"):
                return RedirectResponse("/bundles", status_code=303)
            report_read = path.startswith(("/static/", "/bundles/")) or path == "/bundles"
            if report_read and (loopback or request.method in ("GET", "HEAD")):
                response = await call_next(request)
                if path.startswith("/bundles"):
                    response.headers["Cache-Control"] = "private, no-store"
                return response
            if loopback and path.startswith("/api/v1/bundles/"):
                return await call_next(request)
            return Response(status_code=404)

    @app.get("/healthz")
    def healthz():
        with services.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        payload = {"status": "ok", "schema_version": SCHEMA_VERSION,
                   "class_maps": services.class_maps.versions()}
        if config.report6_enabled:
            payload.update(instance=report6_instance, ready=report6_ready.is_set())
        return payload

    return app

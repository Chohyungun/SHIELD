"""합성 자격증명과 모의 전송만 사용하는 알림 시험. 실제 webhook 호출은 없다."""

from __future__ import annotations

import copy
import http.client
import ipaddress
import json
import sqlite3
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import func, select, update
from srv_helpers import AUTH, ORIGIN, post_event

from server import db
from server.config import ConfigError, load_config
from server.notify.live import LiveDiscordSender, retry_after_seconds
from server.notify.worker import OutboxWorker, resume_failed
from server.tools.synth_events import make_event


def live_config(make_config, **kw):
    # 실제 주소/자격증명을 fixture에 복사하지 않는다.
    addr = ipaddress.ip_network("100.64.0.0/10").network_address + 1
    base = make_config(notify_mode="live", public_base_url=f"http://{addr}",
                       discord_webhook_url="https://discord.com/api/webhooks/0/TEST_ONLY")
    return replace(base, **kw)


def test_live_gate_and_redacted_repr(make_config):
    cfg = live_config(make_config)
    assert cfg.effective_notify_mode == "live"
    assert cfg.discord_webhook_url not in repr(cfg)
    assert cfg.public_base_url not in repr(cfg)
    assert cfg.ingest_token not in repr(cfg)


@pytest.mark.parametrize("kw", [
    {"discord_webhook_url": None}, {"discord_webhook_url": "invalid"},
    {"notify_adapter": "bot"}, {"notify_allowed_origins": ("own_capture",)},
    {"notify_allowed_origins": ("aihub_71447",)}, {"notify_allowed_origins": ()},
    {"notify_allow_attachments": True}, {"public_base_url": "http://127.0.0.1"},
    {"public_base_url": "https://example.org"}, {"notify_mode": "invalid"},
])
def test_live_gate_falls_back_without_network(make_config, kw):
    cfg = live_config(make_config, **kw)
    assert cfg.effective_notify_mode == "dry_run"
    assert cfg.notify_warnings
    assert "TEST_ONLY" not in str(cfg.notify_warnings)


def test_notify_private_env_loading(make_config, tmp_path):
    cfg = live_config(make_config)
    p = tmp_path / "server.yaml"
    p.write_text("{}")
    loaded = load_config(p,
        env={"NOVA508_NOTIFY_MODE": "live", "NOVA508_DISCORD_WEBHOOK_URL": cfg.discord_webhook_url,
             "NOVA508_PUBLIC_BASE_URL": cfg.public_base_url})
    assert loaded.effective_notify_mode == "live"
    assert "TEST_ONLY" not in repr(loaded)


def test_credentials_refused_outside_local_config(tmp_path):
    p = tmp_path / "tracked.yaml"
    p.write_text("discord_webhook_url: TEST_ONLY\n")
    with pytest.raises(ConfigError, match="미추적"):
        load_config(p, env={})


@pytest.fixture
def mock_webhook():
    calls = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            code, headers = replies.pop(0) if replies else (204, {})
            self.send_response(code)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()

    def factory(host, *, timeout):
        assert host == "discord.com"
        return http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)

    yield calls, replies, factory
    server.shutdown()
    thread.join()
    server.server_close()


def stored_payload(make_client, cfg):
    client = make_client(config=replace(cfg, notify_mode="dry_run"))
    post_event(client, make_event(seed=801, policy="metadata", n_det=1).event)
    with client.app.state.services.engine.connect() as conn:
        return json.loads(conn.execute(select(db.notifications.c.payload_json)).scalar_one())


@pytest.mark.parametrize("code", [200, 204, 429, 500, 400, 401, 403, 404, 302])
def test_webhook_loopback_responses(make_config, make_client, mock_webhook, code, caplog):
    cfg = live_config(make_config)
    payload = stored_payload(make_client, cfg)
    calls, replies, factory = mock_webhook
    replies.append((code, {"Retry-After": "600.5", "Location": "https://example.org"}))
    result = LiveDiscordSender(cfg, connection_factory=factory).send(payload)
    assert result.status_code == code and result.retry_after == 600.5
    assert calls == [payload]  # 리디렉션도 한 번뿐이다.
    assert "TEST_ONLY" not in caplog.text and cfg.public_base_url not in caplog.text


def test_sender_blocks_image_attachment_and_mentions(make_config, make_client, mock_webhook):
    cfg = live_config(make_config)
    payload = stored_payload(make_client, cfg)
    calls, _, factory = mock_webhook
    sender = LiveDiscordSender(cfg, connection_factory=factory)
    mutations = [lambda p: p.update(attachments=[{}]),
                 lambda p: p["embeds"][0].update(image={"url": "https://example.org"}),
                 lambda p: p["embeds"][0].update(thumbnail={"url": "https://example.org"}),
                 lambda p: p["embeds"][0]["fields"][0].update(value="https://example.org/image"),
                 lambda p: p.update(allowed_mentions={"parse": ["everyone"]})]
    for mutate in mutations:
        bad = copy.deepcopy(payload)
        mutate(bad)
        assert sender.send(bad).error == "unsafe_payload"
    assert calls == []


@pytest.mark.parametrize("error,category", [(TimeoutError, "timeout"), (OSError, "connection")])
def test_sender_sanitizes_network_errors(make_config, make_client, error, category, caplog):
    cfg = live_config(make_config)
    payload = stored_payload(make_client, cfg)

    def broken(*args, **kwargs):
        raise error(cfg.discord_webhook_url)

    result = LiveDiscordSender(cfg, connection_factory=broken).send(payload)
    assert result.error == category and result.status_code is None
    assert "TEST_ONLY" not in repr(result) + caplog.text


@pytest.mark.parametrize("value,expected", [("2.5", 2.5), ("nan", None), ("inf", None),
                                           ("-1", None), ("invalid", None), (None, None),
                                           ("1e100", 1e100),
                                           ("Thu, 05 Nov 2026 00:10:00 GMT", 600)])
def test_retry_after_parser(value, expected):
    assert retry_after_seconds(value, datetime(2026, 11, 5, tzinfo=UTC)) == expected


def test_existing_outbox_migrates_idempotently(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE notifications (
              notif_id INTEGER PRIMARY KEY, event_id VARCHAR, rule_id VARCHAR NOT NULL,
              dedup_key VARCHAR NOT NULL, status VARCHAR NOT NULL, payload_json TEXT,
              payload_bytes INTEGER, created_at VARCHAR NOT NULL, UNIQUE(event_id, rule_id));
            INSERT INTO notifications VALUES(1,'event','defect','key','pending','{}',2,'time');
        """)
    for _ in range(2):
        engine = db.make_engine(path)
        with engine.connect() as conn:
            row = conn.execute(select(db.notifications)).one()
            assert row.status == "pending" and row.delivery_mode == "dry_run"
            assert row.attempt_count == 0 and row.last_status_code is None
        engine.dispose()


def queued(make_config, make_client, *, count=1, origin="synthetic"):
    cfg = live_config(make_config)
    client = make_client(config=replace(cfg, notify_mode="dry_run", notify_window_minutes=0))
    for index in range(count):
        ev = make_event(seed=810, index=index, policy="metadata", n_det=1).event
        post_event(client, ev)
    engine = client.app.state.services.engine
    with engine.begin() as conn:
        conn.execute(update(db.notifications).values(delivery_mode="live", status="pending"))
        if origin != "synthetic":
            conn.execute(update(db.events).values(data_origin=origin))
    return cfg, client, engine


def event_rows(engine):
    with engine.connect() as conn:
        return conn.execute(select(db.notifications).order_by(db.notifications.c.notif_id)).all()


@pytest.mark.parametrize("code,status", [(204, "sent"), (429, "retry"), (503, "retry"),
                                        (400, "failed"), (401, "failed"), (403, "failed"),
                                        (404, "failed"), (302, "failed")])
def test_worker_records_delivery_and_retries(make_config, make_client, mock_webhook, code, status):
    cfg, _, engine = queued(make_config, make_client)
    calls, replies, factory = mock_webhook
    replies.append((code, {"Retry-After": "600"}))
    now = [datetime(2026, 11, 5, tzinfo=UTC)]
    worker = OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory),
                          clock=lambda: now[0], jitter=lambda: 0)
    assert worker.run_once() == 1
    row = event_rows(engine)[0]
    assert row.status == status and row.last_status_code == code and row.attempt_count == 1
    assert row.last_attempt_at and row.lease_until is None
    assert calls[0]["content"].startswith("[event:1]")
    if status == "retry":
        delay = 600 if code == 429 else 5
        now[0] += timedelta(seconds=delay - 1)
        assert worker.run_once() == 0
        now[0] += timedelta(seconds=1)
        # 동일 DB를 새 worker가 읽어 재개한다.
        restarted = OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory),
                                 clock=lambda: now[0], jitter=lambda: 0)
        assert restarted.run_once() == 1
        assert event_rows(engine)[0].status == "sent"
        assert event_rows(engine)[0].attempt_count == 2
        assert calls[1]["content"] == calls[0]["content"]
    elif status == "failed":
        assert worker.run_once() == 0
        assert resume_failed(engine, report=False, notif_id=1)
        assert worker.run_once() == 1 and event_rows(engine)[0].status == "sent"


def test_rate_limit_pauses_all_rows_across_restart(make_config, make_client, mock_webhook):
    cfg, _, engine = queued(make_config, make_client, count=2)
    calls, replies, factory = mock_webhook
    replies.append((429, {"Retry-After": "601"}))
    now = datetime(2026, 11, 5, tzinfo=UTC)
    sender = LiveDiscordSender(cfg, connection_factory=factory)
    assert OutboxWorker(engine, cfg, sender, clock=lambda: now).run_once() == 1
    assert OutboxWorker(engine, cfg, sender, clock=lambda: now).run_once() == 0
    assert len(calls) == 1


@pytest.mark.parametrize("origin", ["aihub_71447", "own_capture", "unknown"])
def test_worker_checks_actual_origin_before_http(make_config, make_client, mock_webhook, origin):
    cfg, _, engine = queued(make_config, make_client, origin=origin)
    calls, _, factory = mock_webhook
    assert OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory)).run_once() == 1
    assert event_rows(engine)[0].status == "blocked" and calls == []


def test_disabled_live_preserves_pending_and_logs_hide_internal_address(make_config, make_client):
    cfg, client, engine = queued(make_config, make_client)
    assert OutboxWorker(engine, replace(cfg, discord_webhook_url=None)).run_once() == 0
    client.app.state.services.notify_sink.drain()
    assert event_rows(engine)[0].status == "pending"
    assert cfg.public_base_url not in cfg.notify_log_path.read_text()


def test_claim_lease_and_success_before_record_crash_allow_duplicates(make_config, make_client,
                                                                  mock_webhook):
    cfg, _, engine = queued(make_config, make_client)
    calls, _, factory = mock_webhook
    now = datetime(2026, 11, 5, tzinfo=UTC)
    sender = LiveDiscordSender(cfg, connection_factory=factory)
    worker = OutboxWorker(engine, cfg, sender, clock=lambda: now)
    row = worker._claim(db.notifications, now)
    assert worker._deliver(db.notifications, row).status_code == 204
    restarted = OutboxWorker(engine, cfg, sender, clock=lambda: now)
    assert restarted.run_once() == 0  # 유효한 임대는 뺏지 않는다.
    restarted.clock = lambda: now + timedelta(seconds=31)
    assert restarted.run_once() == 1
    assert len(calls) == 2 and calls[0]["content"] == calls[1]["content"]


def test_worker_thread_lifespan_is_nonblocking(make_config, make_client, mock_webhook, monkeypatch):
    from server.notify import worker as worker_module

    cfg = live_config(make_config)
    calls, _, factory = mock_webhook
    monkeypatch.setattr(worker_module, "LiveDiscordSender",
                        lambda config: LiveDiscordSender(config, connection_factory=factory))
    client = make_client(config=cfg)
    worker = client.app.state.services.notify_sink
    assert worker._thread.is_alive()
    post_event(client, make_event(seed=820, policy="metadata", n_det=1).event)
    deadline = threading.Event()
    for _ in range(200):
        if event_rows(worker.engine)[0].status == "sent":
            break
        deadline.wait(0.01)
    assert len(calls) == 1 and event_rows(worker.engine)[0].status == "sent"
    worker.close()
    assert not worker._thread.is_alive()


def review_report(client, report_id, action, revision=1, note="TEST_NOTE_NOT_EXPORTED"):
    return client.post(f"/api/v1/reports/{report_id}/review", headers=AUTH,
                       json={"action": action, "reviewer": "TEST_REVIEWER_NOT_EXPORTED",
                             "note": note, "revision": revision})


def report_rows(engine):
    with engine.connect() as conn:
        return conn.execute(select(db.report_notifications).order_by(
            db.report_notifications.c.notif_id)).all()


@pytest.mark.parametrize("action,status,title", [("approve", "approved", "확정 판정"),
                                                 ("reject", "rejected", "반려"),
                                                 ("retake", "retake_requested", "재촬영 요청")])
def test_report_final_states_safe_summary(client, action, status, title):
    ev = make_event(seed=831, policy="metadata", n_det=2).event
    post_event(client, ev)
    svc = client.app.state.services
    rep = svc.reports.get_for_event(ev["event_id"])
    assert review_report(client, rep["report_id"], action).status_code == 200
    row = report_rows(svc.engine)[0]
    assert row.status == "logged" and row.report_status == status and row.revision == 1
    payload = json.loads(row.payload_json)
    assert title in payload["content"] and "합성" in payload["content"]
    fields = {f["name"]: f["value"] for f in payload["embeds"][0]["fields"]}
    assert fields["검출 수"] == "2" and fields["검토 ID"] == str(row.review_action_id)
    for forbidden in ("TEST_NOTE", "TEST_REVIEWER", "bbox", "source_ref", "원인", "조치"):
        assert forbidden not in row.payload_json


def test_report_reopen_and_same_revision_reapproval_have_separate_identity(client):
    ev = make_event(seed=832, policy="metadata", n_det=1).event
    post_event(client, ev)
    svc = client.app.state.services
    rid = svc.reports.get_for_event(ev["event_id"])["report_id"]
    assert review_report(client, rid, "approve").status_code == 200
    assert review_report(client, rid, "approve").status_code == 409
    assert review_report(client, rid, "reopen").status_code == 200
    assert len(report_rows(svc.engine)) == 1
    assert review_report(client, rid, "reject", revision=2).status_code == 409
    assert review_report(client, rid, "reject").status_code == 200
    rows = report_rows(svc.engine)
    assert [r.review_action_id for r in rows] == [1, 3]
    assert [r.revision for r in rows] == [1, 1]


def test_report_transition_and_outbox_rollback_together(client):
    ev = make_event(seed=833, policy="metadata", n_det=1).event
    post_event(client, ev)
    svc = client.app.state.services
    rid = svc.reports.get_for_event(ev["event_id"])["report_id"]

    def fail(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO report_notifications"):
            raise RuntimeError("TEST_ROLLBACK")

    sa_event.listen(svc.engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(RuntimeError, match="TEST_ROLLBACK"):
            review_report(client, rid, "approve")
    finally:
        sa_event.remove(svc.engine, "before_cursor_execute", fail)
    assert svc.reports.get_for_event(ev["event_id"])["status"] == "draft"
    assert report_rows(svc.engine) == []
    with svc.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(db.review_actions)).scalar_one() == 0


def test_report_pending_recovers_and_sends_only_summary(make_config, make_client, mock_webhook):
    cfg, client, engine = queued(make_config, make_client)
    with engine.connect() as conn:
        rep = conn.execute(select(db.reports)).one()
    svc = client.app.state.services
    svc.reports.notify_config = cfg
    svc.reports.after_review = None  # 커밋 뒤 worker 호출 전 종료를 재현한다.
    assert review_report(client, rep.report_id, "approve").status_code == 200
    assert report_rows(engine)[0].status == "pending"
    calls, _, factory = mock_webhook
    worker = OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory))
    assert worker.run_once() == 2
    assert report_rows(engine)[0].status == "sent" and len(calls) == 2
    assert calls[1]["content"].startswith("[report:1]")
    assert "확정 판정" in calls[1]["content"]
    assert worker.run_once() == 0


def test_ops_gate_warning_and_delivery_details(make_config, make_client):
    cfg, client, engine = queued(make_config, make_client)
    failed_cfg = replace(cfg, discord_webhook_url=None)
    svc = client.app.state.services
    svc.config = failed_cfg
    with engine.begin() as conn:
        conn.execute(update(db.notifications).values(status="failed", attempt_count=3,
            last_status_code=401, last_error="http_permanent", last_attempt_at=db.utcnow_iso()))
    page = client.get("/ops")
    assert page.status_code == 200
    for text in ("요청 모드", "live", "dry_run", "실전송 차단", "전송 실패 — 조치 필요",
                 "3 / 401", "설정·권한 확인 필요", "최근 시도", "다음 시도"):
        assert text in page.text
    assert cfg.public_base_url not in page.text and "TEST_ONLY" not in page.text
    assert 'data-delivery-status="failed"' in client.get(
        f"/events/{event_rows(engine)[0].event_id}").text
    assert client.post("/ops/notifications/event/1/resume", headers=ORIGIN).status_code == 403


def test_ops_resume_requires_origin_and_failed_live_row(make_config, make_client):
    cfg, client, engine = queued(make_config, make_client)
    svc = client.app.state.services
    svc.config = cfg
    with engine.begin() as conn:
        conn.execute(update(db.notifications).values(status="failed"))
    page = client.get("/ops").text
    assert "설정 수정 후 재개" in page
    path = "/ops/notifications/event/1/resume"
    assert client.post(path, follow_redirects=False).status_code == 403
    assert client.post(path, headers={"Origin": "https://example.org"}).status_code == 403
    response = client.post(path, headers=ORIGIN, follow_redirects=False)
    assert response.status_code == 303
    assert event_rows(engine)[0].status == "pending"
    assert client.post(path, headers=ORIGIN).status_code == 409


def test_ops_report_delivery_and_error_text_are_safe(client):
    ev = make_event(seed=840, policy="metadata", n_det=1).event
    post_event(client, ev)
    svc = client.app.state.services
    rep = svc.reports.get_for_event(ev["event_id"])
    assert review_report(client, rep["report_id"], "retake").status_code == 200
    with svc.engine.begin() as conn:
        conn.execute(update(db.report_notifications).values(last_error="TEST_ONLY_SECRET"))
    for path in ("/ops", f"/events/{ev['event_id']}", f"/events/{ev['event_id']}/report"):
        page = client.get(path).text
        assert "report:1" in page and "보고서 retake_requested" in page
        assert "TEST_ONLY_SECRET" not in page


@pytest.mark.parametrize("raw", ["null", "3", "synthetic", "[synthetic, own_capture]"])
def test_bad_origin_config_is_fail_closed(tmp_path, make_config, raw):
    p = tmp_path / "settings.yaml"
    p.write_text(f"notify_mode: live\nnotify_allowed_origins: {raw}\n")
    cfg = live_config(make_config)
    loaded = load_config(p, env={"NOVA508_DISCORD_WEBHOOK_URL": cfg.discord_webhook_url,
                                "NOVA508_PUBLIC_BASE_URL": cfg.public_base_url})
    assert loaded.effective_notify_mode == "dry_run" and loaded.notify_warnings


def test_internal_address_refused_in_yaml(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("public_base_url: TEST_ONLY\n")
    with pytest.raises(ConfigError, match=".env.local"):
        load_config(p, env={})


def test_report_origin_is_checked_on_restart(make_config, make_client, mock_webhook):
    cfg, client, engine = queued(make_config, make_client)
    svc = client.app.state.services
    with engine.connect() as conn:
        rid = conn.execute(select(db.reports.c.report_id)).scalar_one()
    svc.reports.notify_config = cfg
    svc.reports.after_review = None
    assert review_report(client, rid, "reject").status_code == 200
    with engine.begin() as conn:
        conn.execute(update(db.events).values(data_origin="aihub_71447"))
    calls, _, factory = mock_webhook
    assert OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory)).run_once() == 2
    assert report_rows(engine)[0].status == "blocked" and calls == []


def test_extreme_retry_after_never_retries_early(make_config, make_client, mock_webhook):
    cfg, _, engine = queued(make_config, make_client)
    calls, replies, factory = mock_webhook
    replies.append((429, {"Retry-After": "1e100"}))
    worker = OutboxWorker(engine, cfg, LiveDiscordSender(cfg, connection_factory=factory))
    assert worker.run_once() == 1
    assert event_rows(engine)[0].next_attempt_at.startswith("9999-")
    assert worker.run_once() == 0 and len(calls) == 1


def test_yaml_parse_error_does_not_echo_credential(tmp_path, caplog):
    p = tmp_path / "settings.yaml"
    p.write_text("discord_webhook_url: [TEST_ONLY_SECRET\n")
    with pytest.raises(ConfigError) as exc:
        load_config(p, env={})
    assert "TEST_ONLY_SECRET" not in str(exc.value) + caplog.text
    assert exc.value.__suppress_context__


def test_yaml_non_mapping_is_refused_without_values(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("[TEST_ONLY_SECRET]\n")
    with pytest.raises(ConfigError) as exc:
        load_config(p, env={})
    assert "TEST_ONLY_SECRET" not in str(exc.value)


@pytest.mark.parametrize("origins,live", [
    (("own_capture",), True), (("synthetic", "own_capture"), True),
    (("synthetic", "own_capture", "aihub_71447"), False), (("aihub_71447",), False),
    (("unknown", "synthetic"), False),
])
def test_explicit_own_capture_origins_require_approved_root(make_config, tmp_path, origins, live):
    cfg = live_config(make_config, notify_allowed_origins=origins, real_data_approved_root=tmp_path)
    assert (cfg.effective_notify_mode == "live") is live
    assert replace(cfg, notify_allow_attachments=True).effective_notify_mode == "dry_run"


@pytest.mark.parametrize("ci,category", [(0, 302), (1, 303)])
def test_own_phone_event_and_review_forward_only_summary(make_config, make_client, tmp_path, ci, category):
    from server.config import E01_CMAP_PATH
    from server.notify.live import DeliveryResult, safe_payload
    from server.tools.verify_event_v02_goldens import VECTORS

    cfg = live_config(make_config, notify_allowed_origins=("own_capture",), real_data_approved_root=tmp_path)
    mapping = E01_CMAP_PATH.with_name("e02-scratch-flaking-nc2-v1.yaml")
    cfg = replace(cfg, class_map_paths=(*cfg.class_map_paths, mapping))
    client = make_client(config=replace(cfg, notify_mode="dry_run"))
    svc = client.app.state.services
    ev = json.loads((VECTORS / "G-E1-001-01.json").read_bytes())
    ev["data_origin"] = "own_capture"
    ev["device"]["device_id"] = "PRIVATE_PHONE_SERIAL"
    ev["capture"].update(media_ref="session-private", source_ref="private-photo.jpg")
    ev["model"].update(class_map_version="e02-scratch-flaking-nc2-v1", model_id="PRIVATE_PHONE_SERIAL")
    ev["detections"][0].update(class_index=ci, category_id=category, bbox_xywh=[19.125, 23.5, 15.0, 17.0])
    assert post_event(client, ev).status_code == 201
    rep = svc.reports.get_for_event(ev["event_id"])
    assert rep["status"] == "draft"

    seen = []
    class Sink:
        def send(self, payload):
            assert safe_payload(payload, cfg.public_base_url)
            seen.append(payload)
            return DeliveryResult(status_code=204)

    worker = OutboxWorker(svc.engine, cfg, Sink())
    private = "/private/field/camera/PRIVATE_PHONE_SERIAL.jpg"
    unsafe_row = json.dumps({"content": private, "embeds": [{"image": {"url": "data:image/jpeg;base64,TEST"}}]})
    with svc.engine.begin() as conn:
        conn.execute(update(db.notifications).values(status="pending", delivery_mode="live", payload_json=unsafe_row))
    assert worker.run_once() == 1 and len(seen) == 1
    svc.reports.notify_config = cfg
    svc.reports.after_review = None
    assert review_report(client, rep["report_id"], "approve").status_code == 200
    with svc.engine.begin() as conn:
        conn.execute(update(db.report_notifications).values(payload_json=unsafe_row))
    assert worker.run_once() == 1 and worker.run_once() == 0
    event, report = seen
    assert event["content"] == "[event:1] [NOVA508 · 직접 촬영 · 임시 기준] 결함 검출"
    assert report["content"] == "[report:1] [NOVA508] 보고서 승인(확정 판정)"
    assert [f["name"] for f in event["embeds"][0]["fields"]] == [
        "검출 수", "판독 보류", "결함 종류", "최대 신뢰도", "자료"]
    assert event["embeds"][0]["fields"][2]["value"] == ("스크래치 1건", "도막떨어짐 1건")[ci]
    assert [f["name"] for f in report["embeds"][0]["fields"]] == [
        "검토 ID", "판", "검토 결과", "검출 수", "판독 보류", "자료", "검토 이력"]
    for msg in seen:
        assert set(msg) == {"content", "embeds", "allowed_mentions"} and msg["allowed_mentions"] == {"parse": []}
        assert set(msg["embeds"][0]) == {"title", "url", "timestamp", "fields", "footer"}
        wire = json.dumps(msg, ensure_ascii=False)
        for value in (private, "data:image/", "19.125", "23.5", "bbox", "private-photo.jpg", "PRIVATE_PHONE_SERIAL", "session-private",
                      ev["image"]["sha256"], "TEST_REVIEWER", "TEST_NOTE", "attachments", "thumbnail", "source_ref"):
            assert value not in wire

    with svc.engine.begin() as conn:
        conn.execute(update(db.notifications).values(status="pending", rule_id="stale_model"))
        conn.execute(update(db.report_notifications).values(status="pending", report_status="rejected"))
    assert worker.run_once() == 2 and len(seen) == 2
    assert event_rows(svc.engine)[0].last_error == report_rows(svc.engine)[0].last_error == "outside_camera_scope"

    # Even a re-queued event and report cannot transmit AI Hub or replay data on the own-camera scope.
    for origin, source in [("aihub_71447", "phone_camera_handheld"), ("own_capture", "file_replay"),
                           ("synthetic", "phone_camera_handheld")]:
        with svc.engine.begin() as conn:
            conn.execute(update(db.events).values(data_origin=origin, source=source))
            for table in (db.notifications, db.report_notifications):
                conn.execute(update(table).values(status="pending"))
        assert worker.run_once() == 2 and len(seen) == 2
        assert event_rows(svc.engine)[0].status == report_rows(svc.engine)[0].status == "blocked"


def test_own_camera_ingest_scope_excludes_other_inputs_and_blobs(make_config, make_client, tmp_path, monkeypatch):
    from srv_helpers import put_blob

    from server.tools.verify_event_v02_goldens import VECTORS

    monkeypatch.setattr(OutboxWorker, "start", lambda self: None)
    client = make_client(config=live_config(make_config, notify_allowed_origins=("own_capture",),
                                            real_data_approved_root=tmp_path))
    ev = json.loads((VECTORS / "G-E1-001-01.json").read_bytes())
    for origin in ("aihub_71447", "synthetic"):
        ev["data_origin"] = origin
        assert post_event(client, ev).status_code == 403
    ev["data_origin"] = "own_capture"
    ev["capture"].update(source="file_replay", time_basis="replay_frame_read")
    assert post_event(client, ev).status_code == 403
    ev["capture"].update(source="phone_camera_handheld", time_basis="camera_frame_received")
    assert post_event(client, ev).status_code == 201
    assert put_blob(client, "a"*64, b"fixture", headers={"X-Nova508-Data-Origin": "own_capture"}).status_code == 403

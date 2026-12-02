from __future__ import annotations

import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4, uuid5

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select, update
from srv_helpers import TOKEN, post_event

from server import db
from server.app import create_app
from server.config import E02_CMAP_PATH, ConfigError, load_config
from server.notify.bundles import promote_approved
from server.notify.live import DeliveryResult, safe_payload
from server.notify.worker import OutboxWorker
from server.report.gradcam import MODEL_ID, MODEL_SHA, Cam
from server.schemas.report_bundle import BUNDLE_NAMESPACE
from server.serve_report6 import bind_listeners, verify_health
from server.tools.synth_events import make_event

AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOCAL = "http://127.0.0.1:18473"
TAILNET = "http://100.64.5.8:18473"


def report6_config(make_config, tmp_path):
    base = make_config()
    return replace(base, report6_enabled=True, listen_port=18473, tailscale_ip="100.64.5.8",
                   public_base_url=TAILNET, real_data_approved_root=tmp_path,
                   class_map_paths=(*base.class_map_paths, E02_CMAP_PATH))


def client_for(config, *, start=False):
    ready = threading.Event()
    if start:
        ready.set()
    app = create_app(config, report6_ready=ready, report6_instance="test-instance")
    return TestClient(app, base_url=LOCAL, client=("127.0.0.1", 55750)), ready


def fixture_bundle(*, jpeg=True):
    raw = io.BytesIO()
    Image.new("RGB", (32, 24), "#a8531b").save(raw, "JPEG")
    photo = raw.getvalue()
    sha = hashlib.sha256(photo).hexdigest()
    session, first, second = "20261130-150000-0123abcd", str(uuid4()), str(uuid4())
    bundle_id = str(uuid5(BUNDLE_NAMESPACE, f"{session}/{first}"))
    wall = "2026-11-30T15:00:01+09:00"
    payload = {
        "bundle": {
            "schema_version": "nova508.inspection_bundle.v1",
            "bundle_id": bundle_id, "session_id": session, "data_origin": "own_capture",
            "capture_source": "phone_camera_handheld", "time_basis": "camera_pts_us",
            "start_wall": "2026-11-30T15:00:00+09:00", "end_wall": wall,
            "event_ids": [first, second], "detection_frames": 2,
            "max_boxes_per_frame_by_class": {"302": 2, "303": 1},
            "cumulative_detections_by_class": {"302": 3, "303": 2},
            "max_score_by_class": {"302": 0.95, "303": 0.81},
            "model_id": MODEL_ID, "model_sha": MODEL_SHA,
            "class_map_version": "e02-scratch-flaking-nc2-v1",
            "representative_frames": [{
                "event_id": second, "frame_index": 50, "frame_sha256": sha,
                "wall": wall, "width": 32, "height": 24, "bytes": len(photo),
                "boxes": [{"class": 302, "score": 0.95, "xyxy_norm": [0.1, 0.2, 0.8, 0.9]},
                          {"class": 303, "score": 0.81, "xyxy_norm": [0.2, 0.4, 0.5, 0.9]}],
            }] if jpeg else [],
            "quality": {"end_reason": "user_stop", "held_detection_frames": 0,
                        "missing_photos": 0 if jpeg else 2, "invalid_photos": 0,
                        "photo_issue": None if jpeg else "폰에 사진 미보관"},
        },
        "explanation": None, "explanation_missing_reason": "모델 없음",
    }
    return payload, photo, sha


def bundle_paths(payload):
    bid = payload["bundle"]["bundle_id"]
    return f"/api/v1/bundles/{bid}", f"/bundles/{bid}/report"


def raw_manifest(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.mark.parametrize("source", ["phone_camera_handheld", "phone_camera_airborne"])
def test_v1_resumes_and_commits_exactly_once(make_config, tmp_path, source):
    cfg = report6_config(make_config, tmp_path)
    payload, photo, sha = fixture_bundle()
    payload["bundle"]["capture_source"] = source
    uri, report_uri = bundle_paths(payload)
    raw = raw_manifest(payload)
    digest = hashlib.sha256(raw).hexdigest()
    client, ready = client_for(cfg)
    with client:
        assert client.get(uri + "/status", headers=AUTH).status_code == 503
        ready.set()
        assert client.put(uri + "/manifest", content=raw).status_code == 401
        staged = client.put(uri + "/manifest", content=raw, headers=AUTH)
        assert staged.status_code == 201
        assert staged.json()["manifest_sha256"] == digest
        assert staged.json()["missing_frame_sha256s"] == [sha]
        assert client.put(uri + "/manifest", content=raw + b" ", headers=AUTH).status_code == 409
        assert client.put(uri + "/manifest", content=b"{", headers=AUTH).status_code == 409
        assert client.get(report_uri).status_code == 404
        assert client.get(f"{report_uri}/frames/{sha}").status_code == 404
        svc = client.app.state.services
        with svc.engine.connect() as conn:
            assert conn.scalar(select(func.count()).select_from(db.reports)) == 0
            assert conn.scalar(select(func.count()).select_from(db.bundle_notifications)) == 0
        error = client.post(uri + "/commit", json={"manifest_sha256": digest}, headers=AUTH)
        assert error.status_code == 409 and error.json()["error"]["detail"] == [sha]
        frame_uri = f"{uri}/frames/{sha}"
        headers = {**AUTH, "content-type": "image/jpeg"}
        corrupt = bytes([photo[0] ^ 1]) + photo[1:]
        assert client.put(frame_uri, content=corrupt, headers=headers).status_code == 422
        assert client.put(frame_uri, content=photo, headers=headers).status_code == 201
        assert client.put(frame_uri, content=photo, headers=headers).status_code == 200

    client, _ = client_for(cfg, start=True)
    with client:
        status = client.get(uri + "/status", headers=AUTH)
        assert status.json()["received_frame_sha256s"] == [sha]
        assert client.post(uri + "/commit", json={"manifest_sha256": "f" * 64},
                           headers=AUTH).status_code == 409
        with ThreadPoolExecutor(max_workers=6) as executor:
            replies = list(executor.map(lambda _: client.post(
                uri + "/commit", json={"manifest_sha256": digest}, headers=AUTH), range(6)))
        assert all(reply.status_code == 200 for reply in replies)
        receipt = replies[0].json()
        assert set(receipt) == {"bundle_id", "manifest_sha256", "report_id"}
        assert all(reply.json() == receipt for reply in replies)
        assert client.get(uri + "/status", headers=AUTH).json()["receipt"] == receipt
        received = client.get(f"{report_uri}/frames/{sha}")
        assert received.content == photo and received.headers["cache-control"] == "private, no-store"
        page = client.get(report_uri)
        assert page.status_code == 200
        assert ("드론에 단 폰으로 촬영 · 폰 안에서 검출" in page.text) == (
            source == "phone_camera_airborne")
        svc = client.app.state.services
        with svc.engine.connect() as conn:
            assert conn.scalar(select(db.bundles.c.body_json)).encode("utf-8") == raw
            assert conn.scalar(select(func.count()).select_from(db.reports)) == 1
            assert conn.scalar(select(func.count()).select_from(db.bundle_notifications)) == 1


@pytest.mark.parametrize(("field", "value"), [
    ("data_origin", "aihub_71447"), ("data_origin", "synthetic"),
    ("capture_source", "file_replay"), ("capture_source", "gallery"),
    ("detection_frames", 9), ("max_score_by_class", {"302": 0.9}),
])
def test_invalid_camera_or_bundle_is_not_staged(make_config, tmp_path, field, value):
    cfg = report6_config(make_config, tmp_path)
    payload, _, _ = fixture_bundle()
    payload["bundle"][field] = value
    uri, _ = bundle_paths(payload)
    client, _ = client_for(cfg, start=True)
    with client:
        assert client.put(uri + "/manifest", content=raw_manifest(payload),
                          headers=AUTH).status_code == 422
        assert client.get(uri + "/status", headers=AUTH).status_code == 404
    assert not (cfg.state_dir / "report6").exists()


def test_render_knowledge_review_and_discord_scope(make_config, tmp_path, monkeypatch):
    cfg = report6_config(make_config, tmp_path)
    kb = tmp_path / "kb.yaml"
    kb.write_text("""knowledge_version: test
entries:
  - category_id: 302
    kind: cause
    text: 검수된 문장
    source: {doc_id: G01, page: 12}
    scope: 검증 시나리오
    reviewed_by: KB_REVIEWER
    reviewed_at: 2026-11-30
""", encoding="utf-8")
    cfg = replace(cfg, knowledge_path=kb)
    client, _ = client_for(cfg, start=True)
    payload, photo, sha = fixture_bundle()
    new_model_sha = "e" * 64
    payload["bundle"].update(model_id="new-registered-model", model_sha=new_model_sha)
    uri, report_uri = bundle_paths(payload)
    services = client.app.state.services
    entry, = services.knowledge.entries
    png_out = io.BytesIO()
    Image.new("L", (32, 24), 218).save(png_out, "PNG")
    png = png_out.getvalue()
    png_sha = hashlib.sha256(png).hexdigest()
    fake = SimpleNamespace(checkpoint_sha256="d" * 64, input_size=(640, 640),
                           runtime=lambda: {"backend_requested": "cpu"}, compute=lambda _p, _b: [
        Cam(layer=16, anchor=10, iou=0.91, backend="cpu", png_sha256=png_sha, png=png,
            pixels_sha256="a" * 64), Cam(reason="unmatched_detection", backend="cpu")])
    monkeypatch.setitem(services.bundles.cams, new_model_sha, fake)
    monkeypatch.setattr(services.bundles, "start", lambda: None)
    bid = payload["bundle"]["bundle_id"]
    payload["explanation_missing_reason"] = None
    payload["explanation"] = {
        "schema_version": "nova508.bundle_explanation.v1",
        "bundle_id": bid, "status": "ok", "latency_ms": 240,
        "generated_at": "2026-11-30T15:04:05Z",
        "text_summary": "한 화면 최대 2개",
        "text_rationale": (f"PHONE_PRIVATE [{entry.entry_id}]\n"
                           "미검수 문헌 위치 [G09 p.34]\n<script>unsafe</script>"),
        "generator": {"model_id": "Qwen3-1.7B", "gguf_sha256": "b" * 64,
                      "sft_run_id": "test-sft", "prompt_template_sha": "c" * 64},
        "retrieved": [{"entry_id": entry.entry_id, "doc_id": "G01", "page": "12",
                       "section": None},
                      {"entry_id": "1" * 64, "doc_id": "G09", "page": "34"}],
        "causes": [{"entry_id": entry.entry_id, "text": "검수 문장과 강제로 다른 전화 문장"}],
        "actions": [{"entry_id": "1" * 64, "text": "검수 확인 실패 문장"}],
    }
    with client:
        # A tailnet request stays read-only even with valid ingestion credentials.
        remote = TestClient(client.app, base_url=TAILNET, client=("100.67.3.4", 40780))
        stage = client.put(uri + "/manifest", content=raw_manifest(payload), headers=AUTH)
        assert stage.status_code == 201
        assert remote.get(uri + "/status", headers=AUTH).status_code == 404
        assert client.put(f"{uri}/frames/{sha}", content=photo,
                          headers={**AUTH, "content-type": "image/jpeg"}).status_code == 201
        receipt = client.post(uri + "/commit", json={
            "manifest_sha256": stage.json()["manifest_sha256"]}, headers=AUTH)
        assert receipt.status_code == 200
        services.bundles.run_once()
        page = remote.get(report_uri)
        assert page.status_code == 200 and page.headers["Cache-Control"] == "private, no-store"
        for value in ("한 화면 최대 2개", "누적 관측 3회", "검출 프레임 2장", "검수된 문장",
                      "G01 p.12", "KB_REVIEWER", "Qwen3-1.7B", "test-sft",
                      "&lt;script&gt;unsafe&lt;/script&gt;", "대응 검출 미확인", "출처 확인 실패"):
            assert value in page.text
        assert "PHONE_PRIVATE [G01 p.12]" in page.text
        assert "미검수 문헌 위치 [G09 p.34] (미검수 근거)" in page.text
        assert "[G01 p.12] (미검수 근거)" not in page.text
        assert "d" * 64 in page.text
        assert services.bundles._frame_cams(
            {**payload["bundle"], "model_sha": "f" * 64},
            payload["bundle"]["representative_frames"][0],
        ) == [{"png_sha256": None, "backend": None, "reason": "model_mismatch"}] * 2
        assert f"PHONE_PRIVATE [{entry.entry_id}]" in page.text  # the expandable original
        assert "검수 문장과 강제로 다른 전화 문장" not in page.text
        assert "검수 확인 실패 문장" not in page.text
        assert "검토 결과 저장" not in page.text
        assert remote.get(f"{report_uri}/frames/{sha}/cam/0").content == png
        assert remote.get(f"{report_uri}/frames/{sha}/cam/1").status_code == 404
        assert remote.post(report_uri + "/review", data={"action": "approve"}).status_code == 404
        assert remote.get("/api/v1/blobs/" + sha).status_code == 404

        form = {"action": "approve", "reviewer": "REVIEW_PRIVATE", "note": "NOTE_PRIVATE"}
        response = client.post(report_uri + "/review", data={**form, "revision": 0},
                               headers={"origin": LOCAL})
        assert response.status_code == 409
        response = client.post(report_uri + "/review", data={**form, "revision": 1},
                               headers={"origin": LOCAL})
        assert response.status_code == 200 and "승인됨" in response.text
        assert "REVIEW_PRIVATE" in remote.get(report_uri + "/history").text

        live = replace(cfg, notify_mode="live", notify_allowed_origins=("own_capture",),
                       report6_live_bundle_ids=(bid,),
                       discord_webhook_url="https://discord.com/api/webhooks/123/TEST_ONLY")
        sent = []

        class Sink:
            def send(self, summary):
                assert safe_payload(summary, TAILNET)
                sent.append(summary)
                return DeliveryResult(status_code=204)

        with services.engine.begin() as conn:
            promote_approved(conn, live.report6_live_bundle_ids)
            conn.execute(update(db.bundle_notifications).values(payload_json='{"image":"unsafe"}'))
        worker = OutboxWorker(services.engine, live, sender=Sink())
        assert worker.run_once() == 2 and worker.run_once() == 0
        assert {msg["embeds"][0]["url"] for msg in sent} == {TAILNET + report_uri}
        wire = json.dumps(sent, ensure_ascii=False)
        for banned in ("unsafe", "PHONE_PRIVATE", "NOTE_PRIVATE", "REVIEW_PRIVATE", "KB_REVIEWER",
                       "0.95", sha, str(cfg.state_dir), "attachment", "thumbnail",
                       "G01", "G09", "미검수 근거", "검수된 문장"):
            assert banned not in wire


def test_gradcam_mapping_reads_pins_and_input_geometry(monkeypatch, tmp_path):
    path = tmp_path / "server.yaml"
    model_sha, checkpoint_sha = "a" * 64, "b" * 64
    template = f"""gradcam_models:
  "{model_sha}":
    checkpoint: ~/nova508_data/candidate.pt
    checkpoint_sha256: "{checkpoint_sha}"
    input_size: [960, 640]
"""
    path.write_text(template)
    model = load_config(path, env={}).gradcam_models[model_sha]
    assert model.checkpoint.is_absolute()
    assert model.checkpoint_sha256 == checkpoint_sha and model.input_size == (960, 640)
    path.write_text(template.replace("960", "959"))
    with pytest.raises(ConfigError):
        load_config(path, env={})


@pytest.mark.parametrize("with_phone_text", [False, True], ids=["missing", "no-kb-hit"])
def test_report_shows_phone_status_without_fallback(make_config, tmp_path, monkeypatch,
                                                     with_phone_text):
    cfg = report6_config(make_config, tmp_path)
    payload, _, _ = fixture_bundle(jpeg=False)
    if with_phone_text:
        payload["explanation_missing_reason"] = None
        payload["explanation"] = {
            "bundle_id": payload["bundle"]["bundle_id"], "status": "no_kb_hit", "latency_ms": 20,
            "generated_at": "2026-11-30T15:04:05Z", "text_summary": "폰 관측 요약",
            "text_rationale": "폰에서 문헌 검색 결과를 찾지 못했습니다.",
            "generator": {"model_id": "phone-fixture", "gguf_sha256": "b" * 64,
                          "sft_run_id": "test-sft", "prompt_template_sha": "c" * 64},
            "retrieved": [], "causes": [], "actions": [],
        }
    uri, report_uri = bundle_paths(payload)
    client, _ = client_for(cfg, start=True)
    service = client.app.state.services.bundles
    monkeypatch.setattr(service, "start", lambda: None)
    with client:
        stage = client.put(uri + "/manifest", content=raw_manifest(payload), headers=AUTH)
        assert stage.status_code == 201
        assert client.post(uri + "/commit", headers=AUTH, json={
            "manifest_sha256": stage.json()["manifest_sha256"]}).status_code == 200
        service.run_once()
        page = client.get(report_uri)
        assert "없음 · 폰에 사진 미보관" in page.text
        assert "없음 · 대표 사진 없음" in page.text
        if with_phone_text:
            assert "검색 근거 없음" in page.text and "폰 관측 요약" in page.text
            assert "설명 없음" not in page.text
        else:
            assert "설명 없음 · 모델 없음" in page.text
            assert "관측 요약 원문" not in page.text
            assert "폰이 기록한 생성 모델" not in page.text
        assert client.get("/events").status_code == 404


def test_ambiguous_discord_outcome_is_not_resent(make_config, tmp_path, monkeypatch):
    cfg = report6_config(make_config, tmp_path)
    payload, _, _ = fixture_bundle(jpeg=False)
    uri, _ = bundle_paths(payload)
    client, _ = client_for(cfg, start=True)
    svc = client.app.state.services
    monkeypatch.setattr(svc.bundles, "start", lambda: None)
    bid = payload["bundle"]["bundle_id"]
    with client:
        raw = raw_manifest(payload)
        assert client.put(uri + "/manifest", content=raw, headers=AUTH).status_code == 201
        assert client.post(uri + "/commit", headers=AUTH, json={
            "manifest_sha256": hashlib.sha256(raw).hexdigest()}).status_code == 200
        live = replace(cfg, notify_mode="live", notify_allowed_origins=("own_capture",),
                       report6_live_bundle_ids=(bid,),
                       discord_webhook_url="https://discord.com/api/webhooks/123/TEST_ONLY")
        with svc.engine.begin() as conn:
            promote_approved(conn, (bid,))
        sink = SimpleNamespace(send=lambda _: DeliveryResult(error="timeout"))
        worker = OutboxWorker(svc.engine, live, sender=sink)
        assert worker.run_once() == 1 and worker.run_once() == 0
        with svc.engine.connect() as conn:
            row = conn.execute(select(db.bundle_notifications)).one()
            assert (row.status, row.last_error, row.attempt_count) == (
                "failed", "delivery_unconfirmed", 1)


def test_bind_failure_aborts_before_start(make_config, tmp_path, monkeypatch):
    from contextlib import ExitStack

    cfg = report6_config(make_config, tmp_path)
    monkeypatch.setattr("server.serve_report6.verify_tailscale_ip", lambda _cfg: None)
    hosts = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def setsockopt(self, *_):
            return None

        def bind(self, address):
            hosts.append(address)
            if address[0] == cfg.tailscale_ip:
                raise OSError("not assigned")

        def listen(self, _):
            return None

        def setblocking(self, _):
            return None

    monkeypatch.setattr("server.serve_report6.socket.socket", lambda *_: Socket())
    with ExitStack() as stack, pytest.raises(ConfigError):
        bind_listeners(cfg, stack)
    assert hosts == [("127.0.0.1", cfg.listen_port), (cfg.tailscale_ip, cfg.listen_port)]
    monkeypatch.setattr("server.serve_report6._health", lambda host, _port: {
        "instance": host, "ready": True})
    with pytest.raises(ConfigError):
        verify_health(cfg, ready=True)


def test_legacy_report_db_migration_preserves_review(make_config, make_client):
    cfg = make_config()
    client = make_client(config=cfg)
    event = make_event(seed=501).event
    assert post_event(client, event).status_code == 201
    svc = client.app.state.services
    report = svc.reports.get_for_event(event["event_id"])
    assert client.post(f"/api/v1/reports/{report['report_id']}/review", headers=AUTH, json={
        "action": "approve", "reviewer": "migration", "note": "fixture", "revision": 1,
    }).status_code == 200
    raw = svc.engine.raw_connection()
    conn = raw.driver_connection
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""CREATE TABLE reports_old (report_id INTEGER PRIMARY KEY,
            event_id VARCHAR NOT NULL UNIQUE REFERENCES events(event_id), status VARCHAR NOT NULL,
            head_revision INTEGER NOT NULL, created_at VARCHAR NOT NULL, updated_at VARCHAR NOT NULL,
            last_error TEXT)""")
        conn.execute("""INSERT INTO reports_old SELECT report_id, event_id, status,
            head_revision, created_at, updated_at, last_error FROM reports""")
        conn.execute("DROP TABLE reports")
        conn.execute("ALTER TABLE reports_old RENAME TO reports")
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys=ON")
        raw.close()
    migrated = make_client(config=cfg)
    migrated_svc = migrated.app.state.services
    history = migrated_svc.reports.history(report["report_id"])
    assert history["status"] == "approved"
    assert history["event_id"] == event["event_id"]
    assert len(history["revisions"]) == len(history["review_actions"]) == 1
    with migrated_svc.engine.connect() as new_conn:
        assert not new_conn.exec_driver_sql("PRAGMA foreign_key_check").all()


def replay_fixture(media):
    payload, photo, sha = fixture_bundle()
    is_jpeg = media == "jpeg"
    bundle = payload["bundle"]
    bundle.update(
        schema_version="nova508.inspection_bundle.v1.1",
        capture_source="phone_dcim_replay", time_basis="video_pts_us",
        session_device_model="SM-S911N",
        replay_source={
            "media": f"phone_dcim_{media}",
            "original_path": "/sdcard/DCIM/Camera/IMG_01.jpg" if is_jpeg
                             else "/sdcard/DCIM/Camera/VID_01.mp4",
            "original_sha256": "a" * 64, "original_bytes": 12240,
            "captured_at": "2026:12:01 18:01:02" if is_jpeg else None,
            "device_model": "SM-S911N" if is_jpeg else None,
            "replayed_sha256": "b" * 64 if is_jpeg else "a" * 64,
            "transform": "exif_rotate+fit_long1280_even+2s_4fps_h264" if is_jpeg else "none",
        },
    )
    return payload, photo, sha


@pytest.mark.parametrize("media", ["mp4", "jpeg"])
def test_dcim_replay_receipt_and_report(make_config, tmp_path, monkeypatch, media):
    cfg = report6_config(make_config, tmp_path)
    client, _ = client_for(cfg, start=True)
    service = client.app.state.services.bundles
    monkeypatch.setattr(service, "start", lambda: None)
    payload, photo, sha = replay_fixture(media)
    uri, report_uri = bundle_paths(payload)
    raw = raw_manifest(payload)
    with client:
        manifest = client.put(uri + "/manifest", content=raw, headers=AUTH)
        assert manifest.status_code == 201, manifest.text
        assert manifest.json()["manifest_sha256"] == hashlib.sha256(raw).hexdigest()
        assert client.put(uri + "/manifest", content=raw, headers=AUTH).status_code == 200
        assert client.put(f"{uri}/frames/{sha}", content=photo,
                          headers={**AUTH, "content-type": "image/jpeg"}).status_code == 201
        commit = client.post(uri + "/commit", headers=AUTH, json={
            "manifest_sha256": manifest.json()["manifest_sha256"]})
        assert commit.status_code == 200, commit.text
        service.run_once()
        page = client.get(report_uri)
        assert page.status_code == 200
        assert "한 화면 최대 2개" in page.text and "분석 시각" in page.text
        assert "/sdcard/DCIM" not in page.text
        assert "미상 · 대조된 검수 항목 없음" in page.text
        assert "보류 · 대조된 검수 항목 없음" in page.text
        if media == "jpeg":
            assert "사진을 폰 앱에서 다시 분석" in page.text and "IMG_01.jpg" in page.text
            assert "사진 1장" in page.text and "2026:12:01 18:01:02" in page.text
            assert "누적 관측" not in page.text and "검출 프레임" not in page.text
            # Replay cannot multiply reports by assigning a second bundle ID in the same photo session.
            bundle = payload["bundle"]
            bundle["event_ids"].reverse()
            bundle["bundle_id"] = str(uuid5(
                BUNDLE_NAMESPACE, f"{bundle['session_id']}/{bundle['event_ids'][0]}"))
            another_uri, _ = bundle_paths(payload)
            assert client.put(another_uri + "/manifest", content=raw_manifest(payload),
                              headers=AUTH).status_code == 409
        else:
            assert "영상을 폰 앱에서 다시 분석" in page.text and "VID_01.mp4" in page.text
            assert "촬영 시각 기록 없음" in page.text
            assert "검출 프레임 2장" in page.text and "누적 관측 3회" in page.text
        log = cfg.notify_log_path.read_text()
        assert "기본 카메라 재분석" in log
        assert "IMG_01.jpg" not in log and "VID_01.mp4" not in log


@pytest.mark.parametrize(("target", "field", "value"), [
    ("replay_source", "original_path", "/sdcard/DCIM/../Download/shared.jpg"),
    ("replay_source", "device_model", "SM-S906N"),
    ("bundle", "replay_source", None),
    ("bundle", "time_basis", "camera_pts_us"),
    ("bundle", "schema_version", "nova508.inspection_bundle.v1"),
], ids=["outside-dcim", "device-mismatch", "missing-source", "wrong-time-basis", "legacy-schema"])
def test_invalid_dcim_manifest_is_not_staged(make_config, tmp_path, target, field, value):
    cfg = report6_config(make_config, tmp_path)
    payload, _, _ = replay_fixture("jpeg")
    bundle = payload["bundle"]
    if value is None:
        del bundle[field]
    else:
        (bundle if target == "bundle" else bundle[target])[field] = value
    uri, _ = bundle_paths(payload)
    client, _ = client_for(cfg, start=True)
    with client:
        assert client.put(uri + "/manifest", content=raw_manifest(payload),
                          headers=AUTH).status_code == 422
        assert client.get(uri + "/status", headers=AUTH).status_code == 404

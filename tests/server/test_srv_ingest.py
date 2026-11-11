"""수집 · 동기화 API — idempotency(201/200/409), fail-closed, 묶음, 원장, 조회."""

from __future__ import annotations

import copy
import json
import threading

import pytest
from sqlalchemy import func, select
from srv_helpers import AUTH, body, post_event

from server import db
from server.ingest import IngestService
from server.tools.synth_events import make_event


def _count(client, table) -> int:
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(table)).scalar_one()


def _event_row(client, event_id):
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        return conn.execute(select(db.events).where(db.events.c.event_id == event_id)).one()


def test_created_then_duplicate(client):
    ev = make_event(seed=10, policy="metadata", n_det=2).event
    r1 = post_event(client, ev)
    assert r1.status_code == 201, r1.text
    j1 = r1.json()
    assert j1["status"] == "created" and j1["event_id"] == ev["event_id"]
    assert j1["server_seq"] == 1 and len(j1["body_sha256"]) == 64

    r2 = post_event(client, ev)
    assert r2.status_code == 200
    assert r2.json()["status"] == "duplicate"
    assert r2.json()["body_sha256"] == j1["body_sha256"]
    assert _count(client, db.events) == 1
    assert _event_row(client, ev["event_id"]).attempt_count == 2


def test_delivery_only_change_is_duplicate(client):
    ev = make_event(seed=11, policy="metadata", n_det=1).event
    assert post_event(client, ev).status_code == 201
    again = copy.deepcopy(ev)
    again["delivery"] = {"attempt": 3, "sent_at": "2026-11-20T15:00:00+09:00"}
    r = post_event(client, again)
    assert r.status_code == 200 and r.json()["status"] == "duplicate"


def test_offset_variants_hash_equal(client):
    ev = make_event(seed=13, policy="metadata", n_det=1).event
    ev["capture"]["captured_at"] = "2026-11-20T14:00:00.250+09:00"
    assert post_event(client, ev).status_code == 201
    utc = copy.deepcopy(ev)
    utc["capture"]["captured_at"] = "2026-11-20T05:00:00.25Z"
    r = post_event(client, utc)
    assert r.status_code == 200 and r.json()["status"] == "duplicate"


def test_conflict_keeps_stored_and_records(client):
    ev = make_event(seed=14, policy="metadata", n_det=1).event
    first = post_event(client, ev).json()
    changed = copy.deepcopy(ev)
    changed["detections"][0]["score"] = round(ev["detections"][0]["score"] - 0.01, 6)
    r = post_event(client, changed)
    assert r.status_code == 409
    assert r.json()["status"] == "conflict"
    assert r.json()["error"]["code"] == "conflict"
    assert _event_row(client, ev["event_id"]).body_sha256 == first["body_sha256"]
    assert _count(client, db.sync_conflicts) == 1


@pytest.mark.parametrize("mutate,code", [
    (lambda ev: ev["model"].__setitem__("class_map_version", "no-such-map"), "unknown_class_map"),
    (lambda ev: ev["detections"][0].__setitem__("class_index", 99), "class_mismatch"),
    (lambda ev: ev["detections"][0].__setitem__(
        "category_id", ev["detections"][0]["category_id"] + 1), "class_mismatch"),
])
def test_context_validation_422(client, mutate, code):
    ev = copy.deepcopy(make_event(seed=15, policy="metadata", n_det=2).event)
    if ev["detections"][0]["class_index"] == 7:
        ev["detections"][0]["class_index"], ev["detections"][0]["category_id"] = 6, 9006
    mutate(ev)
    r = post_event(client, ev)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == code
    assert _count(client, db.events) == 0


def test_schema_error_422(client):
    ev = copy.deepcopy(make_event(seed=16, policy="metadata", n_det=1).event)
    ev["capture"]["captured_at"] = "2026-11-20T14:00:00"
    r = post_event(client, ev)
    assert r.status_code == 422 and r.json()["error"]["code"] == "schema"


def test_invalid_json_422(client):
    r = client.post("/api/v1/events", content=b"{not json", headers=AUTH)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_json"


def test_real_data_refused_without_approval(client):
    ev = copy.deepcopy(make_event(seed=17, policy="metadata", n_det=1).event)
    ev["data_origin"] = "aihub_71447"
    r = post_event(client, ev)
    assert r.status_code == 403 and r.json()["error"]["code"] == "real_data_not_approved"
    assert _count(client, db.events) == 0


def test_accepted_sites(make_client):
    c = make_client(accepted_sites=("silo-2",))
    ev = make_event(seed=18, policy="metadata", n_det=1, site_id="silo-1").event
    r = post_event(c, ev)
    assert r.status_code == 403 and r.json()["error"]["code"] == "site_not_accepted"
    ok = make_event(seed=18, index=1, policy="metadata", n_det=1, site_id="silo-2").event
    assert post_event(c, ok).status_code == 201


def test_token_rules(make_client):
    ev = make_event(seed=19, policy="metadata", n_det=1).event
    no_token = make_client(ingest_token=None)
    r = post_event(no_token, ev)
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_not_configured"
    c = make_client()
    r = c.post("/api/v1/events", content=body(ev))
    assert r.status_code == 401
    r = c.post("/api/v1/events", content=body(ev), headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_event_too_large_413(make_client):
    c = make_client(max_event_bytes=200)
    ev = make_event(seed=20, policy="metadata", n_det=1).event
    r = post_event(c, ev)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"


def test_event_and_report_pending_in_one_transaction(client, monkeypatch):
    """D1: 보고서 pending 행 삽입이 실패하면 이벤트 행도 남지 않는다."""
    ev = make_event(seed=21, policy="metadata", n_det=1).event
    import server.ingest as ingest_mod

    def boom(conn, event_id, now):
        raise RuntimeError("injected: report pending insert failed")

    monkeypatch.setattr(ingest_mod, "_insert_report_pending", boom)
    with pytest.raises(RuntimeError, match="injected"):
        post_event(client, ev)
    assert _count(client, db.events) == 0
    assert _count(client, db.reports) == 0


def test_created_event_has_pending_report_row(client):
    ev = make_event(seed=22, policy="metadata", n_det=1).event
    post_event(client, ev)
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        rows = conn.execute(select(db.reports)).all()
    assert len(rows) == 1 and rows[0].event_id == ev["event_id"]


def test_concurrent_duplicates_store_once(make_config):
    """같은 이벤트를 여러 스레드가 동시에 보내도 행은 1개, created 는 정확히 1번."""
    from server.app import build_services

    services = build_services(make_config())
    svc: IngestService = services.ingest
    raw = body(make_event(seed=23, policy="metadata", n_det=2).event)
    results = []
    lock = threading.Lock()

    def worker(i):
        out = svc.ingest_bytes(raw, request_id=f"req-{i}")
        with lock:
            results.append(out.status)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["created"] + ["duplicate"] * 7
    with services.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(db.events)).scalar_one() == 1
        assert conn.execute(select(db.events.c.attempt_count)).scalar_one() == 8


def test_batch_partial_success(client):
    evs = [make_event(seed=30, index=i, policy="metadata", n_det=1).event for i in range(3)]
    bad = copy.deepcopy(evs[0])
    bad["event_id"] = "not-a-uuid"
    assert post_event(client, evs[2]).status_code == 201
    payload = {"events": [evs[0], evs[1], bad, evs[2]]}
    r = client.post("/api/v1/sync/batch", content=json.dumps(payload).encode(), headers=AUTH)
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["status"] for x in res] == ["created", "created", "invalid", "duplicate"]
    assert [x["http_status"] for x in res] == [201, 201, 422, 200]
    assert [x["index"] for x in res] == [0, 1, 2, 3]
    assert _count(client, db.events) == 3


def test_batch_limits(make_client):
    c = make_client(max_batch_events=2)
    evs = [make_event(seed=31, index=i, policy="metadata", n_det=0).event for i in range(3)]
    r = c.post("/api/v1/sync/batch", content=json.dumps({"events": evs}).encode(), headers=AUTH)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_many_events"
    for envelope in ([], {"events": "x"}, {"other": []}):
        r = c.post("/api/v1/sync/batch", content=json.dumps(envelope).encode(), headers=AUTH)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_envelope"


def test_request_ledger_counts_every_request(client):
    """D2: 요청마다 원장 1행(거부 포함), 논리 payload 바이트 = 실제 본문 길이."""
    ev = make_event(seed=32, policy="metadata", n_det=1).event
    raw = body(ev)
    post_event(client, ev)
    post_event(client, ev)
    client.post("/api/v1/events", content=raw)  # 401
    batch = json.dumps({"events": [make_event(seed=33, index=i, policy="metadata",
                                               n_det=0).event for i in range(2)]}).encode()
    client.post("/api/v1/sync/batch", content=batch, headers={**AUTH, "X-Request-Id": "cli-7"})
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        reqs = conn.execute(select(db.ingest_requests).order_by(db.ingest_requests.c.seq)).all()
        items = conn.execute(select(db.ingest_items)).all()
    assert [r.http_status for r in reqs] == [201, 200, 401, 200]
    assert [r.logical_payload_bytes for r in reqs] == [len(raw), len(raw), 0, len(batch)]
    assert len({r.request_id for r in reqs}) == 4
    assert reqs[3].client_request_id == "cli-7"
    assert len(items) == 2 + 2  # 단건 2 + 묶음 2 (401 은 항목 없음)


def test_delivery_mode_recorded_and_not_hashed(client):
    """1024b: 실시간(셀룰러) 전송과 착륙 뒤 동기화를 원장에 남기고, 중복 판정에는 쓰지 않는다."""
    ev = copy.deepcopy(make_event(seed=35, policy="metadata", n_det=1).event)
    ev["delivery"]["mode"] = "realtime"
    assert post_event(client, ev).status_code == 201
    ev["delivery"] = {"attempt": 2, "sent_at": "2026-11-20T16:00:00.000+09:00",
                      "mode": "post_landing_sync"}
    assert post_event(client, ev).status_code == 200
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        modes = conn.execute(select(db.ingest_items.c.delivery_mode)
                             .order_by(db.ingest_items.c.request_id)).scalars().all()
    assert sorted(modes) == ["post_landing_sync", "realtime"]
    j = client.get(f"/api/v1/events/{ev['event_id']}").json()
    assert j["server"]["first_delivery"]["mode"] == "realtime"


def test_get_event_and_404(client):
    ev = make_event(seed=34, policy="metadata", n_det=2).event
    post_event(client, ev)
    r = client.get(f"/api/v1/events/{ev['event_id']}")
    assert r.status_code == 200
    j = r.json()
    assert j["event"]["event_id"] == ev["event_id"]
    assert j["server"]["attempt_count"] == 1
    assert j["server"]["report_status"] in ("pending", "draft")
    assert j["server"]["captured_tz_offset_min"] == 540
    r = client.get("/api/v1/events/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404


def test_list_filters_and_cursor(client):
    evs = []
    for i in range(5):
        evs.append(make_event(seed=40, index=i, policy="metadata", n_det=i % 3,
                              hold=(i == 4), site_id="silo-1" if i < 3 else "silo-2").event)
    for ev in evs:
        assert post_event(client, ev).status_code == 201
    r = client.get("/api/v1/events", params={"limit": 2})
    j = r.json()
    assert [x["server_seq"] for x in j["items"]] == [5, 4] and j["next_cursor"] == 4
    r = client.get("/api/v1/events", params={"limit": 2, "cursor": 4})
    assert [x["server_seq"] for x in r.json()["items"]] == [3, 2]
    r = client.get("/api/v1/events", params={"site_id": "silo-2"})
    assert {x["site_id"] for x in r.json()["items"]} == {"silo-2"}
    r = client.get("/api/v1/events", params={"hold": "true"})
    assert [x["event_id"] for x in r.json()["items"]] == [evs[4]["event_id"]]
    target = evs[1]["detections"][0]["class_index"]
    r = client.get("/api/v1/events", params={"class_index": target})
    assert evs[1]["event_id"] in {x["event_id"] for x in r.json()["items"]}
    item = next(x for x in r.json()["items"] if x["event_id"] == evs[1]["event_id"])
    assert item["class_counts"][str(target)] >= 1
    r = client.get("/api/v1/events", params={"limit": 0})
    assert r.status_code == 422


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def _asgi_call(app, method, path, headers, chunks):
    """Content-Length 없이 조각으로 본문을 보내는 ASGI 호출(측정 미들웨어 포함 전체 앱)."""
    import asyncio

    pending = list(chunks)
    sent = []

    async def receive():
        if pending:
            c = pending.pop(0)
            return {"type": "http.request", "body": c, "more_body": bool(pending)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(),
             "query_string": b"", "headers": headers, "scheme": "http",
             "server": ("testserver", 80), "client": ("127.0.0.1", 50000),
             "http_version": "1.1", "root_path": "", "asgi": {"version": "3.0"}}
    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


@pytest.mark.parametrize("method,path", [
    ("POST", "/api/v1/events"),
    ("POST", "/api/v1/sync/batch"),
    ("PUT", "/api/v1/blobs/" + "b" * 64),
])
def test_over_limit_stream_records_consumed_bytes(make_config, method, path):
    """1024d I3: 본문을 읽다가 상한을 넘겨 413 이면 원장에 읽은 바이트를 남긴다(0 아님)."""
    from server.app import create_app

    app = create_app(make_config(max_event_bytes=4, max_blob_bytes=4, max_batch_events=1))
    headers = [(b"authorization", AUTH["Authorization"].encode()),
               (b"x-nova508-data-origin", b"synthetic"), (b"content-type", b"image/png")]
    status = _asgi_call(app, method, path, headers, [b"ab", b"cdef"])
    assert status == 413
    with app.state.services.engine.connect() as conn:
        row = conn.execute(select(db.ingest_requests)).one()
        metric = conn.execute(select(db.request_metrics)).one()
    app.state.services.engine.dispose()
    assert row.logical_payload_bytes == 6
    assert metric.body_bytes_in == 6  # 미들웨어가 센 값과 같다


def test_declared_over_limit_rejected_before_read_records_zero(make_client):
    c = make_client(max_event_bytes=200)
    ev = make_event(seed=36, policy="metadata", n_det=1).event
    assert post_event(c, ev).status_code == 413  # TestClient 는 Content-Length 를 보낸다
    with c.app.state.services.engine.connect() as conn:
        row = conn.execute(select(db.ingest_requests)).one()
    assert row.logical_payload_bytes == 0  # 읽기 전에 거부 → 0 이 맞다


def test_batch_item_over_single_limit_is_413(client):
    """1024d I4: 묶음 항목도 단건 상한(256 KiB) 을 지킨다 — 넘는 항목만 413, 나머지는 처리."""
    big = copy.deepcopy(make_event(seed=37, policy="metadata", n_det=1).event)
    big["detections"] *= 3000
    big["postprocess"]["max_det"] = 3000
    assert len(body(big)) > 256 * 1024
    assert post_event(client, big).status_code == 413
    small = make_event(seed=37, index=1, policy="metadata", n_det=1).event
    r = client.post("/api/v1/sync/batch",
                    content=json.dumps({"events": [big, small]}).encode(), headers=AUTH)
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["http_status"] for x in res] == [413, 201]
    assert res[0]["status"] == "too_large" and res[0]["error"]["code"] == "too_large"
    assert res[0]["event_id"] == big["event_id"]
    assert _count(client, db.events) == 1


@pytest.mark.parametrize("path,value", [
    ("device_timings_ms", {"decode": None, "preprocess": None, "model": 1e30, "postprocess": None}),
    ("detections.0.category_id", 10**30),
    ("delivery.attempt", 10**30),
])
def test_huge_numbers_are_422_not_500(make_client, path, value):
    c = make_client()
    ev = copy.deepcopy(make_event(seed=38, policy="metadata", n_det=1).event)
    cur = ev
    keys = path.split(".")
    for k in keys[:-1]:
        cur = cur[int(k)] if k.isdigit() else cur[k]
    cur[int(keys[-1]) if keys[-1].isdigit() else keys[-1]] = value
    r = post_event(c, ev)
    assert r.status_code == 422 and r.json()["error"]["code"] == "schema"

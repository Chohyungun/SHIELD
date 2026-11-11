"""E06 측정 훅(D-4) — 요청 측정 · 서버 단계 시각 · 시각 API · 클라이언트 시각 · 세션 내보내기 · 재생 smoke.

지표 이름은 논리 payload 바이트(앱이 읽은 HTTP 요청 본문). wire 바이트가 아니다(검증 항목).
여기 결과는 합성 재생 smoke 이며 E06 결과가 아니다.
"""

from __future__ import annotations

import copy
import json

import pytest
from sqlalchemy import select
from srv_helpers import AUTH, body, post_event, put_blob

from server import db
from server.tools import replay
from server.tools.synth_events import make_event


def _metrics(client):
    with client.app.state.services.engine.connect() as conn:
        m = {r.request_id: r for r in conn.execute(select(db.request_metrics))}
        led = {r.request_id: r for r in conn.execute(select(db.ingest_requests))}
    return m, led


def test_middleware_bytes_match_ledger(client):
    se = make_event(seed=500, policy="full", n_det=1)
    for sha, (data, ctype) in se.blobs.items():
        put_blob(client, sha, data, content_type=ctype)
    r = post_event(client, se.event)
    batch = json.dumps({"events": [make_event(seed=501, index=i, policy="metadata",
                                              n_det=1).event for i in range(2)]}).encode()
    rb = client.post("/api/v1/sync/batch", content=batch, headers=AUTH)
    client.post("/api/v1/events", content=body(se.event))  # 401 도 측정
    m, led = _metrics(client)
    assert set(m) == set(led) and len(m) == 4
    for rid, row in m.items():
        assert row.body_bytes_in == led[rid].logical_payload_bytes or led[rid].http_status == 401
        assert row.header_bytes_in > 0 and row.status == led[rid].http_status
    by_route = {row.route: row for row in m.values() if row.status != 401}
    assert by_route["events"].body_bytes_out == len(r.content)
    assert by_route["sync/batch"].body_bytes_out == len(rb.content)
    assert by_route["sync/batch"].body_bytes_in == len(batch)


def test_stage_timings_ordered(client):
    post_event(client, make_event(seed=502, policy="metadata", n_det=1).event)
    m, _ = _metrics(client)
    (row,) = m.values()
    stages = [row.body_read_ms, row.validated_ms, row.committed_ms, row.report_ready_ms,
              row.notify_logged_ms, row.total_ms]
    assert all(s is not None and s >= 0 for s in stages)
    assert stages == sorted(stages)


def test_not_measured_paths(client):
    client.get("/")
    client.get("/api/v1/events")
    m, _ = _metrics(client)
    assert m == {}


def test_time_api(client):
    a = client.get("/api/v1/time").json()
    b = client.get("/api/v1/time").json()
    assert a["server_wall_utc"].endswith("Z") and b["server_monotonic_ns"] > a["server_monotonic_ns"]
    assert a["boot_id"] == b["boot_id"] and "시계" in a["note"]


def _timings(session="e06-s1", **extra):
    return {"session_id": session, "device_id": "dev-a", "clock": "phone_monotonic",
            "offset_estimate": {"offset_ms": -12.5, "rtt_ms": 30.0, "method": "time_api_rtt"},
            "records": [{"event_id": None, "stage": "capture", "t_ns": 1_000},
                        {"event_id": None, "stage": "ack_received", "t_ns": 9_000}], **extra}


def test_client_timings_upload_and_validation(client):
    r = client.post("/api/v1/measure/client-timings", json=_timings())
    assert r.status_code == 401
    r = client.post("/api/v1/measure/client-timings", headers=AUTH, json=_timings())
    assert r.status_code == 201 and r.json()["stored"] == 2
    bad = _timings()
    bad["clock"] = "wall"
    assert client.post("/api/v1/measure/client-timings", headers=AUTH,
                       json=bad).status_code == 422
    bad = _timings()
    bad["records"] = []
    assert client.post("/api/v1/measure/client-timings", headers=AUTH,
                       json=bad).status_code == 422


def _measured(seed, index, sid, policy="full", n_det=1):
    se = make_event(seed=seed, index=index, policy=policy, n_det=n_det,
                    measurement={"session_id": sid, "condition": policy, "repeat": 1})
    return se


def test_session_export_totals_and_hash(client):
    sid = "e06-full-r1"
    a = _measured(510, 0, sid)
    b = copy.deepcopy(_measured(510, 0, sid))
    b.event["event_id"] = "11111111-2222-4333-8444-555555555555"  # 같은 이미지를 쓰는 다른 이벤트
    sha, (data, ctype) = next(iter(a.blobs.items()))
    h = {"X-Nova508-Session": sid}
    put_blob(client, sha, data, content_type=ctype, headers=h)  # created
    put_blob(client, sha, data, content_type=ctype, headers=h)  # exists — 요청으로 한 번 더
    post_event(client, a.event)                                 # created
    post_event(client, a.event)                                 # duplicate(응답 유실 재전송)
    post_event(client, b.event)                                 # created(공유 blob)
    post_event(client, make_event(seed=511, policy="metadata", n_det=0).event)  # 다른 세션 없음
    client.post("/api/v1/measure/client-timings", headers=AUTH, json=_timings(sid))
    r = client.get(f"/api/v1/measure/sessions/{sid}")
    assert r.status_code == 200
    ex = r.json()
    assert ex["metric_name"] == "logical_payload_bytes"
    t = ex["totals"]
    reqs = ex["data"]["requests"]
    assert t["requests"] == 5 == len(reqs)
    ev_bytes = len(body(a.event))
    assert t["logical_payload_bytes_all"] == 2 * len(data) + 2 * ev_bytes + len(body(b.event))
    # 첫 성공: blob created 1 + 이벤트 created 2 (exists · duplicate 제외)
    assert t["logical_payload_bytes_first_success"] == len(data) + ev_bytes + len(body(b.event))
    assert t["events_created"] == 2 and t["duplicates"] == 1 and t["blobs_created"] == 1
    assert len(ex["data"]["client_timings"]) == 2
    assert len(ex["data"]["request_metrics"]) == 5
    again = client.get(f"/api/v1/measure/sessions/{sid}").json()
    assert again["content_sha256"] == ex["content_sha256"]
    assert client.get("/api/v1/measure/sessions/no-such").status_code == 404
    assert sid in client.get("/ops").text


def test_session_export_by_delivery_mode(client):
    sid = "e06-meta-r1"
    for i, mode in enumerate(["realtime", "post_landing_sync", "post_landing_sync"]):
        ev = _measured(520, i, sid, policy="metadata").event
        ev["delivery"]["mode"] = mode
        post_event(client, ev)
    t = client.get(f"/api/v1/measure/sessions/{sid}").json()["totals"]
    assert t["items_by_delivery_mode"] == {"post_landing_sync": 2, "realtime": 1}
    assert set(t["logical_payload_bytes_by_mode"]) == {"realtime", "post_landing_sync"}


# ---- 합성 재생 smoke -----------------------------------------------------------

@pytest.mark.parametrize("url", ["http://10.0.0.5:8000", "https://example.com", "http://0.0.0.0:8000"])
def test_replay_refuses_non_loopback(url):
    with pytest.raises(ValueError):
        replay.check_loopback(url)


def test_replay_accepts_loopback():
    for url in ("http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"):
        replay.check_loopback(url)


def test_replay_smoke_three_policies(make_config, make_client, tmp_path):
    """정책별 새 상태 디렉터리(§7 반복 공정성). 바이트 순서는 합성 이미지에서의 smoke 확인일 뿐이다."""
    out = {}
    for policy in ("full", "roi", "metadata"):
        c = make_client(config=make_config(state_dir=tmp_path / policy))
        res = replay.replay_session(c, token=AUTH["Authorization"].split()[1], policy=policy,
                                    n=6, seed=7, repeat=1)
        out[policy] = res
        assert res["label"].startswith("합성 재생 smoke")
        assert res["totals"]["events_created"] == 6
    n_blob = {p: out[p]["totals"]["requests"] - 6 for p in out}
    assert n_blob["metadata"] == 0 and n_blob["full"] == 6
    b = {p: out[p]["totals"]["logical_payload_bytes_all"] for p in out}
    assert b["metadata"] < b["roi"] < b["full"]
    # 같은 seed 의 세 조건은 같은 촬영(source_ref) 을 가리킨다
    assert out["full"]["source_refs"] == out["roi"]["source_refs"] == out["metadata"]["source_refs"]


def test_replay_session_ids_differ_per_condition(make_client):
    c = make_client()
    a = replay.replay_session(c, token=AUTH["Authorization"].split()[1], policy="metadata",
                              n=2, seed=7, repeat=1)
    b = replay.replay_session(c, token=AUTH["Authorization"].split()[1], policy="metadata",
                              n=2, seed=7, repeat=2)
    assert a["session_id"] != b["session_id"]
    assert b["totals"]["events_created"] == 2  # 다른 event_id 로 새로 저장

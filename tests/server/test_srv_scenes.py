"""데모 다섯 장면의 서버 쪽 통과 조건(구현 규약, 연구설계 §11 · 1024b 운용 전제).

합성 이벤트 · in-process 서버로만 확인한다. 폰 앱 · 실제 비행 · 실제 통신 단절의 시연이 아니다.
장면 ④ 의 폰 큐는 모바일 앱에 있어 여기서는 §8 계약대로 움직이는 시험용 대역(QueueSim) 을 쓴다.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from srv_helpers import AUTH, ORIGIN, body, post_event, put_blob

from server import db
from server.app import create_app
from server.tools.synth_events import SYNTH_MODEL, make_event


def _count(client, table, *where) -> int:
    q = select(func.count()).select_from(table)
    for w in where:
        q = q.where(w)
    with client.app.state.services.engine.connect() as conn:
        return conn.execute(q).scalar_one()


def test_scene1_normal_surface_recorded_without_alert(client):
    ev = make_event(seed=300, policy="full", n_det=0)
    assert post_event(client, ev.event).status_code == 201
    rep = client.get(f"/api/v1/events/{ev.event['event_id']}/report").json()
    assert rep["status"] == "draft"
    assert "검출 없음" in rep["revision"]["sections"]["observations"]
    assert "결함이 없다는 판정이 아니다" in rep["revision"]["sections"]["observations"]
    assert _count(client, db.notifications) == 0  # 알림 규칙(D-3) 전에도 · 뒤에도 정상은 0
    assert "검출 없음" in client.get("/").text


def test_scene2_clear_defect_links_location_type_and_report(client):
    se = make_event(seed=301, policy="full", n_det=2)
    post_event(client, se.event)
    for sha, (data, ctype) in se.blobs.items():
        put_blob(client, sha, data, content_type=ctype)
    eid = se.event["event_id"]
    page = client.get(f"/events/{eid}").text
    assert page.count('class="bbox"') == 2 and f"/events/{eid}/report" in page
    obs = client.get(f"/api/v1/events/{eid}/report").json()["revision"]["sections"]["observations"]
    for d in se.event["detections"]:
        assert f"합성결함{d['class_index']}" in obs
        assert repr(float(d["bbox_xywh"][0])) in obs


def test_scene3_blur_hold_then_retake_request(client):
    ev = make_event(seed=302, policy="roi", n_det=1, hold=True).event
    post_event(client, ev)
    rep = client.get(f"/api/v1/events/{ev['event_id']}/report").json()
    assert "판독 보류" in rep["revision"]["sections"]["observations"]
    assert rep["revision"]["sections"]["causes"].strip() == "- 판독 보류 — 재촬영 · 육안 확인 뒤 작성"
    r = client.post(f"/events/{ev['event_id']}/report/review", headers=ORIGIN,
                    data={"action": "retake", "reviewer": "검토자C", "note": "흐림 — 재촬영",
                          "revision": "1"},
                    follow_redirects=False)
    assert r.status_code == 303
    assert client.get(f"/api/v1/events/{ev['event_id']}/report").json()["status"] == \
        "retake_requested"
    assert client.get("/", params={"hold": "true"}).text.count('class="event-row"') == 1


# ---- 장면 ④: 비행 중 통신 단절(1024b 기본 전제) → 재접속 · 착륙 뒤 동기화 -----------------

@dataclass
class QueueSim:
    """§8 계약대로 움직이는 시험용 폰 큐 대역(모바일 구현이 아니다).
    본문 바이트를 그대로 저장하고 delivery 블록만 바꿔 다시 보낸다."""
    pending: list[dict] = field(default_factory=list)
    dead: list[dict] = field(default_factory=list)
    sent: int = 0

    def enqueue(self, ev: dict) -> None:
        self.pending.append(copy.deepcopy(ev))

    def _stamp(self, ev: dict, mode: str) -> dict:
        ev["delivery"] = {"attempt": ev["delivery"]["attempt"] + (1 if self.sent else 0),
                          "sent_at": ev["delivery"]["sent_at"], "mode": mode}
        return ev

    def flush_one_by_one(self, client, mode: str) -> None:
        keep = []
        for ev in self.pending:
            r = client.post("/api/v1/events", content=body(self._stamp(ev, mode)), headers=AUTH)
            self.sent += 1
            if r.status_code in (200, 201):
                continue
            if r.status_code in (409, 422, 401, 403, 413, 415):
                self.dead.append(ev)
            else:  # 429 · 5xx · 연결 실패 → 다시 시도
                keep.append(ev)
        self.pending = keep

    def flush_batch(self, client, mode: str, lose_ack: bool = False) -> None:
        events = [self._stamp(ev, mode) for ev in self.pending]
        payload = json.dumps({"events": events}, ensure_ascii=False).encode()
        r = client.post("/api/v1/sync/batch", content=payload, headers=AUTH)
        self.sent += 1
        if lose_ack:  # 서버는 처리했지만 응답이 폰에 닿지 않았다 → 큐는 그대로
            return
        assert r.status_code == 200
        keep = []
        for ev, res in zip(events, r.json()["results"], strict=True):
            if res["http_status"] in (200, 201):
                continue
            (self.dead if res["http_status"] in (409, 422, 403) else keep).append(ev)
        self.pending = keep


def _notif_set(client) -> list[tuple[str, str, str]]:
    with client.app.state.services.engine.connect() as conn:
        rows = conn.execute(select(db.notifications.c.event_id, db.notifications.c.rule_id,
                                   db.notifications.c.status)
                            .order_by(db.notifications.c.notif_id)).all()
    return [tuple(r) for r in rows]


def test_scene4_comms_outage_then_sync_exactly_once_rows(make_config, tmp_path):
    cfg = make_config()
    with TestClient(create_app(cfg), raise_server_exceptions=False) as c:
        svc = c.app.state.services
        q = QueueSim()
        # (1) 비행 중: 통신 없음 — 폰은 추론 · 저장만 한다(요청 0)
        flight = [make_event(seed=310, index=i, policy="metadata", n_det=i % 3,
                             hold=(i % 7 == 6)).event for i in range(20)]
        for ev in flight[:5]:
            q.enqueue(ev)
        assert _count(c, db.ingest_requests) == 0

        # (2) 셀룰러가 잠깐 붙음: 첫 시도는 서버 오류(주입) → 다시 보내 성공
        real_store = svc.ingest.store
        failed_once: set[str] = set()

        def flaky_store(ev, *, request_id):
            if ev.event_id not in failed_once:
                failed_once.add(ev.event_id)
                raise OperationalError("INSERT", {}, Exception("injected: server error"))
            return real_store(ev, request_id=request_id)

        svc.ingest.store = flaky_store
        q.flush_one_by_one(c, "realtime")
        assert len(q.pending) == 5 and _count(c, db.events) == 0  # 5xx → 큐에 남음
        q.flush_one_by_one(c, "realtime")
        assert q.pending == [] and _count(c, db.events) == 5
        svc.ingest.store = real_store

        # (3) 다시 끊김 → 나머지 15건은 착륙 뒤 묶음 동기화. 첫 묶음 응답이 유실돼 한 번 더 보낸다
        for ev in flight[5:]:
            q.enqueue(ev)
        q.flush_batch(c, "post_landing_sync", lose_ack=True)
        q.flush_batch(c, "post_landing_sync")
        assert q.pending == [] and q.dead == []

        # 행은 이벤트마다 한 번: 저장 20 · 보고서 20(모두 초안) · 판 20
        assert _count(c, db.events) == 20
        assert _count(c, db.reports) == 20
        assert _count(c, db.reports, db.reports.c.status == "draft") == 20
        assert _count(c, db.report_revisions) == 20
        assert _count(c, db.sync_conflicts) == 0
        # 알림 행(D-3): 같은 20건을 새 서버에 같은 순서로 한 번씩만 보낸 결과와 같아야 한다
        # (재시도 · 응답 유실 재전송이 알림 행을 늘리지 않는다 — DB 행 기준, 외부 전달 보장 아님)
        got = _notif_set(c)
        assert got and len({(e, r) for e, r, _ in got}) == len(got)
        lines = [json.loads(x) for x in cfg.notify_log_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == sum(1 for _, _, s in got if s == "logged")
        assert len({x["notif_id"] for x in lines}) == len(lines)
        with svc.engine.connect() as conn:
            attempts = conn.execute(select(db.events.c.event_id, db.events.c.attempt_count)
                                    ).all()
            modes = conn.execute(select(db.ingest_items.c.delivery_mode,
                                        func.count()).group_by(db.ingest_items.c.delivery_mode)
                                 ).all()
            reqs = conn.execute(select(func.count()).select_from(db.ingest_requests)
                                ).scalar_one()
        by_id = dict(attempts)
        assert all(by_id[ev["event_id"]] == 1 for ev in flight[:5])  # 실패 시도는 행을 안 만든다
        assert all(by_id[ev["event_id"]] == 2 for ev in flight[5:])  # 응답 유실 → 중복 1회
        # 항목 행은 처리까지 간 시도만(500 시도는 요청 행만 남는다)
        assert dict(modes) == {"realtime": 5, "post_landing_sync": 30}
        assert reqs == 5 + 5 + 2  # 원장 = 요청 수(서버 오류 5 · 성공 5 · 묶음 2)
        assert _count(c, db.ingest_requests, db.ingest_requests.c.http_status == 500,
                      db.ingest_requests.c.result == "server_error") == 5

    once_cfg = make_config(state_dir=tmp_path / "once")
    with TestClient(create_app(once_cfg)) as once:
        for ev in flight:
            assert post_event(once, ev).status_code == 201
        assert _notif_set(once) == got


def test_scene4_conflicting_resend_goes_dead_letter(client):
    """폰이 같은 event_id 로 내용을 바꿔 보내면(구현 오류) 409 → dead-letter, 저장본은 그대로."""
    ev = make_event(seed=311, policy="metadata", n_det=1).event
    q = QueueSim()
    q.enqueue(ev)
    q.flush_one_by_one(client, "realtime")
    bad = copy.deepcopy(ev)
    bad["detections"][0]["score"] = 0.123
    q.enqueue(bad)
    q.flush_one_by_one(client, "post_landing_sync")
    assert len(q.dead) == 1 and _count(client, db.sync_conflicts) == 1
    assert "동기화 충돌" in client.get("/ops").text


# ---- 장면 ⑤: 검증된 FL 모델 갱신 ---------------------------------------------------

NEW_MODEL = {**SYNTH_MODEL, "model_version": "0.1.0-fedavg-r20", "artifact_sha256": "b" * 64}


def _register_deploy(client, m, who):
    client.post("/api/v1/models", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "class_map_version": m["class_map_version"]})
    r = client.put("/api/v1/models/current", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "set_by": who})
    assert r.status_code == 200


@pytest.mark.parametrize("n_before,n_after", [(3, 2)])
def test_scene5_model_update_before_after(client, n_before, n_after):
    _register_deploy(client, SYNTH_MODEL, "운영자")
    before = [make_event(seed=320, index=i, policy="metadata", n_det=1).event
              for i in range(n_before)]
    for ev in before:
        post_event(client, ev)
    _register_deploy(client, NEW_MODEL, "운영자(FL 검증 뒤)")
    after = []
    for i in range(n_after):
        ev = copy.deepcopy(make_event(seed=321, index=i, policy="metadata", n_det=1).event)
        ev["model"] = dict(NEW_MODEL)
        after.append(ev)
        post_event(client, ev)
    page = client.get("/").text
    assert "0.1.0-fedavg-r20" in page and page.count("이전 모델") >= n_before
    stale = client.get("/api/v1/events", params={"model_status": "stale"}).json()["items"]
    current = client.get("/api/v1/events", params={"model_status": "current"}).json()["items"]
    assert {x["event_id"] for x in stale} == {ev["event_id"] for ev in before}
    assert {x["event_id"] for x in current} == {ev["event_id"] for ev in after}
    detail = client.get(f"/events/{before[0]['event_id']}").text
    assert "이전 모델" in detail and "0.0.0-rand" in detail
    models = client.get("/models").text
    assert "운영자(FL 검증 뒤)" in models
    rep = client.get(f"/api/v1/events/{after[0]['event_id']}/report").json()
    assert "0.1.0-fedavg-r20" in rep["revision"]["header_md"]

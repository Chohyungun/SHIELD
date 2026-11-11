"""알림 outbox · 규칙 · 반복 억제 · dry-run 로그 · Discord payload (D-3, 구현 규약).

실전송은 없다(소켓 차단 fixture 아래). "한 번만" 은 DB 행 기준이며 외부 전달 보장이 아니다.
"""

from __future__ import annotations

import copy
import json

import pytest
from sqlalchemy import select
from srv_helpers import AUTH, post_event

from server import db
from server.notify import discord_payload as dp
from server.notify.live import LiveDiscordSender, LiveSendDisabled
from server.tools.synth_events import SYNTH_MODEL, make_event


def _ev(seed, index=0, *, minute=0, zone="B12-Z01", classes=(3,), hold=False, device=None,
        model=None):
    ev = copy.deepcopy(make_event(seed=seed, index=index, policy="metadata",
                                  n_det=len(classes), hold=hold).event)
    for d, ci in zip(ev["detections"], classes, strict=True):
        d["class_index"], d["category_id"] = ci, 9000 + ci
    ev["capture"]["zone_id"] = zone
    ev["capture"]["captured_at"] = f"2026-11-20T14:{minute:02d}:00.000+09:00"
    if device:
        ev["device"]["device_id"] = device
    if model:
        ev["model"] = dict(model)
    return ev


def _rows(client):
    with client.app.state.services.engine.connect() as conn:
        return conn.execute(select(db.notifications).order_by(db.notifications.c.notif_id)).all()


def _log_lines(client):
    path = client.app.state.services.config.state_dir / "notify" / "dryrun.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def test_normal_event_no_notification(client):
    post_event(client, _ev(400, classes=()))
    assert _rows(client) == [] and _log_lines(client) == []


def test_defect_logged_once_with_safe_payload(client):
    ev = _ev(401, classes=(3, 5))
    post_event(client, ev)
    rows = _rows(client)
    assert [(r.rule_id, r.status) for r in rows] == [("defect", "logged")]
    lines = _log_lines(client)
    assert len(lines) == 1 and lines[0]["notif_id"] == rows[0].notif_id
    assert lines[0]["mode"] == "dry_run" and lines[0]["provisional"] is True
    p = lines[0]["payload"]
    assert p["allowed_mentions"] == {"parse": []}
    assert p["embeds"][0]["url"].endswith(f"/events/{ev['event_id']}/report")
    assert "임시 기준" in p["content"] and "합성" in p["content"]
    text = json.dumps(p, ensure_ascii=False)
    for forbidden in ("bbox", "1210", ev["image"]["sha256"], "source_ref", "blobs"):
        assert forbidden not in text
    for d in ev["detections"]:
        assert json.dumps(d["bbox_xywh"]) not in text
    assert lines[0]["would_send_bytes"] == len(dp.encode(p))
    assert rows[0].payload_bytes == lines[0]["would_send_bytes"]
    # 중복 재전송: 규칙을 다시 돌리지 않는다
    again = copy.deepcopy(ev)
    again["delivery"]["attempt"] = 2
    assert post_event(client, again).status_code == 200
    assert len(_rows(client)) == 1 and len(_log_lines(client)) == 1


def test_repeat_suppression_window(client):
    post_event(client, _ev(402, 0, minute=0))
    post_event(client, _ev(402, 1, minute=3))            # 같은 구역 · 클래스, 창 안 → 억제
    post_event(client, _ev(402, 2, minute=5, classes=(6,)))  # 새 클래스 → 발송
    post_event(client, _ev(402, 3, minute=12))           # 창 밖 → 발송 + "억제 1건"
    rows = _rows(client)
    assert [r.status for r in rows] == ["logged", "suppressed", "logged", "logged"]
    last = json.loads(rows[3].payload_json)
    assert "억제 1건" in json.dumps(last, ensure_ascii=False)
    assert len(_log_lines(client)) == 3


def test_out_of_order_backlog_within_window_suppressed(client):
    post_event(client, _ev(403, 0, minute=10))
    post_event(client, _ev(403, 1, minute=4))  # 착륙 뒤 동기화로 늦게 온 더 이른 촬영
    assert [r.status for r in _rows(client)] == ["logged", "suppressed"]


def test_other_zone_not_suppressed(client):
    post_event(client, _ev(404, 0, minute=0, zone="B12-Z01"))
    post_event(client, _ev(404, 1, minute=1, zone="B12-Z02"))
    assert [r.status for r in _rows(client)] == ["logged", "logged"]


def test_window_zero_disables_suppression(make_client):
    c = make_client(notify_window_minutes=0)
    post_event(c, _ev(405, 0, minute=0))
    post_event(c, _ev(405, 1, minute=1))
    assert [r.status for r in _rows(c)] == ["logged", "logged"]


def test_hold_event_only_hold_rule(client):
    post_event(client, _ev(406, classes=(3,), hold=True))
    rows = _rows(client)
    assert [(r.rule_id, r.status) for r in rows] == [("hold", "logged")]
    assert "재촬영" in json.dumps(json.loads(rows[0].payload_json), ensure_ascii=False)


def _deploy(client, m):
    client.post("/api/v1/models", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "class_map_version": m["class_map_version"]})
    client.put("/api/v1/models/current", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "set_by": "운영자"})


def test_stale_model_once_per_device_and_model(client):
    new = {**SYNTH_MODEL, "model_version": "0.1.0", "artifact_sha256": "c" * 64}
    _deploy(client, new)
    post_event(client, _ev(407, 0, classes=(), device="dev-a"))   # 이전 모델(SYNTH_MODEL)
    post_event(client, _ev(407, 1, classes=(), device="dev-a"))   # 같은 기기 · 모델 → 추가 없음
    post_event(client, _ev(407, 2, classes=(), device="dev-b"))   # 다른 기기 → 1건
    post_event(client, _ev(407, 3, classes=(), device="dev-a", model=new))  # 현재 모델 → 없음
    rows = _rows(client)
    assert [r.rule_id for r in rows] == ["stale_model", "stale_model"]


def test_no_stale_rule_without_deployment(client):
    post_event(client, _ev(408, classes=()))
    assert _rows(client) == []


def test_sync_conflict_once_per_event(client):
    ev = _ev(409, classes=())
    post_event(client, ev)
    for score_zone in ("B99-Z01", "B99-Z02"):
        bad = copy.deepcopy(ev)
        bad["capture"]["zone_id"] = score_zone
        assert post_event(client, bad).status_code == 409
    rows = _rows(client)
    assert [(r.rule_id, r.event_id) for r in rows] == [("sync_conflict", ev["event_id"])]


def test_pending_outbox_drained_on_restart(make_config, make_client):
    cfg = make_config()
    c1 = make_client(config=cfg)

    class Crash(Exception):
        pass

    def crash():
        raise Crash()

    c1.app.state.services.ingest.after_commit = crash
    with pytest.raises(Crash):
        post_event(c1, _ev(410))
    assert [r.status for r in _rows(c1)] == ["pending"] and _log_lines(c1) == []
    c2 = make_client(config=cfg)
    assert [r.status for r in _rows(c2)] == ["logged"] and len(_log_lines(c2)) == 1


def test_payload_limits_and_clipping():
    long = "가" * 3000
    assert len(dp.clip(long, 1024)) == 1024 and dp.clip(long, 1024).endswith("…")
    assert dp.clip("  짧음  ", 10) == "짧음"
    summary = {
        "event_id": "e" * 36, "server_seq": 1, "site_id": "s" * 64, "site_kind": "virtual",
        "zone_id": "z" * 64, "synthetic": True, "classes": [(long, 1, True)] * 30,
        "max_score": 0.9, "hold_reasons": [], "model_id": long, "model_version": long,
        "captured_at_utc": "2026-11-20T05:00:00.000000Z",
    }
    p = dp.build("defect", summary, public_base_url="http://127.0.0.1:8000", suppressed_before=0)
    emb = p["embeds"][0]
    assert len(p["content"]) <= dp.LIMITS["content"]
    assert len(emb["title"]) <= dp.LIMITS["title"]
    assert len(emb["fields"]) <= dp.LIMITS["fields"]
    assert all(len(f["value"]) <= dp.LIMITS["field_value"] for f in emb["fields"])
    assert dp.embed_chars(p) <= dp.LIMITS["embed_total"]


def test_live_sender_refuses():
    with pytest.raises(LiveSendDisabled):
        LiveDiscordSender().send({"content": "x"})


def test_ops_and_detail_show_notifications(client):
    ev = _ev(411)
    post_event(client, ev)
    assert "defect" in client.get("/ops").text
    assert "defect" in client.get(f"/events/{ev['event_id']}").text

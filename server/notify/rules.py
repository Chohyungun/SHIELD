"""알림 규칙 평가 — 수집 트랜잭션 안에서 outbox 행을 만든다(이벤트와 같은 트랜잭션).

규칙(기본값 provisional — 임계값 · 보류 구간 · 억제 창은 평가 계약 C5 가 정하면 바꾼다):
- defect: 판독 보류가 아니고 검출 ≥ 1(폰이 후처리 임계값을 이미 적용한 검출 전부)
- hold: 판독 보류(검출이 있어도 defect 대신 hold 만)
- stale_model: 이벤트 모델 ≠ 현재 배포 모델, (기기, 모델) 마다 1회
- sync_conflict: 409, 이벤트마다 1회
반복 억제: 키 (규칙, site, zone, category) — 창 안(|촬영 시각 차| < 창) 이면 suppressed. 창 기준은
폰 captured_at 이다. 같은 물리 결함의 식별이 아니라 휴리스틱이다. 억제 수는 다음 발송 메시지에 붙는다.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import Connection, insert, select, update
from sqlalchemy.exc import IntegrityError

from server import db
from server.classmap import ClassMapRegistry
from server.config import ServerConfig
from server.notify import discord_payload
from server.queries import current_deployment


def _t(iso_z: str) -> datetime:
    return datetime.strptime(iso_z, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)


class Notifier:
    def __init__(self, config: ServerConfig, class_maps: ClassMapRegistry):
        self.config = config
        self.class_maps = class_maps
        self.window = timedelta(minutes=config.notify_window_minutes)

    # ---- 억제 창 ---------------------------------------------------------------
    def _in_window(self, conn: Connection, key: str, t: datetime) -> tuple[bool, int]:
        row = conn.execute(select(db.alert_windows).where(db.alert_windows.c.key == key)).first()
        if row is None or self.window.total_seconds() == 0:
            return False, 0
        inside = abs(t - _t(row.window_start_utc)) < self.window
        return inside, (0 if inside else row.suppressed_count)

    @staticmethod
    def _open(conn: Connection, key: str, t_iso: str) -> None:
        aw = db.alert_windows
        if conn.execute(select(aw.c.key).where(aw.c.key == key)).first() is None:
            conn.execute(insert(aw).values(key=key, window_start_utc=t_iso, suppressed_count=0))
        else:
            conn.execute(update(aw).where(aw.c.key == key)
                         .values(window_start_utc=t_iso, suppressed_count=0))

    @staticmethod
    def _bump(conn: Connection, key: str) -> None:
        aw = db.alert_windows
        conn.execute(update(aw).where(aw.c.key == key)
                     .values(suppressed_count=aw.c.suppressed_count + 1))

    # ---- 행 만들기 ---------------------------------------------------------------
    def _insert(self, conn, *, event_id, rule_id, dedup_key, status, payload, now) -> None:
        conn.execute(insert(db.notifications).values(
            event_id=event_id, rule_id=rule_id, dedup_key=dedup_key, status=status,
            payload_json=json.dumps(payload, ensure_ascii=False) if payload else None,
            payload_bytes=len(discord_payload.encode(payload)) if payload else None,
            created_at=now, delivery_mode=self.config.effective_notify_mode))

    def _summary(self, ev, norm: dict, seq: int, classes) -> dict:
        return {
            "event_id": ev.event_id, "server_seq": seq, "site_id": ev.site.site_id,
            "site_kind": ev.site.kind, "zone_id": ev.capture.zone_id,
            "synthetic": ev.data_origin == "synthetic", "classes": classes,
            "n_det": len(norm["detections"]),
            "max_score": max((d["score"] for d in norm["detections"]), default=None),
            "hold_reasons": list(ev.hold.reasons), "model_id": ev.model.model_id,
            "model_version": ev.model.model_version,
            "captured_at_utc": norm["capture"]["captured_at"],
        }

    def _build(self, rule_id, summary, suppressed_before=0) -> dict:
        return discord_payload.build(rule_id, summary, public_base_url=self.config.public_base_url,
                                     suppressed_before=suppressed_before)

    def on_created(self, conn: Connection, ev, norm: dict, seq: int, now: str) -> None:
        site, zone = ev.site.site_id, ev.capture.zone_id
        t_iso = norm["capture"]["captured_at"]
        t = _t(t_iso)
        cmap = self.class_maps.get(ev.model.class_map_version)
        if ev.hold.flag:
            key = f"hold:{site}:{zone}"
            inside, carried = self._in_window(conn, key, t)
            if inside:
                self._bump(conn, key)
                self._insert(conn, event_id=ev.event_id, rule_id="hold", dedup_key=key,
                             status="suppressed", payload=None, now=now)
            else:
                self._insert(conn, event_id=ev.event_id, rule_id="hold", dedup_key=key,
                             status="pending", payload=self._build(
                                 "hold", self._summary(ev, norm, seq, []), carried), now=now)
                self._open(conn, key, t_iso)
        elif ev.detections:
            counts: dict[int, tuple[int, int]] = {}
            for d in ev.detections:
                ci, cat = d.class_index, d.category_id
                n = counts.get(cat, (ci, 0))[1]
                counts[cat] = (ci, n + 1)
            keys = {cat: f"defect:{site}:{zone}:{cat}" for cat in sorted(counts)}
            state = {cat: self._in_window(conn, k, t) for cat, k in keys.items()}
            new = [cat for cat, (inside, _) in state.items() if not inside]
            dedup = "|".join(keys.values())
            if new:
                carried = sum(state[cat][1] for cat in new)
                classes = [(cmap.name(counts[cat][0]) if cmap else str(cat), counts[cat][1],
                            cat in new) for cat in sorted(counts)]
                self._insert(conn, event_id=ev.event_id, rule_id="defect", dedup_key=dedup,
                             status="pending", payload=self._build(
                                 "defect", self._summary(ev, norm, seq, classes), carried),
                             now=now)
                for cat in sorted(counts):
                    if cat in new:
                        self._open(conn, keys[cat], t_iso)
                    else:
                        self._bump(conn, keys[cat])
            else:
                for k in keys.values():
                    self._bump(conn, k)
                self._insert(conn, event_id=ev.event_id, rule_id="defect", dedup_key=dedup,
                             status="suppressed", payload=None, now=now)
        current = current_deployment(conn)
        if current is not None:
            mine = (ev.model.model_id, ev.model.model_version, ev.model.artifact_sha256)
            if mine != (current["model_id"], current["model_version"],
                        current["artifact_sha256"]):
                key = f"stale_model:{ev.device.device_id}:{':'.join(mine)}"
                seen = conn.execute(select(db.notifications.c.notif_id)
                                    .where(db.notifications.c.dedup_key == key)).first()
                if seen is None:
                    self._insert(conn, event_id=ev.event_id, rule_id="stale_model",
                                 dedup_key=key, status="pending", payload=self._build(
                                     "stale_model", self._summary(ev, norm, seq, [])), now=now)

    def on_conflict(self, conn: Connection, ev, norm: dict, seq: int, now: str) -> None:
        payload = self._build("sync_conflict", self._summary(ev, norm, seq, []))
        try:
            with conn.begin_nested():
                self._insert(conn, event_id=ev.event_id, rule_id="sync_conflict",
                             dedup_key=f"sync_conflict:{ev.event_id}", status="pending",
                             payload=payload, now=now)
        except IntegrityError:
            pass  # 같은 이벤트의 충돌 알림은 한 번만

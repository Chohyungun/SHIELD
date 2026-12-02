"""DB에 남은 알림을 읽어 Discord로 보내고 전달 결과를 기록한다.

HTTP 요청 동안 DB 잠금을 잡지 않는다. 작업 중단과 재시도는 임대 만료
시각과 다음 시도 시각으로 처리한다.
"""

from __future__ import annotations

import json
import logging
import random
import threading
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

from sqlalchemy import func, insert, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from server import db
from server.classmap import ClassMapRegistry
from server.config import LIVE_ORIGINS, ServerConfig
from server.notify.bundles import bundle_summary, load_committed_bundle
from server.notify.discord_payload import clip, own_camera
from server.notify.live import DeliveryResult, DiscordSender, LiveDiscordSender, safe_payload
from server.notify.reports import report_summary

TABLES = (db.notifications, db.report_notifications)


def iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class OutboxWorker:
    def __init__(self, engine, config: ServerConfig, sender: DiscordSender | None = None,
                 *, clock=None, jitter=None):
        self.engine, self.config = engine, config
        self.sender = sender or LiveDiscordSender(config)
        self.class_maps = (ClassMapRegistry.from_paths(config.class_map_paths)
                           if "own_capture" in config.notify_allowed_origins and config.real_data_allowed else None)
        self.clock = clock or (lambda: datetime.now(UTC))
        self.jitter = jitter or (lambda: random.uniform(0, 1))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self.last_error = None

    def drain(self) -> int:
        """수집 요청에서는 깨우기만 한다. HTTP를 수집 응답 경로에 넣지 않는다."""
        self._wake.set()
        return 0

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="notify-outbox", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self.run_once()
                self.last_error = None
            except (SQLAlchemyError, OSError):
                self.last_error = "storage_failure"
                # 원문 예외·traceback에는 URL이 포함될 수 있다. 고정 문구만 기록한다.
                logging.getLogger(__name__).error("알림 저장소 오류: 임대 만료 뒤 재개")
            self._wake.wait(1)

    def _claim(self, table, now):
        n = table.c
        with self.engine.begin() as conn:
            cooldown = conn.execute(select(db.meta.c.value).where(
                db.meta.c.key == "discord_retry_until")).scalar_one_or_none()
            if cooldown and cooldown > iso(now):
                return None
            candidates = select(table).where(
                n.delivery_mode == "live", n.status.in_(("pending", "retry")),
                or_(n.next_attempt_at.is_(None), n.next_attempt_at <= iso(now)),
                or_(n.lease_until.is_(None), n.lease_until <= iso(now)))
            if table is db.bundle_notifications:
                approved = n.bundle_id.in_(self.config.report6_live_bundle_ids)
                # 응답을 기록하기 전에 프로세스가 종료돼도 Discord에는 전달됐을 수 있다.
                conn.execute(update(table).where(
                    approved, n.delivery_mode == "live", n.status.in_(("pending", "retry")),
                    n.lease_until <= iso(now),
                ).values(status="failed", last_error="delivery_unconfirmed", lease_until=None,
                         next_attempt_at=None))
                candidates = candidates.where(approved)
            row = conn.execute(candidates.order_by(n.notif_id).limit(1)).mappings().first()
            if row is None:
                return None
            lease = iso(now + timedelta(seconds=30))
            conn.execute(update(table).where(n.notif_id == row["notif_id"]).values(
                lease_until=lease, last_attempt_at=iso(now),
                attempt_count=n.attempt_count + 1))
            return {**row, "lease_until": lease, "attempt_count": row["attempt_count"] + 1}

    def _deliver(self, table, row) -> DeliveryResult:
        if table is db.bundle_notifications:
            return self._deliver_bundle(row)
        with self.engine.connect() as conn:
            e = db.events.c
            event = conn.execute(select(e.data_origin, e.event_id, e.server_seq, e.captured_at_utc,
                                        e.n_det, e.hold_flag, e.max_score, e.source, e.policy, e.class_map_version).where(
                e.event_id == row["event_id"])).one_or_none()
        if (event is None or event.data_origin not in LIVE_ORIGINS
                or event.data_origin not in self.config.notify_allowed_origins
                or (event.data_origin == "own_capture" and not self.config.real_data_allowed)):
            return DeliveryResult(error="origin_blocked")
        if (event.data_origin == "own_capture" and self.config.own_camera_live
                and (event.source not in {"phone_camera_handheld", "phone_camera_airborne"}
                     or event.policy != "metadata")):
            return DeliveryResult(error="origin_blocked")
        if self.config.own_camera_live and (
            (table is db.report_notifications and row["report_status"] != "approved")
            or (table is db.notifications and row["rule_id"] not in {"defect", "hold"})
        ):
            return DeliveryResult(error="outside_camera_scope")
        try:
            if event.data_origin == "own_capture" and table is db.notifications:
                counts = []
                cmap = self.class_maps.get(event.class_map_version) if self.class_maps else None
                if cmap and row["rule_id"] == "defect":
                    d = db.detections.c
                    with self.engine.connect() as conn:
                        grouped = conn.execute(select(d.class_index, func.count()).where(d.event_id == event.event_id)
                                               .group_by(d.class_index).order_by(d.class_index))
                        counts = [(cmap.name(index), count) for index, count in grouped]
                payload = own_camera(row["rule_id"], event, counts, self.config.public_base_url)
            elif event.data_origin == "own_capture":
                payload = report_summary(event, row["report_id"], row["revision"], row["report_status"],
                                         row["review_action_id"], row["created_at"], self.config.public_base_url)
            else:
                payload = json.loads(row["payload_json"])
            # 기동 주소가 바뀌어도 새 내부 주소를 사용한다. 본문·자유 서술은 추가하지 않는다.
            for embed in payload.get("embeds", []):
                path = urlsplit(embed.get("url", "")).path
                embed["url"] = self.config.public_base_url.rstrip("/") + path
                if table is db.report_notifications:
                    for field in embed.get("fields", []):
                        if field["name"] == "검토 이력":
                            field["value"] = (f"<{self.config.public_base_url.rstrip('/')}/reports/"
                                              f"{row['report_id']}/history>")
            prefix = "event" if table is db.notifications else "report"
            identity = f"[{prefix}:{row['notif_id']}] "
            payload["content"] = identity + clip(payload.get("content", ""), 2000 - len(identity))
            return self.sender.send(payload)
        except (ValueError, TypeError, KeyError):
            return DeliveryResult(error="unsafe_payload")

    def _deliver_bundle(self, row) -> DeliveryResult:
        cfg = self.config
        bundle_id, rule = row["bundle_id"], row["rule_id"]
        if (not cfg.report6_enabled or not cfg.own_camera_live or not cfg.real_data_allowed
                or bundle_id not in cfg.report6_live_bundle_ids):
            return DeliveryResult(error="origin_blocked")
        with self.engine.connect() as conn:
            manifest = load_committed_bundle(conn, bundle_id)
            if not manifest:
                return DeliveryResult(error="origin_blocked")
            bundle = manifest["bundle"]
            if (bundle["bundle_id"] != bundle_id or bundle["data_origin"] != "own_capture"
                    or bundle["capture_source"] != "phone_camera_handheld"):
                return DeliveryResult(error="origin_blocked")
            if rule == "approved":
                a, r = db.review_actions, db.reports
                verified = conn.execute(select(a.c.id).join(r, r.c.report_id == a.c.report_id)
                                        .where(r.c.bundle_id == bundle_id,
                                               a.c.id == row["review_action_id"],
                                               a.c.to_status == "approved")).first()
                if verified is None:
                    return DeliveryResult(error="outside_camera_scope")
            elif rule not in {"defect", "hold"}:
                return DeliveryResult(error="outside_camera_scope")
        try:
            payload = bundle_summary(bundle, rule, row["created_at"], cfg.public_base_url)
            return (self.sender.send(payload) if safe_payload(payload, cfg.public_base_url)
                    else DeliveryResult(error="unsafe_payload"))
        except (ValueError, TypeError, KeyError):
            return DeliveryResult(error="unsafe_payload")

    def _finish(self, table, row, result, now):
        code = result.status_code
        values = {"last_status_code": code, "last_error": None, "lease_until": None,
                  "next_attempt_at": None}
        retry = (code == 429 or (code is not None and 500 <= code < 600)
                 or result.error in ("timeout", "connection"))
        if result.error in {"origin_blocked", "outside_camera_scope"}:
            values.update(status="blocked", last_error=result.error)
        elif result.error is None and code is not None and 200 <= code < 300:
            values.update(status="sent", sent_at=iso(now))
        elif table is db.bundle_notifications and retry and code != 429:
            values.update(status="failed", last_error="delivery_unconfirmed")
        elif retry:
            backoff = min(5 * (2 ** min(row["attempt_count"] - 1, 6)), 300) + self.jitter()
            delay = result.retry_after if code == 429 and result.retry_after is not None else backoff
            try:
                next_time = now + timedelta(seconds=max(1, delay))
            except OverflowError:
                # 표현 범위를 넘는 Retry-After도 조기 재시도로 바꾸지 않는다.
                next_time = datetime.max.replace(tzinfo=UTC)
            values.update(status="retry", next_attempt_at=iso(next_time),
                          last_error="rate_limit" if code == 429 else "temporary_failure")
        else:
            values.update(status="failed", last_error=("unsafe_payload" if result.error else
                                                       "http_permanent"))
        with self.engine.begin() as conn:
            updated = conn.execute(update(table).where(
                table.c.notif_id == row["notif_id"], table.c.lease_until == row["lease_until"]
            ).values(**values)).rowcount
            if updated and code == 429:
                key = "discord_retry_until"
                old = conn.execute(select(db.meta.c.value).where(db.meta.c.key == key)
                                   ).scalar_one_or_none()
                until = max(old or "", values["next_attempt_at"])
                if old is None:
                    conn.execute(insert(db.meta).values(key=key, value=until))
                else:
                    conn.execute(update(db.meta).where(db.meta.c.key == key).values(value=until))

    def run_once(self) -> int:
        if self.config.effective_notify_mode != "live":
            return 0
        done = 0
        for table in (db.bundle_notifications,) if self.config.report6_enabled else TABLES:
            # 한 번에 처리하는 수를 제한해 종료 요청을 확인한다.
            for _ in range(50):
                if self._stop.is_set():
                    return done
                row = self._claim(table, self.clock())
                if row is None:
                    break
                result = self._deliver(table, row)
                self._finish(table, row, result, self.clock())
                done += 1
        return done


def resume_failed(engine, *, report: bool, notif_id: int) -> bool:
    """운영자가 설정을 바로잡은 뒤 명시적으로 재개한다. 출처 차단은 해제하지 않는다."""
    table = db.report_notifications if report else db.notifications
    with engine.begin() as conn:
        return bool(conn.execute(update(table).where(
            table.c.notif_id == notif_id, table.c.status == "failed",
            table.c.delivery_mode == "live").values(
                status="pending", next_attempt_at=None, lease_until=None)).rowcount)

"""영속 outbox 소비자. HTTP 중 DB 잠금을 잡지 않고 임대와 다음 시도 시각으로 복구한다."""

from __future__ import annotations

import json
import logging
import random
import threading
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

from sqlalchemy import insert, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from server import db
from server.config import ServerConfig
from server.notify.discord_payload import clip
from server.notify.live import DeliveryResult, DiscordSender, LiveDiscordSender

TABLES = (db.notifications, db.report_notifications)


def iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class OutboxWorker:
    def __init__(self, engine, config: ServerConfig, sender: DiscordSender | None = None,
                 *, clock=None, jitter=None):
        self.engine, self.config = engine, config
        self.sender = sender or LiveDiscordSender(config)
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
            row = conn.execute(select(table).where(
                n.delivery_mode == "live", n.status.in_(("pending", "retry")),
                or_(n.next_attempt_at.is_(None), n.next_attempt_at <= iso(now)),
                or_(n.lease_until.is_(None), n.lease_until <= iso(now)))
                .order_by(n.notif_id).limit(1)).mappings().first()
            if row is None:
                return None
            lease = iso(now + timedelta(seconds=30))
            conn.execute(update(table).where(n.notif_id == row["notif_id"]).values(
                lease_until=lease, last_attempt_at=iso(now),
                attempt_count=n.attempt_count + 1))
            return {**row, "lease_until": lease, "attempt_count": row["attempt_count"] + 1}

    def _deliver(self, table, row) -> DeliveryResult:
        with self.engine.connect() as conn:
            origin = conn.execute(select(db.events.c.data_origin).where(
                db.events.c.event_id == row["event_id"])).scalar_one_or_none()
        if origin != "synthetic" or origin not in self.config.notify_allowed_origins:
            return DeliveryResult(error="origin_blocked")
        try:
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

    def _finish(self, table, row, result, now):
        code = result.status_code
        values = {"last_status_code": code, "last_error": None, "lease_until": None,
                  "next_attempt_at": None}
        retry = (code == 429 or (code is not None and 500 <= code < 600)
                 or result.error in ("timeout", "connection"))
        if result.error == "origin_blocked":
            values.update(status="blocked", last_error="origin_blocked")
        elif result.error is None and code is not None and 200 <= code < 300:
            values.update(status="sent", sent_at=iso(now))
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
        for table in TABLES:
            # 매 회차 상한으로 종료 요청을 굶기지 않는다.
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

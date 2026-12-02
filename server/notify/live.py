"""Webhook 어댑터. URL/응답 본문/예외 문자열은 기록하지 않는다. 재시도는 worker 책임."""

from __future__ import annotations

import http.client
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol
from urllib.parse import urlsplit

from server.config import ServerConfig
from server.notify.discord_payload import LIMITS, embed_chars, encode

BUNDLE_REPORT_PATH = r"/bundles/[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}/report"


class LiveSendDisabled(RuntimeError):
    pass


@dataclass(frozen=True)
class DeliveryResult:
    status_code: int | None = None
    retry_after: float | None = None
    error: str | None = None


class DiscordSender(Protocol):
    def send(self, payload: dict) -> DeliveryResult: ...


class BotDiscordSender:
    def send(self, payload: dict) -> DeliveryResult:
        raise LiveSendDisabled("이 서버에는 Discord 봇 전송 구현이 없습니다. 전송이 필요하면 지원되는 웹훅 설정을 확인하세요.")


def retry_after_seconds(value: str | None, now: datetime | None = None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                return None
            seconds = (when - (now or datetime.now(UTC))).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def safe_payload(payload: dict, base_url: str) -> bool:
    """최종 경계: 파일/이미지 필드나 다른 외부 링크는 어댑터에 허용하지 않는다."""
    try:
        if set(payload) - {"content", "embeds", "allowed_mentions"}:
            return False
        if payload.get("allowed_mentions") != {"parse": []}:
            return False
        if len(payload.get("content", "")) > LIMITS["content"]:
            return False
        if len(payload.get("embeds", [])) != 1 or embed_chars(payload) > LIMITS["embed_total"]:
            return False
        e = payload["embeds"][0]
        if set(e) - {"title", "url", "fields", "timestamp", "footer"}:
            return False
        if len(e.get("title", "")) > LIMITS["title"]:
            return False
        parsed_base = base_url.rstrip("/")
        target = e.get("url", "")
        if not (target.startswith(parsed_base + "/events/")
                or target.startswith(parsed_base + "/")
                and re.fullmatch(BUNDLE_REPORT_PATH, target[len(parsed_base):])):
            return False
        if set(e.get("footer", {})) - {"text"}:
            return False
        fields = e.get("fields", [])
        if len(fields) > LIMITS["fields"]:
            return False
        valid_fields = all(not (set(f) - {"name", "value", "inline"})
                   and len(f["name"]) <= LIMITS["field_name"]
                   and len(f["value"]) <= LIMITS["field_value"] for f in fields)
        if not valid_fields:
            return False
        json_text = encode(payload).decode("utf-8")
        if "attachment://" in json_text.lower() or "data:" in json_text.lower():
            return False
        for url in re.findall(r'https?://[^\s<>"\\]+', json_text):
            if not url.startswith(base_url.rstrip("/") + "/"):
                return False
            path = url[len(base_url.rstrip("/")):]
            if not re.fullmatch(r"/(?:events/[A-Za-z0-9_-]+(?:/report)?|reports/[0-9]+/history)", path) \
                    and not re.fullmatch(BUNDLE_REPORT_PATH, path):
                return False
        return True
    except (KeyError, TypeError, AttributeError):
        return False


class LiveDiscordSender:
    def __init__(self, config: ServerConfig | None = None, *, connection_factory=None):
        self._config = config
        # stdlib 클라이언트는 URL 로그·환경 프록시·자동 리디렉션을 사용하지 않는다.
        self._connection_factory = connection_factory or http.client.HTTPSConnection

    def send(self, payload: dict) -> DeliveryResult:
        cfg = self._config
        if cfg is None or cfg.effective_notify_mode != "live":
            raise LiveSendDisabled("실전송 게이트가 닫혀 있다")
        if not safe_payload(payload, cfg.public_base_url):
            return DeliveryResult(error="unsafe_payload")
        conn = None
        try:
            target = urlsplit(cfg.discord_webhook_url)
            conn = self._connection_factory(target.hostname, timeout=10)
            conn.request("POST", target.path, body=encode(payload), headers={
                "Content-Type": "application/json", "User-Agent": "NOVA508-notify/1"})
            response = conn.getresponse()
            return DeliveryResult(status_code=response.status,
                                  retry_after=retry_after_seconds(response.getheader("Retry-After")))
            # 응답 본문에는 자격증명이 되비칠 수 있다. 읽거나 기록하지 않는다.
        except TimeoutError:
            return DeliveryResult(error="timeout")
        except (OSError, http.client.HTTPException):
            return DeliveryResult(error="connection")
        finally:
            if conn is not None:
                conn.close()

"""dry-run 싱크 — outbox 의 pending 행을 JSONL 로그에 쓰고 logged 로 바꾼다. 네트워크 0.

로그 한 줄을 쓴 뒤 · 행을 logged 로 바꾸기 전에 죽으면 다음 drain 에서 같은 notif_id 줄이 한 번 더
쓰일 수 있다(로그는 at-least-once). 읽는 쪽은 notif_id 로 중복을 걸러낸다.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import Engine, select, update

from server import db
from server.notify import discord_payload


class DryRunSink:
    def __init__(self, engine: Engine, log_path: Path):
        self.engine = engine
        self.log_path = log_path

    def drain(self) -> int:
        return self._drain_table(db.notifications) + self._drain_table(db.report_notifications)

    def _drain_table(self, n) -> int:
        with self.engine.connect() as conn:
            rows = conn.execute(select(n).where(n.c.status == "pending")
                                .where(n.c.delivery_mode == "dry_run")
                                .order_by(n.c.notif_id)).all()
        if not rows:
            return 0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        done = 0
        for r in rows:
            payload = json.loads(r.payload_json)
            logged_payload = copy.deepcopy(payload)
            for embed in logged_payload.get("embeds", []):
                if urlsplit(embed.get("url", "")).hostname not in ("127.0.0.1", "localhost", "::1"):
                    embed["url"] = "[내부 링크 비공개]"
                for field in embed.get("fields", []):
                    if field["name"] == "검토 이력":
                        field["value"] = "[내부 링크 비공개]"
            line = {
                "notif_id": r.notif_id, "rule_id": (r.rule_id if n is db.notifications
                                                    else "report_reviewed"),
                "event_id": r.event_id,
                "dedup_key": (r.dedup_key if n is db.notifications else str(r.review_action_id)),
                "kind": "event" if n is db.notifications else "report",
                "mode": "dry_run", "provisional": True,
                "would_send_bytes": len(discord_payload.encode(payload)),
                "payload": logged_payload, "created_at": r.created_at, "logged_at": db.utcnow_iso(),
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
            with self.engine.begin() as conn:
                conn.execute(update(n).where(n.c.notif_id == r.notif_id)
                             .where(n.c.status == "pending").values(status="logged"))
            done += 1
        return done

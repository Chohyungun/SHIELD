"""dry-run 알림을 로컬 JSONL 로그에 쓰고 DB 행을 logged로 바꾼다.

로그를 쓴 뒤 상태를 저장하기 전에 프로세스가 종료되면 같은 notif_id가
다시 기록될 수 있다. 로그를 읽을 때 notif_id로 중복을 거른다.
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
        return sum(self._drain_table(table) for table in (
            db.notifications, db.report_notifications, db.bundle_notifications))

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
            if n is db.bundle_notifications:
                reference = {"kind": "bundle", "bundle_id": r.bundle_id, "rule_id": r.rule_id,
                             "dedup_key": f"{r.bundle_id}:{r.rule_id}"}
            elif n is db.notifications:
                reference = {"kind": "event", "event_id": r.event_id, "rule_id": r.rule_id,
                             "dedup_key": r.dedup_key}
            else:
                reference = {"kind": "report", "event_id": r.event_id,
                             "rule_id": "report_reviewed", "dedup_key": str(r.review_action_id)}
            line = {
                "notif_id": r.notif_id, **reference,
                "mode": "dry_run", "provisional": True,
                "would_send_bytes": len(discord_payload.encode(payload)),
                "payload": logged_payload, "created_at": r.created_at, "logged_at": db.utcnow_iso(),
            }
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
            with self.engine.begin() as conn:
                conn.execute(update(n).where(n.c.notif_id == r.notif_id)
                             .where(n.c.status == "pending", n.c.delivery_mode == "dry_run")
                             .values(status="logged"))
            done += 1
        return done

"""Queue defect, hold, and approval summaries for committed inspection bundles.

The worker checks capture source and the approved bundle IDs before sending.
"""
from __future__ import annotations

import json

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert

from server import db
from server.notify.discord_payload import _field
from server.notify.live import safe_payload

NAMES = {"302": "스크래치", "303": "도막떨어짐"}


def bundle_summary(bundle, rule, now, base):
    title = {"defect": "결함 검출", "hold": "판독 보류", "approved": "보고서 승인"}[rule]
    counts = bundle["max_boxes_per_frame_by_class"]
    fields = [_field(name, f"한 화면 최대 {counts[category]}개")
              for category, name in NAMES.items()]
    replay = bundle.get("replay_source")
    if replay and replay["media"] == "phone_dcim_jpeg":
        fields.append(_field("사진", "1장"))
    else:
        fields.append(_field("검출 프레임", str(bundle["detection_frames"])))
    source = "기본 카메라 재분석" if replay else "직접 촬영"
    return {"content": f"[NOVA508 · {source}] {title}",
            "embeds": [{"title": title, "url": f"{base.rstrip('/')}/bundles/{bundle['bundle_id']}/report",
                        "fields": fields, "timestamp": now}],
            "allowed_mentions": {"parse": []}}


def queue_bundle(conn, config, bundle, rule, now, review_id=None):
    bundle_id = bundle["bundle_id"]
    table = db.bundle_notifications
    live = (config.effective_notify_mode == "live"
            and bundle_id in config.report6_live_bundle_ids)
    payload = bundle_summary(bundle, rule, now, config.public_base_url)
    if not safe_payload(payload, config.public_base_url):
        raise ValueError("묶음 알림 링크나 요약 형식이 유효하지 않다")
    conn.execute(insert(table).values(
        bundle_id=bundle_id, rule_id=rule, created_at=now, review_action_id=review_id,
        status="pending", delivery_mode="live" if live else "dry_run",
        payload_json=json.dumps(payload, ensure_ascii=False),
    ).on_conflict_do_nothing(index_elements=["bundle_id", "rule_id"]))


def load_committed_bundle(conn, bundle_id):
    body = conn.execute(select(db.bundles.c.body_json).where(
        db.bundles.c.bundle_id == bundle_id, db.bundles.c.committed_at.is_not(None)
    )).scalar_one_or_none()
    return json.loads(body) if body is not None else None


def promote_approved(conn, bundle_ids):
    table = db.bundle_notifications
    conn.execute(update(table).where(
        table.c.bundle_id.in_(bundle_ids), table.c.delivery_mode == "dry_run",
        table.c.status.in_(("pending", "logged")),
    ).values(delivery_mode="live", status="pending"))

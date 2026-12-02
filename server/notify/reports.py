"""검토 완료 시점의 숫자·결과만 요약한다. 본문/검토 메모/이미지는 읽지 않는다."""

from __future__ import annotations

import json

from sqlalchemy import insert, select

from server import db
from server.notify.discord_payload import _field

TITLES = {"approved": "보고서 승인(확정 판정)", "rejected": "보고서 반려",
          "retake_requested": "보고서 재촬영 요청"}
REVIEW_RESULTS = {"approved": "승인(확정 판정)", "rejected": "반려",
                 "retake_requested": "재촬영 요청"}


def enqueue_report(conn, config, rep, to_status: str, review_id: int, now: str) -> None:
    if to_status not in TITLES:
        return
    event = conn.execute(select(db.events).where(db.events.c.event_id == rep.event_id)).one()
    payload = report_summary(event, rep.report_id, rep.head_revision, to_status, review_id, now,
                             config.public_base_url)
    conn.execute(insert(db.report_notifications).values(
        review_action_id=review_id, event_id=rep.event_id, report_id=rep.report_id,
        revision=rep.head_revision, report_status=to_status, status="pending",
        delivery_mode=config.effective_notify_mode, payload_json=json.dumps(payload, ensure_ascii=False),
        created_at=now))



def report_summary(event, report_id, revision, to_status, review_id, now, base_url) -> dict:
    base = base_url.rstrip("/")
    title = TITLES[to_status]
    synthetic = event.data_origin == "synthetic"
    return {
        "content": f"[NOVA508{' · 합성' if synthetic else ''}] {title}",
        "embeds": [{
            "title": f"{title} · 보고서 {report_id} · 판 {revision}",
            "url": f"{base}/events/{event.event_id}/report",
            "timestamp": now,
            "fields": [_field("검토 ID", str(review_id)),
                       _field("판", str(revision)), _field("검토 결과", REVIEW_RESULTS[to_status]),
                       _field("검출 수", str(event.n_det)),
                       _field("판독 보류", "있음" if event.hold_flag else "없음"),
                       _field("자료", "합성 데이터(실제 검사 결과 아님)" if synthetic else "실데이터"),
                       _field("검토 이력", f"<{base}/reports/{report_id}/history>")],
            "footer": {"text": "검토 당시 결과입니다. 재개·수정 내역은 현재 보고서와 이력에서 확인해 주세요."},
        }],
        "allowed_mentions": {"parse": []},
    }

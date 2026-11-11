"""화면에는 전달 상태만 내보낸다. payload·URL·원문 오류는 조회하지 않는다."""

from sqlalchemy import select

from server import db

STATUS_KO = {"pending": "전송 대기", "retry": "재시도 대기", "sent": "전송 성공",
             "failed": "전송 실패 — 조치 필요", "blocked": "출처 차단 — 조치 필요",
             "logged": "dry-run 기록", "suppressed": "반복 억제"}
ERROR_KO = {"origin_blocked": "허용되지 않은 데이터 출처", "rate_limit": "전송 빈도 제한",
            "temporary_failure": "일시적 전송 오류", "http_permanent": "설정·권한 확인 필요",
            "unsafe_payload": "전송 내용 제한 위반"}


def listing(engine, event_id=None):
    result = []
    with engine.connect() as conn:
        for table, kind in ((db.notifications, "event"), (db.report_notifications, "report")):
            columns = [table.c[k] for k in (
                "notif_id", "event_id", "status", "delivery_mode", "attempt_count",
                "last_status_code", "last_attempt_at", "next_attempt_at", "sent_at",
                "last_error", "created_at")]
            columns.append(table.c.rule_id if kind == "event" else table.c.report_status)
            q = select(*columns).order_by(table.c.notif_id.desc()).limit(50)
            if event_id is not None:
                q = q.where(table.c.event_id == event_id)
            for row in conn.execute(q).mappings():
                item = dict(row)
                item.update(kind=kind, rule_id=(item.get("rule_id") or
                                              "보고서 " + item["report_status"]))
                item["status_text"] = STATUS_KO.get(item["status"], "확인 필요")
                item["error_text"] = ERROR_KO.get(item["last_error"], "—")
                result.append(item)
    return sorted(result, key=lambda r: (r["created_at"], r["kind"], r["notif_id"]),
                  reverse=True)[:50]

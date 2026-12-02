"""Discord webhook 메시지에서 이미지, 파일명, 원본 경로, 검출 좌표를 제외한다.

Discord 공식 문서(docs.discord.com/developers/resources/message, 2026-10-24 확인)에
따라 content는 2000자, embed title과 field name은 각각 256자, field value는
1024자로 제한한다. field는 최대 25개다. 한 메시지의 embed는 title, description,
field name과 value, footer, author를 합해 6000자까지 쓸 수 있다. 글자 수는 양끝
공백을 빼고 센다. allowed_mentions {"parse": []}로 @everyone, @here, 사용자,
역할 멘션을 모두 막는다.
"""

from __future__ import annotations

import json

LIMITS = {"content": 2000, "title": 256, "field_name": 256, "field_value": 1024, "fields": 25,
          "embed_total": 6000}
RULE_TITLE = {
    "defect": "결함 검출",
    "hold": "판독 보류 — 재촬영 필요",
    "stale_model": "이전 모델로 검사 중",
    "sync_conflict": "동기화 충돌 · 같은 이벤트의 내용이 다름",
}
HOLD_REASON = {
    "blur": "흐림", "occlusion": "가림", "low_light": "어두움",
    "low_confidence": "낮은 신뢰도", "stream_lost": "영상 수신 끊김", "other": "기타",
}
MAX_CLASS_LINES = 10


def clip(text: str, limit: int) -> str:
    s = str(text).strip()
    return s if len(s) <= limit else s[: limit - 1] + "…"


def encode(payload: dict) -> bytes:
    """보냈을 바이트(would_send_bytes) 를 재는 직렬화."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
                      ).encode("utf-8")


def embed_chars(payload: dict) -> int:
    n = 0
    for e in payload.get("embeds", []):
        n += len(e.get("title", "")) + len(e.get("description", ""))
        n += sum(len(f["name"]) + len(f["value"]) for f in e.get("fields", []))
        n += len(e.get("footer", {}).get("text", ""))
    return n


def _field(name: str, value: str) -> dict:
    return {"name": clip(name, LIMITS["field_name"]),
            "value": clip(value or "—", LIMITS["field_value"]), "inline": True}


def build(rule_id: str, s: dict, *, public_base_url: str, suppressed_before: int,
          provisional: bool = True) -> dict:
    """s: 이벤트 요약(event_id · server_seq · site · zone · synthetic · classes[(이름, 개수, 신규)] ·
    max_score · hold_reasons · model · captured_at_utc). 좌표 · 이미지 · 파일 정보는 받지 않는다."""
    site = s["site_id"] + (" (가상 사일로)" if s["site_kind"] == "virtual" else "")
    tags = ["NOVA508"]
    if s["synthetic"]:
        tags.append("합성")
    if provisional:
        tags.append("임시 기준")
    title = f"{RULE_TITLE[rule_id]} — 이벤트 #{s['server_seq']}"
    count = s.get("n_det", sum(c[1] for c in s["classes"]))
    location = f"{site} · {s['zone_id']} 구역"
    message = {
        "defect": f"{location}에서 결함 {count}건을 검출했습니다.",
        "hold": f"{location}은 판독 보류입니다. 재촬영이 필요합니다.",
        "stale_model": f"{location}에서 이전 모델로 검사하고 있습니다.",
        "sync_conflict": f"{location}에서 동기화 충돌이 발생했습니다. 같은 이벤트의 내용이 다릅니다.",
    }[rule_id]
    content = f"[{' · '.join(tags)}] {message}"
    fields = [_field("현장", site), _field("구역", s["zone_id"]),
              _field("검출 수", str(count))]
    if s["classes"]:
        lines = [f"{name} {n}건" + (" (신규 알림)" if new else "")
                 for name, n, new in s["classes"][:MAX_CLASS_LINES]]
        if len(s["classes"]) > MAX_CLASS_LINES:
            lines.append(f"외 {len(s['classes']) - MAX_CLASS_LINES}종")
        fields.append(_field("결함 종류", "\n".join(lines)))
    if s.get("max_score") is not None:
        fields.append(_field("최대 신뢰도", f"{s['max_score']:.3f}"))
    reasons = [HOLD_REASON.get(reason, reason) for reason in s["hold_reasons"]]
    fields.append(_field("판독", "보류: " + ", ".join(reasons) if reasons else "보류 없음"))
    fields.append(_field("모델", f"{s['model_id']} / {s['model_version']}"))
    fields.append(_field("자료", "합성 데이터(실제 검사 결과 아님)" if s["synthetic"] else "실데이터"))
    fields.append(_field("반복 알림", f"같은 구역·종류의 반복 알림 억제 {suppressed_before}건(직전 구간)"))
    embed = {
        "title": clip(title, LIMITS["title"]),
        "url": f"{public_base_url.rstrip('/')}/events/{s['event_id']}/report",
        "fields": fields[: LIMITS["fields"]],
        "timestamp": s["captured_at_utc"],
        "footer": {"text": "검출 결과이며 판정은 아닙니다. 보고서에서 검토해 주세요."},
    }
    while embed_chars({"embeds": [embed]}) > LIMITS["embed_total"] and embed["fields"]:
        embed["fields"].pop()
    return {"content": clip(content, LIMITS["content"]), "embeds": [embed],
            "allowed_mentions": {"parse": []}}


def own_camera(rule_id: str, event, counts, base_url: str) -> dict:
    """직접 촬영 요약에는 DB의 수치·고정 문구만 쓴다. 기기가 붙인 이름은 싣지 않는다."""
    title = RULE_TITLE[rule_id]
    fields = [_field("검출 수", str(event.n_det)),
              _field("판독 보류", "있음" if event.hold_flag else "없음")]
    if counts:
        fields.append(_field("결함 종류", "\n".join(f"{name} {n}건" for name, n in counts[:MAX_CLASS_LINES])))
    if event.max_score is not None:
        fields.append(_field("최대 신뢰도", f"{event.max_score:.3f}"))
    fields.append(_field("자료", "직접 촬영"))
    return {
        "content": f"[NOVA508 · 직접 촬영 · 임시 기준] {title}",
        "embeds": [{"title": f"{title} — 이벤트 #{event.server_seq}",
                    "url": f"{base_url.rstrip('/')}/events/{event.event_id}/report",
                    "fields": fields, "timestamp": event.captured_at_utc,
                    "footer": {"text": "검출 결과이며 판정은 아닙니다. 보고서에서 검토해 주세요."}}],
        "allowed_mentions": {"parse": []},
    }

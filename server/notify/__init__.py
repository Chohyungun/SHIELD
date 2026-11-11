"""알림 — outbox 규칙 평가 · 반복 억제 · dry-run 싱크 · Discord payload (구현 규약).

1단계는 dry-run 만이다. 실전송 코드는 없고(LiveDiscordSender 는 자리만), webhook URL 을 읽지 않는다.
"""

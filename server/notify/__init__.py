"""수집과 보고서 검토가 만든 outbox의 알림을 처리한다.

기본은 dry-run이다. 별도 실전송 설정과 허용 조건을 충족하면 Discord webhook으로 보낸다.
"""

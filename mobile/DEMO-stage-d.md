# 합성 사건의 Discord 알림

[로컬 서버 연결](DEMO-stage-c.md)에 Discord 알림을 붙인다. `mobile/tools/demo_stage_d.py`로
승인된 건수만큼 합성 사건의 요약 알림을 보내고 실제 채널에서 도착을 확인한다.

## 전송 범위

- 승인 파일 없이는 서버를 띄우지 않는다. 승인 파일은 사용자가 "보내"라고 한 뒤에만, 그 건수로만 쓴다.
- webhook 값은 사용자의 미추적 설정 파일에서 프로세스 메모리로만 읽는다. 복사본을 만들지 않고,
  명령줄 인수 · 환경변수 · 출력 · 증거 · 기록에 남기지 않는다. 설정 파일은 소유자만 읽을 수 있어야 한다.
- 서버는 127.0.0.1 에만 묶는다. 메시지의 링크는 내부 주소라서 이 구성에서는 다른 기기에서 열리지
  않는다. tailnet 쪽으로 여는 것은 인증 없는 검토 화면이 같이 열리는 일이라 별도 결정이다.
- 합성 사건만 보낸다(서버의 출처 제한 · 전송 경계 검사 그대로). 이미지 · 좌표 · 첨부는 나가지 않는다.
- 자동 재전송을 하지 않는다. 어댑터 호출 한 번이 한 건이고, 일시 오류로 실패한 건은 실패로 끝난다
  (응답을 놓친 전송이 두 번 나가는 것을 막는다). 다시 보내려면 새 승인이 필요하다.

## 준비

로컬 서버 연결에 쓴 변수(`DEMO_PYTHON`, `SERVER_COPY`, `PORT`, 토큰 파일)에 아래 값을 더한다.

| 변수 | 내용 |
|---|---|
| `LIVE_SETTINGS` | 사용자의 미추적 설정 파일(권한 600). `NOVA508_DISCORD_WEBHOOK_URL` 과 `NOVA508_PUBLIC_BASE_URL` 을 읽는다 |
| `APPROVAL`, `APPROVAL_SHA256` | 승인 파일과 그 sha256 전체 |
| `RUN_D` | 저장소 밖의 새 실행 폴더. Discord 전송용 서버 상태는 `$RUN_D/state/`에 따로 둔다 |

승인 파일 형식(여덟 항목, 그 밖의 항목이 있으면 거부):

```json
{"schema": "nova508.demo.live_send_approval/v1", "scope": "discord_live_send_synthetic",
 "approved_by": "user", "approved_at": "<승인 시각>", "valid_date": "<YYYY-MM-DD, 당일만 유효>",
 "event_messages": 1, "report_messages": 0, "note": "<승인 문구와 범위>"}
```

실전송은 승인 파일을 받은 이 실행기에서만 켠다. 설정 파일의 `NOVA508_NOTIFY_MODE`는 dry-run으로 둘 수 있다.

`event_messages` 는 사건 수신 알림(결함 · 보류 규칙), `report_messages` 는 사람 검토 결과 알림의 허용
건수다(각 0–5, 합 1 이상).

## 순서

저장소 루트에서 실행한다. 종료 코드가 0 이 아니면 다음으로 넘어가지 않는다.

1. **설정 확인(전송 0).** 값은 읽기만 하고 참/거짓과 서버의 고정 경고 문구만 낸다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_d settings --server-root "$SERVER_COPY" \
  --live-settings "$LIVE_SETTINGS" --out "$RUN_D/evidence/01_settings.json"
```

   `effective_mode_under_approval` 이 `live`, `warnings` 가 비어 있어야 한다.

2. **서버 기동(별도 셸, 계속 떠 있음).** 토큰은 [로컬 서버 안내](DEMO-stage-c.md)대로 환경변수로만 전달한다. live 설정이
   환경변수에 있으면 거부한다(파일에서만 읽는다).

```sh
(set -a; . "$RUN_D/.env.local"; set +a; "$DEMO_PYTHON" -m mobile.tools.demo_stage_d serve \
  --server-root "$SERVER_COPY" --state-dir "$RUN_D/state" --port "$PORT" \
  --live-settings "$LIVE_SETTINGS" --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256")
```

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_d check --port "$PORT" --state-dir "$RUN_D/state" \
  --expect-event-sent 0 --expect-report-sent 0 --out "$RUN_D/evidence/02_check_empty.json"
```

3. **폰에서 사건 1건 전송.** [로컬 서버 연결 절차](DEMO-stage-c.md)의 4~5를 따라 사건 1건을 보낸다.
   사건이 결함 또는 보류 규칙에 걸리면 알림 1건이 바로 나간다.

4. **전송 확인.** 승인한 건수를 그대로 넣는다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_d check --port "$PORT" --state-dir "$RUN_D/state" \
  --expect-event-sent 1 --expect-report-sent 0 --out "$RUN_D/evidence/03_check_event.json"
```

   `sent` 가 기대와 같고 `live_waiting` 이 0, `problems` 가 비어 있어야 한다. Discord 채널의 메시지
   머리에 있는 `[event:<번호>]` 를 증거의 `notifications` 와 사람이 대조한다.

5. **(승인에 검토 알림이 있을 때) 사람 검토.** Mac 브라우저에서
   `http://127.0.0.1:<PORT>/events/<event_id>/report` 를 열어 보고서를 읽고 승인 · 반려 · 재촬영 요청
   중 하나를 누른다. 알림 1건이 나간다. 4의 명령을 `--expect-report-sent 1` 과 새 증거 파일 이름으로
   다시 실행한다.

6. **정리.** 서버를 Ctrl+C로 내리고 [로컬 서버 연결 도구](DEMO-stage-c.md)의 `teardown`을 실행한다. 토큰 파일을 지운다.
   `LIVE_SETTINGS` 는 사용자 파일이므로 건드리지 않는다.

## 승인 건수를 넘으면

넘는 알림과 종류를 알 수 없는 알림은 어댑터로 넘기지 않는다. 그 행은 서버 화면(`/ops`)에 "전송 실패"
로 남는다(문구는 서버의 기존 분류를 빌린 것이다). 화면의 재개 버튼을 눌러도 건수 상한이 다시 막는다.
사용한 건수는 `$RUN_D/state/DEMO_STAGE_D_SENDS.jsonl`(종류 · 번호 · 판정 · HTTP 코드만)에서 다시 세므로
서버를 다시 띄워도 늘지 않는다. 같은 상태 폴더를 다른 승인 파일로 다시 띄울 수 없다.

## 남는 것

- Discord 채널: 보낸 메시지. 지우는 것은 채널 주인의 결정이다.
- Mac: `$RUN_D/evidence/`, `$RUN_D/state/`(서버 DB 에는 메시지 본문과 내부 주소가 들어 있으므로 저장소에
  넣지 않는다).

## 한계

- 도착 여부는 Discord 의 HTTP 응답 코드와 사람의 채널 확인으로 본다. 응답 본문은 읽지 않는다.
- 메시지의 링크는 이 구성에서 열리지 않는다.
- 한 번의 실행이다. 전송 빈도 제한(429) · 장애 상황의 동작은 서버 단위시험 범위이고 실제 채널에서
  일부러 만들지 않는다.

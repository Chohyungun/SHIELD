# 합성 연결 데모 — 단계 C(실폰 → Mac 로컬 서버, dry-run)

단계 A · B(`mobile/DEMO.md`)의 데모 APK 를 실제 폰에 설치하고, 폰이 만든 합성 사건 1건을 USB 역방향
포트로 Mac 의 로컬 서버에 보내 수신 · 보고서 초안 생성까지 확인한다. 보조 도구는
`mobile/tools/demo_stage_c.py` 이고 이 문서의 명령을 위에서부터 그대로 실행한다.

**주장 범위.** 랜덤 초기화 tiny 대역 모델 · 고정 합성 3장 · 알림 dry-run 이다. 폰 → 서버 → 보고서
초안의 연결이 실기기에서 동작하는지만 본다. 검출 정확도, 실제 알림 전달, 무선망 전송은 이 단계의
주장이 아니다. S1 APK(`0f4cac9d7ec84a41`)의 기존 판정을 데모 APK 로 옮기지 않는다.

## 하지 않는 것

- 폰에서 삭제 · 초기화 · 설정 변경을 하지 않는다. 도구는 `uninstall`, `pm clear`, `settings`, `rm`,
  `push`, `install -r`, 다른 앱 시작을 거부한다. S1 앱은 읽기(APK 해시 · 비공개 저장소 해시 목록)만 한다.
- 서버는 127.0.0.1 에만 묶고 알림은 dry-run 이다. 실행 환경에 알림 자격증명 · live 설정이 보이면
  도구가 서버를 띄우지 않는다. 서버 코드는 **로컬 설정 파일이 없는 깨끗한 사본**에서만 띄운다.
- 토큰은 환경변수로만 전달한다. 명령줄 인수 · 출력 · 증거 파일 · 저장소에 남기지 않는다.
- 데모 앱과 그 자료는 끝난 뒤에도 폰에 남는다. 지우는 것은 폰 주인의 결정이다.

## 준비

| 변수 | 내용 |
|---|---|
| `DEMO_PYTHON` | 공용 Python 환경의 인터프리터 절대경로 |
| `ANDROID_SERIAL` | 실기기 serial(`adb devices`). 에뮬레이터는 거부된다 |
| `S1_APK` | 동결된 S1 APK 파일(sha256 이 `0f4cac9d7ec84a41` 로 시작) |
| `DEMO_APK`, `DEMO_APK_SHA256` | 깨끗한 사본에서 빌드해 `demo_build_check` 를 통과한 `app-demo.apk` 와 그 sha256 전체 |
| `SERVER_COPY` | 서버 코드의 깨끗한 사본(`.env.local`, `configs/local/server.yaml` 없음) |
| `RUN` | 이번 실행 전용 새 폴더(저장소 밖). 증거는 `$RUN/evidence/`, 서버 상태는 `$RUN/state/` |
| `PORT` | 1024–65535 중 비어 있는 포트 |

토큰은 16자 이상이어야 한다(서버 검사). 한 번 쓰고 버리는 값을 만들어 권한 600 파일에 두고,
화면 대화상자로만 띄워 폰 숨김 입력란에 **사람이 직접** 입력한다.

```sh
umask 077; mkdir -p "$RUN/evidence"
printf 'NOVA508_INGEST_TOKEN=%s\n' "$(openssl rand -hex 8)" > "$RUN/.env.local"
(set -a; . "$RUN/.env.local"; osascript -e 'display dialog (system attribute "NOVA508_INGEST_TOKEN") with title "데모 토큰 — 폰에 입력" buttons {"닫기"}')
```

adb 로 토큰을 대신 입력하지 않는다(`input text` 는 프로세스 인수와 기기 쪽 기록에 값이 남는다).

## 순서

저장소 루트에서 실행한다. 각 명령은 증거 JSON 을 새 파일로 쓰고 한 줄 요약을 출력한다. 종료 코드가
0 이 아니면 다음으로 넘어가지 않는다.

1. **사전 확인(기기 쓰기 0).** 폰 잠금을 풀고 화면을 켠 채로 둔다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c preflight --s1-apk "$S1_APK" --out "$RUN/evidence/01_preflight.json"
```

   실기기 · 잠금 해제 · 설치된 S1 APK 가 동결본과 같은지 보고, S1 비공개 저장소의 파일별 해시를
   남긴다(끝에서 비교한다). `demo_apk_sha256` 이 null 이면 데모 앱은 아직 없다.

2. **데모 APK 설치.** 없을 때만 설치한다. 같은 APK 가 이미 있으면 건너뛰고, 다른 판이 있으면 멈춘다.
   폰에 설치 확인 창이 뜨면 사람이 누른다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c install --s1-apk "$S1_APK" \
  --apk "$DEMO_APK" --apk-sha256 "$DEMO_APK_SHA256" --out "$RUN/evidence/02_install.json"
```

3. **서버 기동(별도 셸, 계속 떠 있음).** 준비 줄은 `Uvicorn running on http://127.0.0.1:<PORT>`.

```sh
(set -a; . "$RUN/.env.local"; set +a; "$DEMO_PYTHON" -m mobile.tools.demo_stage_c serve \
  --server-root "$SERVER_COPY" --state-dir "$RUN/state" --port "$PORT")
```

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c check --port "$PORT" --state-dir "$RUN/state" \
  --expect-events 0 --expect-reports 0 --out "$RUN/evidence/03_check_empty.json"
```

   `state.notify_mode` 가 `dry_run` 이어야 한다.

4. **역방향 포트 연결과 앱 열기.**

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c reverse --s1-apk "$S1_APK" --port "$PORT" --out "$RUN/evidence/04_reverse.json"
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c open --s1-apk "$S1_APK" --out "$RUN/evidence/05_open.json"
```

5. **폰에서(사람).** 화면 표시 그대로다.
   1. 위쪽에서 **합성** 을 고르고 **합성 3장 추론** 을 눌러 끝날 때까지 기다린다(화면 안에 대역 모델
      표시가 보인다).
   2. **전송** 을 눌러 판을 열고 사건 목록에서 1건을 고른다(기본 선택 없음).
   3. **포트 (1–65535)** 에 `PORT`, **토큰 · 저장하지 않음** 에 대화상자의 토큰을 넣는다.
   4. **선택한 사건 1건 전송** 을 누른다. 화면에 수신 완료와 `server_seq` · `received_at` 이 보이면 된다.
      "설정 확인"(401)은 토큰 · 포트를 다시 넣고, "미확인"은 서버 · 역방향 연결을 확인한 뒤 같은
      사건을 수동으로 다시 보낸다. 자동 재시도는 없다.

6. **Mac 확인.** 사건 1 · 보고서 1 이어야 한다. 요약의 `event_id` 를 다음 명령에 쓴다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c check --port "$PORT" --state-dir "$RUN/state" \
  --expect-events 1 --expect-reports 1 --out "$RUN/evidence/06_check_received.json"
```

   폰 화면의 `event_id` · `server_seq` 와 증거 파일의 값이 같은지 눈으로 대조한다. 폰이 보인 "전송
   기준 본문 SHA"(폰 원문)와 서버의 `body_sha256`(정규 본문)은 서로 다른 값이 정상이다.

7. **중복 · 소비 확인.** 같은 사건을 Mac 에서 한 번 더 보내 duplicate(사건 · 보고서 수 불변,
   `attempt_count` +1)를 보고, 폰이 만든 사건을 서버의 새 임시 인스턴스에 처음부터 다시 넣어 본다.

```sh
(set -a; . "$RUN/.env.local"; set +a; "$DEMO_PYTHON" -m mobile.tools.demo_stage_c replay \
  --port "$PORT" --event-id "$EVENT_ID" --out "$RUN/evidence/07_replay.json")
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c consumer --port "$PORT" --event-id "$EVENT_ID" \
  --server-root "$SERVER_COPY" --out "$RUN/evidence/08_consumer.json"
```

   두 확인 모두 서버가 저장한 **정규 본문 + 첫 전달 정보**로 요청을 다시 만든다. 폰이 보낸 원문
   바이트 그대로가 아니다(서버는 원문을 보관하지 않는다).

8. **서버 재기동.** 3의 서버를 Ctrl+C 로 내리고 같은 명령으로 다시 띄운 뒤 6의 `check` 를
   `09_check_after_restart.json` 으로 한 번 더 실행한다. 여전히 사건 1 · 보고서 1 이어야 한다.

9. **(선택) 폰에서의 수동 재시도.** 서버를 내린 채 다른 사건을 전송하면 "미확인"이 된다. 서버를
   올리고 같은 사건을 다시 전송하면 수신 완료(시도 2)가 된다. USB 를 뺐다 꽂으면 역방향 연결이
   사라지므로 4의 `reverse` 를 새 증거 파일 이름으로 다시 실행한 뒤 재시도한다.

10. **정리.** 역방향 연결을 지우고 S1 저장소가 그대로인지 비교한다. 서버를 내리고 토큰 파일을 지운다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_stage_c teardown --s1-apk "$S1_APK" --port "$PORT" \
  --before "$RUN/evidence/01_preflight.json" --out "$RUN/evidence/10_teardown.json"
rm "$RUN/.env.local"
```

    `s1_private_store` 의 changed · added · removed 가 모두 0 이고 `refused` 가 비어 있어야 한다.

## 남는 것

- 폰: 데모 앱(`org.nova508.ondevice.demo`)과 그 앱의 자료(합성 사건 · 전달 기록). 도구는 지우지 않는다.
- Mac: `$RUN/evidence/`(serial · 홈 경로 · 토큰을 가린 JSON), `$RUN/state/`(서버 DB · dry-run 알림 기록).
  증거 JSON 에는 S1 저장소의 파일 이름과 해시가 들어 있으므로 저장소에 넣지 않는다.

## 한계

- 중복 수신은 Mac 에서의 재전송으로 확인한다. 폰은 수신 완료된 사건을 다시 보내지 않으므로, "서버는
  받았는데 폰이 응답을 놓친" 경우는 실기기에서 일부러 만들지 않는다(그 경로는 단위시험 범위).
- 소비 확인은 정규 본문 기준이다. 폰 원문 바이트와 서버 정규 본문의 대응은 서버의 수신 처리에 맡긴다.
- 한 기기 · 한 번의 실행이다. 반복 안정성과 무선망 조건은 다루지 않는다.

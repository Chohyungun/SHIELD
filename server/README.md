# 검사 서버

FastAPI가 검사 이벤트를 받아 SQLite에 저장한다. 검토 화면에서 보고서 초안을
읽고 수정 이력을 확인할 수 있다.

Report6은 폰이 제시한 근거의 ID, 문헌, 쪽, 절을 사람이 검수한 서버 지식표와
대조한다. 지식표에는 검수자와 검수일을 적는다. 일치하는 비합성 항목이 없으면
원인은 ‘미상’, 조치는 ‘보류’로 표시한다.

## 합성 이벤트로 실행

저장소 루트에서 Python 3.11과 `uv`를 쓴다. 서버 설치와 합성 이벤트 전송은
[저장소 실행 예제](../README.md)를 참고한다. 합성 예제에는 모델이나 현장
데이터가 필요 없다. 알림은 기본 설정에서 로컬 로그에 남는다.

```sh
uv run python -m pytest -q tests/server
```

시험에는 루프백 모의 웹훅이 포함된다. 모바일에서 만든 v0.2 요청을 대조하려면
[이벤트 골든 안내](schemas/vectors/events_v02/README.md)의 입력을 준비한다.

## Report6 묶음 수신

Report6 서버는 별도 로컬 설정으로 시작한다.

```sh
uv run python -m server.serve_report6 --config /path/to/local-server.yaml
```

설정에 다음 값을 지정한다.

- `report6_enabled: true`로 묶음 수신을 켠다.
- `real_data_approved_root`는 승인된 로컬 경로다. 그 아래의 `state_dir`에
  서버가 `nova508.sqlite3`과 사진·분석 결과가 들어가는 `report6/`을 둔다.
- `tailscale_ip`에는 이 Mac에 할당된 Tailscale 주소를 넣는다.

수집 토큰은 환경변수 `NOVA508_INGEST_TOKEN`이나 저장소 루트의 `.env.local`로
전달한다. 묶음은 127.0.0.1에서 받고, Tailscale 주소에서는 보고서를 읽을 수 있다.

Grad-CAM을 만들려면 폰 모델에 맞는 체크포인트를 별도로 준비한다.
Discord에는 승인 목록에 있는 손 촬영 묶음(`phone_camera_handheld`)의 요약만
보낸다. 실전송 설정의 `report6_live_bundle_ids`에 승인한 묶음 ID를 지정하고
같은 설정으로 `--dispatch-approved`를 실행한다.

드론 탑재 촬영과 기본 카메라 재분석은 실전송 대상에서 제외한다. 기본 설정에서는
이 요약도 로컬 dry-run 로그에 남긴다.

## Python과 Kotlin의 지식 로더 비교 자료

`server.tools.s1_syn_bundle`과 `server.tools.s1_syn_bundle_v2`는 Python
지식 로더의 출력을 기준으로 Kotlin JVM 시험에 쓸 합성 비교 자료를 만들었다.
기존 산출물을 재현하려면 당시 입력과 생성기를 담은 별도 Git 스냅샷이 필요하다.
생성 코드와 카탈로그의 `D oracle`은 비교 기준인 Python 지식 로더를 가리킨다. 생성기의 `D canonical`은 그 비교에 쓰는 정규 JSON 바이트다. 로더가 다르다는 오류가 나면 별도로 보관한 Python 로더의 커밋과 파일별 SHA-256을 검증한다.

- 첫 판은 지식 로더와 시험 입력을 고정한 리비전 `adea206`, 클래스 맵을
  고정한 `e93faa6`을 읽는다.
- 둘째 판은 첫 판 생성기 `335d8d2`와 첫 판 산출물이 들어 있는
  `e473163`을 읽고 카탈로그와 입력 지문을 대조한다.
- 두 명령의 `--generator-commit`은 실행하는 생성기의 정확한 바이트를
  담은 리비전이다. 공개 클론에는 위 고정 리비전이 없다. 합성 이벤트 시연과
  서버 시험은 이 리비전 없이 실행할 수 있다.

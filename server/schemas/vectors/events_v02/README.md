# 검사 이벤트 v0.2 골든 시험

`expectations.json`에는 구현 전에 계약을 보고 작성한 116개 시나리오와
원시 요청 128개의 기대값이 있다. 이 기대값을 작성할 때 모바일에서 생성한
파일을 쓰지 않았다. 파일의 SHA-256은
`4a9cd6ecd00bb3bf7244ea8df187bf5a1b438b54febe39431c6aa23c33269363`이다.

`author_expectations.py`는 Python 표준 라이브러리만 사용한다.
`authoring_plan.json` 순서대로 입력을 만들고 계약의 타입, UTC, Decimal
`HALF_UP` 규칙으로 정규 본문과 SHA-256을 계산한다. 서버 파서와 API를
검증할 때는 저장된 기대값을 읽는다.

중복 키, NaN, 잘못된 UTF-8, 잘린 JSON도 시험 입력이다. 이 파일들은 JSON
정리 도구로 다시 쓰면 시험할 수 없다. PNG 두 개는 표준 라이브러리로 만든
검은 합성 이미지다. 실제 검사 자료는 포함하지 않았다.

## 모바일 요청 검증

`producer_manifest.example.json`은 서버 대체 입력의 manifest 예시다.
모바일에서 생성한 요청을 검증하려면 같은 `case_id`의 실제 파일을 놓고
manifest에 상대 경로, 원문 SHA-256, `producer: kotlin`, 생성에 사용한
커밋을 기록한다.

필수 사례 G-E1-001~004에는 스크래치 검출 1건, 검출 없음, 과노출로 인한
판독 보류, 유효 프레임을 동반한 카메라 오류가 차례로 들어간다. 추가 사례도
기대값의 `case_id`에서 고른다. 요청이 여러 건이면 기대값의 순서와 개수에
맞춰 `files`를 작성한다.

저장소 루트에서 실행한다.

```sh
python -m server.tools.verify_event_v02_goldens \
  --manifest /path/to/producer_manifest.json --output result.json
```

각 사례는 별도의 임시 DB에서 TestClient로 서버 파서와 API를 거친다.
검증기는 파일 원문의 `input_sha256`을 manifest와 대조한다. JSON의 키 순서,
공백, 값이 같은 숫자 표기가 달라도 정규 본문의 `body_sha256`과 HTTP 상태는
저장된 기대값과 같아야 한다.

pytest에서도 `NOVA508_C_EVENT_GOLDENS_MANIFEST`에 manifest 경로를 주면
같은 검증을 실행한다. 변수를 비워 두면 실제 모바일 입력 검증은 건너뛰고
서버 대체 입력 시험은 실행한다.

`legacy_sha256.json`에는 v0.2 도입 전 공개본 파일 35개의 지문이 있다.
이 중 12개는 공개용으로 정리한 파일을 기준으로 삼았다.

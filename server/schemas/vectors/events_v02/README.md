# 사건 v0.2 고정 기대값

구현 전에 계약으로 작성한 116개 시나리오, 원시 요청 128개다. 모바일 생산 파일은 아직 사용하지 않았다. `expectations.json`의 SHA-256은 `4a9cd6ecd00bb3bf7244ea8df187bf5a1b438b54febe39431c6aa23c33269363`이다.

`author_expectations.py`는 stdlib만 사용하는 독립 작성 도구다. 서버 parser·canonical·API를 호출하지 않는다. `authoring_plan.json`의 순서로 입력을 만들고 계약의 명시적 타입/UTC/Decimal HALF_UP 규칙에 따라 기대 본문·SHA를 고정한다. 저장된 기대값을 소비 시험 중 재생성하지 않는다.

일부 `.json`은 의도적으로 중복 키·NaN·잘못된 UTF-8·잘린 JSON을 포함한다. JSON 정리 도구로 다시 쓰지 않는다. PNG 두 개는 stdlib로 생성한 검은 합성 픽셀이다. 실제 데이터는 없다.

모바일 구현 파일의 원문 SHA는 모바일 구현가 전달한 manifest와 대조한다. 모바일 구현의 JSON 키 순서/띄어쓰기/동등한 숫자 표기는 달라도 된다. 실제 parser·API 결과는 이 기대값의 정규 본문·hash·상태에 정확히 대조한다.

## 모바일 생산 바이트 인계

`producer_manifest.example.json`은 형식 설명을 위한 서버 stand-in이며 Kotlin 결과가 아니다. 모바일 구현는 같은 case_id에 대해 실제로 만든 파일의 상대 경로·원문 SHA를 기록하고 `producer: kotlin`, 실제 생산 커밋을 기재한다. 필수 사례는 G-E1-001~004이고 추가 case_id도 이 기대값에서 선택한다. 여러 요청으로 된 사례는 files 순서·개수를 맞춘다.

검증 명령: `python -m server.tools.verify_event_v02_goldens --manifest <producer_manifest.json> --output <result.json>`. 각 사례는 독립 임시 DB·TestClient에서 실제 parser와 API를 거친다. 시연 서버에는 연결하지 않는다. 결과의 input_sha256과 body_sha256은 서로 다른 지문이다.

pytest로 실제 모바일 구현 파일을 검증하려면 `NOVA508_C_EVENT_GOLDENS_MANIFEST`에 인계 manifest 경로를 지정한다. 경로가 없으면 이 시험은 명시적으로 skip되며 프레임워크의 stand-in 시험과 구분된다.

`legacy_sha256.json`은 v0.2 도입 전 공개본에서 유지한 35개 파일을 고정합니다. 이 중 12개는 기존 공개본의 정리된 파일을 기준으로 합니다.

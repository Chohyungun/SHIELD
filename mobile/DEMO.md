# 합성 연결 데모 — 단계 A·B

`org.nova508.ondevice.demo`는 별도 저장소를 쓰는 데모 APK다. 기존 debug/release의 applicationId,
권한, S1 동작은 유지한다. `src/demo`에만 INTERNET 권한과 평문 HTTP의 `127.0.0.1` 예외가 있다.
전송 코드와 전달 DB도 `src/demo`에만 있다. 기존 `event_queue.db`의 본문·스키마·판 번호는 바꾸지 않는다.

앱의 **합성 3장 추론**은 고정 PNG를 `file_images`, `detector=model`, `data_origin=synthetic`,
`s1Analysis=false`로 연다. 기존 `SessionRunner`의 LiteRT·품질 판정·NMS·사건 생성·큐 저장을 사용한다.
랜덤 초기화 tiny 대역임을 화면과 사건의 model_id/model_version에 남긴다. 입력마다 상자가 많아도
연결 시험일 뿐 정확도 근거가 아니다. 어두운 세 번째 입력의 보류, 검출 0건도 숨기지 않는다.

## 재현

기존 공용 Python 환경의 절대경로를 `DEMO_PYTHON`에 설정한다. 설치나 환경 동기화는 하지 않는다.
아래 명령은 저장소 루트 기준이다. Gradle 실행은 별도 검증 환경에서만 한다.

1. 새 사본을 준비하거나, 필요한 경우 **묶음 생성 전에** `mobile`에서 `./gradlew --offline clean`을 실행한다.
2. 다음 명령으로 새 폴더에 산출물을 만든다. 비어 있지 않은 출력은 거부한다.

```sh
"$DEMO_PYTHON" -m export.demo_bundle build --out mobile/app/build/demoBundle
"$DEMO_PYTHON" -m export.demo_bundle verify --out mobile/app/build/demoBundle
"$DEMO_PYTHON" -m pytest tests/export -q
```

3. `mobile`에서 단위시험과 APK를 만든다. 생성 후 `clean`을 끼워 넣지 않는다.

```sh
./gradlew --offline testDebugUnitTest testDemoUnitTest assembleDebug assembleRelease assembleDemo
```

4. 저장소 루트에서 실제 병합 매니페스트와 JUnit XML 결과를 확인한다.

```sh
"$DEMO_PYTHON" -m mobile.tools.demo_build_check --build-dir mobile/app/build
```

기대 결과는 모든 명령 종료 코드 0, debug/release INTERNET 없음, demo applicationId `.demo`,
demo만 INTERNET 있음, 평문 허용 호스트가 정확히 `127.0.0.1`인 것이다. APK는
`mobile/app/build/outputs/apk/demo/app-demo.apk`다. 이 절차에는 설치·폰·서버 기동이 없다.

demo Variant API에서 assets 경로를 문자열로 등록하고 호스트 단위시험을 명시적으로 활성화한다.
기본 debug 시험의 범위는 그대로다. JUnit XML 검사기는 debug 287개 이상과 `DemoBundleTest`의
4개 및 B 전용 26개 시험이 모두 실행·통과했는지 검사하며, 누락·중복·실패·skip은 거부한다.
26개는 `DeliverySenderTest` 18개, `LoopbackHttpTest` 3개, `DeliveryViewTest` 5개다.
공통 시험은 debug 전용 3개 클래스를 제외한 debug testcase의 `(classname, name)` 집합과 demo의 집합이
같아야 하고 최소 276개여야 한다. 개수만 같은 다른 시험으로 대체하거나 공통 시험을 빼면 거부한다.
실제 전체 demo 시험 수는 실행 후 XML에서 읽는다. A 인수 실행의 실제 수는 debug 287, demo 280이었다.
인계 3의 B 인수 실행은 debug 287, demo 298(공통 276 + 당시 전용 22)이었다. 이번 수정 후 전체 수는 실행 대기다.
단계 E(`mobile/DEMO-stage-e.md`)부터 검사기는 `DemoFlightTest` 6개와 `DeliverySenderTest` 19개(직접 촬영 본문 전송 1개 추가)를
요구한다. 전용 시험은 37개, demo 전체는 313개(공통 276 + 전용 37)다.
해당 demo 결과는 `mobile/app/build/test-results/testDemoUnitTest/TEST-org.nova508.ondevice.demo.DemoBundleTest.xml`이다.
병합 매니페스트의 우리 패키지 activity·exported activity·launcher는 각각 DemoActivity 하나여야 한다.
확인된 PlayCoreDialogWrapperActivity만 명시적 exported=false이고 intent-filter가 없을 때 허용한다.
기존 APK 비교는 debug 바이트 일치, release ZIP 항목 내용(CRC·크기) 일치를 기준으로 한다.
A 인수에서 release 파일 해시는 빌드마다 달랐고 내부 188개 항목은 같았다.

## 선택 전송과 재시도

아래는 구현된 화면의 흐름이다. 이번 작업에서는 앱·서버·폰·네트워크를 실행하지 않았다.

1. 합성 3장 추론을 끝내거나 정지한 뒤 **전송** 판을 열어 사건을 선택한다(화면 구성은 `DEMO-stage-f.md`). 기본 선택은 없으며, 최신 세션의 합성 v0.2
   사건을 보인다. 이미 전송을 시도한 본문이 변경·누락되면 세션 정보나 JSON이 없어도 **본문 변경 격리**
   이력을 선택할 수 있다(재전송 불가, 세션 검출 집계 제외). 앱 프로세스 재시작 뒤에도 마지막 세션을 읽지만
   사건·토큰은 다시 선택·입력한다.
2. 호스트는 `127.0.0.1`로 고정이고 포트만 바꿀 수 있다. 숨김 토큰은 저장·자동 완성·화면 상태 복원에서
   제외한다. 전송 버튼을 누르거나 화면을 떠나면 입력란을 지운다. 요청용 메모리 사본도 요청 종료 때 지운다.
   재시도하려면 토큰을 다시 입력한다.
3. **선택한 사건 1건 전송**만 요청을 만든다. 같은 사건의 미확인·설정 확인 상태는 수동 재시도할 수 있다.
   수신 완료·격리는 다시 보내지 않는다. 추론과 전송을 동시에 시작하지 않으며, 전송 큐에 넣기 전 선점해
   연속 탭을 후속 요청으로 쌓지 않는다. 앱 재개·목록 새로고침·종료 복구에서는 전송하지 않는다.
4. 화면은 event_id, 시도 횟수, HTTP 코드, 고정된 사유, 전송 기준 본문 SHA와 서버 정규 본문 SHA를 구분해
   표시한다. 영수증의 server_seq·received_at도 보인다. **수신 완료**여도 **보고서 준비·알림은 미확인**이다.

| 응답·상황 | 저장 상태와 다음 동작 |
|---|---|
| 201/created 또는 200/duplicate + 일치하는 정상 영수증 | ACKED + 영수증을 같은 트랜잭션에 기록, 재전송 금지 |
| 401/403 | SETTINGS_REQUIRED, 포트·토큰·허용 설정 확인 후 수동 재시도 |
| 409/413/422 | QUARANTINED, 충돌·크기·스키마 사유 표시, 재전송 금지 |
| 타임아웃·I/O 실패·5xx·잘못된 영수증·기타 HTTP | UNCERTAIN, 같은 사건을 수동 재시도 |
| 프로세스 시작 때 남은 SENDING | UNCERTAIN/INTERRUPTED로만 복구, 시도 횟수 유지, 전송 없음 |
| 요청 전 상태 저장 실패 / 응답 후 영수증 저장 실패 | 전송 안 함 / 수신 완료로 표시하지 않음. 후자는 SENDING을 남겨 종료 복구 |

`demo_delivery.db` 판 1의 deliveries·server_receipts가 전달 기록을 소유한다. 전체 동시 SENDING 1행과
영수증 없는 ACKED 갱신을 SQL 제약으로 막는다. 요청 전에 attempts를 커밋하고, 이후에는 저장 본문을
읽기만 하며 `InspectionEvent.withDelivery(..., mode="post_landing_sync")`로 전송 본문을 만든다.
상태 조회·목록 갱신·수동 송신 진입에서 현재 본문 SHA를 첫 시도의 고정 SHA와 먼저 대조한다. ACKED·
QUARANTINED·SENDING도 예외가 아니며, 잘못된 JSON·크기 초과·누락도 JSON/크기 자격 검사보다 먼저
불일치로 기록한다. HTTP 응답 후에도 다시 확인한다. 불일치는 QUARANTINED/BODY_CHANGED로 남기고,
고정 SHA·시도 횟수·기존 영수증을 보존한다. 원문이 돌아와도 격리를 자동 해제하지 않는다.
과거 영수증은 **변경 전 본문 이력**으로만 표시하고 현재 본문의 수신 완료로 표시하지 않는다.
읽기나 격리 저장에 실패해 확인할 수 없으면 과거 ACKED를 반환하지 않는다. 변경 없는 ACKED는 수신 완료를
유지하며 재전송하지 않는다. v0, 비합성, metadata 외 전송은 거부한다.

이 처리는 기존 판 1의 state·reason 필드만 갱신한다. 스키마·DB 판 번호·고정 SHA·영수증 테이블을 바꾸지
않으므로 판 1 자료도 삭제나 변환 없이 다음 조회에서 검사한다. `event_queue.db`에는 쓰지 않는다.

영수증은 엄격 UTF-8/JSON으로 읽고 status·event_id·양의 정수 server_seq·64자리 SHA·시각을 검사한다.
폰 원문 SHA와 서버 정규 SHA는 같다고 검사하지 않는다. HTTP 오류 본문과 예외 메시지는 저장·표시하지 않는다.
HTTP 어댑터는 프록시·리다이렉트를 사용하지 않고 응답 크기는 16 KiB로 제한한다.

기준 커밋의 공용 `InspectionEvent.MAX_EVENT_BYTES`는 256 KiB다. 기존 계약·공용 코드를 바꾸지 않고,
데모 요청에는 delivery를 포함해 **64 KiB** 제한을 별도로 적용했다. 요청 전 검사는 최대 attempt 자릿수를
예약하므로 경계에서 최대 9바이트를 보수적으로 남긴다. 로컬 크기 초과는 HTTP 요청·시도 기록 없이 거부한다.

## 산출물

- `mobile/app/build/demoBundle/assets/demo/`: APK에 들어가는 모델·sidecar·합성 3장·목록.
- `mobile/app/build/demoBundle/proof/litert_outputs.json`: Mac LiteRT 실행 원출력과 참조 NMS 결과.
  데모 JVM 시험에서 실제 생산 후처리·품질 판정·사건 builder에 넣는다. APK에는 포함하지 않는다.
- `mobile/app/build/demoBundle/export/export_manifest.json`: 변환기 판·비교·실행 시각·코드 식별 기록.
- `export/configs/demo_bundle_v1.json`: 고정 파일 목록·바이트 수·SHA256. 생성기와 앱이 이 판의 바이트를
  검증한다. 다른 파일과 목록을 함께 바꿔도 고정 판 검사를 통과하지 못한다.

이 산출물들은 build 아래 생성되며 바이너리를 저장소에 넣지 않는다. 정수 수식으로 PNG를 만들고,
기존 `build_tiny(seed=0)`와 변환 경로를 사용한다. 대역 가중치를 학습하거나 수정하지 않는다.
입력 `[1,64,96,3]` FP32, 출력 `[1,12,126]` FP32, sidecar v2, model_io v0.1,
등록 맵 `synth-cmap-0`를 고정했다. 파일·맵·기하 SHA 및 실제 실행을 확인한다.

재현 확인 환경: torch 2.14.1, onnx 1.23.2, onnxslim 0.1.98, onnxruntime 1.31.0,
onnx2tf 1.28.8, tensorflow 2.21.0, ai-edge-litert 2.3.0. 같은 환경에서 두 번 변환한 모델·sidecar·PNG
해시가 일치했다. 다른 변환 환경에서 바이트가 달라지면 고정 판 검사에서 중단한다. 자동 재고정은 없다.

## 검증 범위

Python은 실제 TFLite 실행과 참조 후처리까지 확인한다. `DemoBundleTest`는 그 출력을 Kotlin 생산
후처리·품질 판정·사건 builder로 연결하며 `eventsDisabledReason()==null`, 대역 식별, 64 KiB 이하를
검사한다. Android JPEG 인코딩, 기기 SQLite 저장, Android CompiledModel 실행은 이 JVM 시험의 범위 밖이다.
B 시험은 가짜 HTTP와 메모리 전달 저장소를 사용한다. Python은 Android assets에 넣는 실제 SQL을 실행해
동시 전송 제약·영수증/ack 원자성·복구를 검증한다. Android SQLite 바인딩·Activity 수명·실제 HTTP·실폰 UI는
실행하지 않았다. 단계 C 이후의 실폰 검증과 채택 전 별도 세션의 독립 검토가 남는다.
S1 APK의 기존 판정을 데모 APK에 이전하지 않는다.

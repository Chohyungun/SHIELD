# SHIELD 검사 시스템 설계도

촬영한 프레임에서 결함 후보를 찾고, 담당자가 근거 사진을 열어 확인할 때까지의 구현을 정리했다. SVG는 텍스트와 도형을 수정할 수 있는 원본이다. PNG는 슬라이드나 문서에 바로 넣을 수 있다.

| 발표 위치 | 도식 | 설명 | PNG |
|---|---|---|---|
| 본문 3 | [전체 아키텍처](architecture.svg) | 학습 환경, 현장 폰, 검토실의 역할 | [보기](architecture.png) |
| 본문 13 | [데이터 흐름도](data-flow.svg) | 촬영 프레임, 검출 이벤트, 사진, 설명, 보고서의 관계 | [보기](data-flow.png) |
| 부록 18 | [실행 구조도](runtime.svg) | 폰 작업, 모델 자식 프로세스, USB 연결, 서버 저장소 | [보기](runtime.png) |
| 부록 19 | [에이전트의 도구 선택과 종료](tool-routing.svg) | 실행 조건, 문헌 검색, 생성 전용 분기, 검증과 종료 | [보기](tool-routing.png) |
| 부록 20 | [상태 전이도](state.svg) | 설명 상태와 접수 상태, 재시도 시 고정되는 내용 | [보기](state.png) |
| 부록 21 | [유스케이스](use-case.svg) | 촬영자와 검토자가 수행하는 작업 | [보기](use-case.png) |
| 부록 22 | [활동](activity.svg) | 장치와 역할 사이의 인계, 재촬영 요청 후 새 검사 | [보기](activity.png) |
| 부록 23 | [클래스](classes.svg) | Android 보고서 모듈의 주요 클래스와 의존 관계 | [보기](classes.png) |
| 부록 24 | [시퀀스](sequence.svg) | 상태 조회, 매니페스트, 누락 사진, 커밋과 영수증 | [보기](sequence.png) |
| 부록 25 | [전체 연구 설계도](../experimental-design.svg) | 두 모델의 학습·배포와 검토 단계 | [보기](../experimental-design.png) |

![촬영 현장과 검토실의 연결](architecture.svg)

## 구현을 따라 읽기

- 촬영, 영상 입력, 검출 세션을 여는 코드는 [DemoActivity](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/DemoActivity.kt)에 있다.
- 대표 사진을 묶는 규칙은 [InspectionBundles](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/InspectionBundles.kt)에 있다. 한 화면에서 보인 최대 상자 수와 여러 프레임의 누적 관측 횟수를 따로 기록한다.
- 도구 호출 순서는 앱의 [ReportJobs](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportJobs.kt)와 [PhoneExplanation](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt)이 정한다. 검색 범위와 모델 구성에 따라 경로가 달라진다.
- 접수 상태와 재시도는 [ReportState](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportState.kt)와 [BundleUpload](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleUpload.kt)에서 확인할 수 있다. [서버 수집기](../../../server/report/bundles.py)는 사진 지문과 내용을 대조하고 영수증에 보고서 번호를 넣는다. 초안은 서버 작업자가 작성한다.

일반 폰 보고서와 GPU 재분석 보고서는 생성 경로가 다르다. Grad-CAM은 검출 판단에 기여한 영역을 보여 준다. 결함의 경계와 원인은 검사자가 원본과 현장 조건을 함께 보고 판단한다.

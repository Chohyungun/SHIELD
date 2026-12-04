# SHIELD 시스템 설계도

[프로젝트 소개](../../../README.md) · [상세 연구 설계도](../research-design.png) · [시스템 설계 문서](../../ARCHITECTURE.md)

- 시스템 구성 — [전체 아키텍처](#전체-아키텍처) · [실행 구조도](#실행-구조도) · [데이터 흐름도](#데이터-흐름도)
- 설명 생성과 검사 상태 — [에이전트의 도구 선택·종료 흐름도](#에이전트의-도구-선택종료-흐름도) · [상태 전이도](#상태-전이도)
- 사용자와 코드 — [유스케이스 다이어그램](#유스케이스-다이어그램) · [활동 다이어그램](#활동-다이어그램) · [클래스 다이어그램](#클래스-다이어그램) · [시퀀스 다이어그램](#시퀀스-다이어그램)

## 전체 아키텍처

위쪽은 세 공장이 검출기 가중치를 주고받는 과정과 문헌으로 설명 모델을 학습하는 과정입니다. 가운데는 휴대폰 검사에서 작업자 검토까지, 아래쪽은 선박 영상을 별도 GPU로 다시 분석하는 경로입니다.

[![전체 아키텍처](architecture.png)](architecture.svg)

[촬영과 검출](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/DemoActivity.kt) · [서버의 검사 접수](../../../server/report/bundles.py)

## 실행 구조도

왼쪽은 Android 앱과 모델 자식 프로세스, 오른쪽은 Mac의 수집 서버와 저장소입니다. 접수 시점에 서버가 보고서 번호를 발급하고 초안 작성은 별도 작업으로 처리합니다.

[![실행 구조도](runtime.png)](runtime.svg)

[ReportJobs](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportJobs.kt) · [PhoneExplanation](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt) · [서버 저장 처리](../../../server/report/bundles.py)

## 데이터 흐름도

검출 이벤트와 JPEG는 따로 저장됩니다. 세션별로 검사 묶음을 만들 때 둘을 연결하고, 검토자가 사진을 보고 남긴 판단은 보고서 이력에 저장합니다.

[![데이터 흐름도](data-flow.png)](data-flow.svg)

[InspectionBundles](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/InspectionBundles.kt) · [보고서와 검토 기록](../../../server/report/)

## 에이전트의 도구 선택·종료 흐름도

설명을 요청하면 앱이 모델과 문헌을 사용할 수 있는지 확인합니다. 검색만 요청했을 때, 설명까지 생성할 때, 자산이 없거나 작업이 중단됐을 때의 경로가 다릅니다.

[![에이전트의 도구 선택·종료 흐름도](tool-routing.png)](tool-routing.svg)

[ReportJobs](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportJobs.kt) · [PhoneExplanation](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt)

## 상태 전이도

폰은 설명 생성 상태와 USB 접수 상태를 따로 저장합니다. 전송이 끊기면 같은 묶음으로 다시 보내고, 서버 영수증을 받으면 접수 완료로 바뀝니다.

[![상태 전이도](state.png)](state.svg)

[ReportState](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportState.kt) · [BundleUpload](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleUpload.kt)

## 유스케이스 다이어그램

촬영자는 영상을 분석하고 설명 생성과 전송을 요청합니다. 검토자는 대표 사진을 보고 판단과 메모를 남깁니다.

[![유스케이스 다이어그램](use-case.png)](use-case.svg)

[촬영 화면](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/DemoActivity.kt) · [ReportActivity](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportActivity.kt) · [검토 화면](../../../webapp/)

## 활동 다이어그램

촬영부터 검토까지 누가 어떤 일을 맡는지 보여 줍니다. 재촬영 요청을 받으면 이전 묶음에 사유를 남기고 새 검사 기록을 만듭니다.

[![활동 다이어그램](activity.png)](activity.svg)

[InspectionBundles](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/InspectionBundles.kt) · [서버의 검토 처리](../../../server/report/bundles.py)

## 클래스 다이어그램

보고서 화면에서 시작한 작업을 어느 클래스가 맡는지 보여 줍니다. 목록 조회, 설명 생성, 상태 저장, USB 전송을 담당하는 코드를 찾을 때 볼 수 있습니다.

[![클래스 다이어그램](classes.png)](classes.svg)

[ReportActivity](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportActivity.kt) · [ReportJobs](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportJobs.kt) · [ReportState](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportState.kt) · [BundleCatalog](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleCatalog.kt) · [PhoneExplanation](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt) · [BundleUpload](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleUpload.kt)

## 시퀀스 다이어그램

폰은 서버에 접수 상태부터 묻습니다. 처음 보내면 매니페스트를 등록하고, 전송 중에 끊겼으면 빠진 사진만 마저 보냅니다. 이미 접수한 묶음이면 기존 영수증을 저장하고 끝냅니다.

[![시퀀스 다이어그램](sequence.png)](sequence.svg)

[BundleUpload](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleUpload.kt) · [서버 접수와 영수증](../../../server/report/bundles.py)

현장 GPU 재분석은 별도 환경에서 실행합니다. Grad-CAM은 검출에 영향을 준 위치를 나타냅니다. 결함의 경계와 원인은 원본 사진과 현장 조건을 함께 보고 판단합니다.

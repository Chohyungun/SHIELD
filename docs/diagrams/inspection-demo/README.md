# SHIELD 시스템 설계도

[프로젝트 소개](../../../README.md) · [상세 연구 설계도](../research-design.png) · [시스템 설계 문서](../../ARCHITECTURE.md)

- 시스템 구성 — [전체 아키텍처](#전체-아키텍처) · [실행 구조도](#실행-구조도) · [데이터 흐름도](#데이터-흐름도)
- 설명 생성과 검사 상태 — [에이전트의 도구 선택·종료 흐름도](#에이전트의-도구-선택종료-흐름도) · [상태 전이도](#상태-전이도)
- 사용자와 코드 — [유스케이스 다이어그램](#유스케이스-다이어그램) · [활동 다이어그램](#활동-다이어그램) · [클래스 다이어그램](#클래스-다이어그램) · [시퀀스 다이어그램](#시퀀스-다이어그램)

## 전체 아키텍처

휴대폰은 현장에서 결함 후보를 찾고 문헌을 검색해 설명을 만듭니다. 촬영이 끝나면 작업자가 검사 묶음을 USB로 보내고 노트북에서 사진과 보고서를 확인합니다.

[![전체 아키텍처](architecture.png)](architecture.svg)

[촬영과 검출](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/DemoActivity.kt) · [서버의 검사 접수](../../../server/report/bundles.py)

## 실행 구조도

검출기와 설명 모델은 Android에서 실행합니다. Mac에서는 FastAPI가 검사 묶음을 받고 사진과 보고서를 저장합니다.

[![실행 구조도](runtime.png)](runtime.svg)

[ReportJobs](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/ReportJobs.kt) · [PhoneExplanation](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt) · [서버 저장 처리](../../../server/report/bundles.py)

## 데이터 흐름도

촬영한 프레임에서 검출 상자와 점수를 얻습니다. 어떤 사진이 대표로 남고 그 사진을 보며 내린 판단이 어디에 기록되는지 따라갈 수 있습니다.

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

USB로 다시 보낼 때 폰은 서버에 접수 상태부터 묻습니다. 빠진 사진만 전송한 뒤 같은 묶음의 영수증을 받아 저장하는 순서를 보여 줍니다.

[![시퀀스 다이어그램](sequence.png)](sequence.svg)

[BundleUpload](../../../mobile/app/src/demo/java/org/nova508/ondevice/demo/report/BundleUpload.kt) · [서버 접수와 영수증](../../../server/report/bundles.py)

현장 GPU 재분석은 별도 환경에서 실행합니다. Grad-CAM은 검출에 영향을 준 위치를 나타냅니다. 결함의 경계와 원인은 원본 사진과 현장 조건을 함께 보고 판단합니다.

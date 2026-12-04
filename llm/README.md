# 경량 언어모델 기술 smoke

현재 Report6의 공개 합성 문답, CPU LoRA 점검, Linux GPU 학습과 평가 명령은 [설명 모델과 평가 실행 문서](../docs/LANGUAGE_MODELS.md)에 정리했습니다. 아래 기술 시험은 이전 모델 후보를 점검할 때 사용했습니다.

코드를 불러오거나 시험을 돌리고 승인 기록을 읽을 때는 가중치를 받지 않는다. 원본 다운로드와 모델 실행에는 승인 SHA-256, 승인된 기술 시험 슬롯 `SLOT.json`, Colab 전용 경로가 필요하다. 슬롯은 SHA-256, `smoke_only`, E01 분리 여부, GPU 예산, 만료 시각을 확인한다. 지식표 정본, 앱, 프로젝트의 공용 의존성은 이 과정에서 수정하지 않는다.

수동 Colab 노트북을 만들어 T4 GPU에서 모든 셀을 실행한다. 노트북은 사전 승인 기록을 게시한 뒤 세 모델의 파일을 받아 SHA-256을 대조하며, 두 생성 후보는 합성 입력으로 2-step LoRA를 수행해 병합한다. 후보 하나에서 실패하면 원인을 기록하고 다른 후보의 시험은 계속한다.

자체 Q4와 임베딩을 비교한 결과는 새 Drive 실행 폴더에 저장하고 에뮬레이터에서 확인한다. 본학습과 최종 평가에서 합성 시험은 집계하지 않는다.

Report6의 정식 SFT에 필요한 소스 묶음과 승인 파일은 [실행 안내](contracts/report6_v1/README.md)에 정리했다.

수동 노트북은 `python -m llm.build_notebook --drive-work-relative <작업폴더/nova508_work> --out <비공개 새 ipynb>`로 만든다. 코드 commit·파일 해시·모델 revision·개별 승인 원문이 첫 코드 셀에 고정된다. Python 3.11 GPU 환경(torch 2.6 CUDA 12.4)과 converter CPU 환경(torch 2.11)을 분리해 Colab 기본 환경을 보존한다. 실제 노트북은 사용자별 작업 위치를 포함하므로 Git에 넣지 않는다.

`approval inspect`는 승인 기록을 검수한다. `approval download`, `colab_smoke`, `embedding_probe`, `quantize`는 각각 독립 CLI로도 동작한다. `manual_smoke`는 이 단계를 조정하고 새 파일만 Drive 마운트에 게시한다. 기존 파일이 있으면 덮어쓰기 대신 실패한다. 모든 단계의 원시 로그·receipt를 보존하며 모델 채택은 자동으로 하지 않는다.

`android/build.py`는 지정한 런타임 체크아웃과 NDK/CMake로 `llama-completion`과 `llama-embedding`을 빌드한다. `android/run.py`는 이미 연결된 arm64 에뮬레이터에서 실행한다. 원본 SFT, Q4 변환, Android 빌드 기록은 SHA-256으로 연결한다. Mac에 전송하는 모델은 지정한 양자화 폴더에 두며, 전송 파일 합계는 4 GB 이하여야 한다. 에뮬레이터의 기동과 종료는 별도이며 `mobile/`과 연결하지 않는다.

`android/embedding.py`는 같은 합성 EOS 프롬프트와 last pooling·L2 설정으로 Android CPU 벡터를 기록하고 Colab Q4·HF 기준과 각각 비교한다. 승인·원본 수신 receipt·기준/양자화 기록·모델/Android 바이너리의 해시를 먼저 검사한다. 두 실행 조정기는 기기 수신 파일도 sha256으로 대조하고, 성공/실패/timeout의 원시 스트림을 보존하며 이 호출이 만든 UUID 임시 폴더만 정리한다. Colab 원본/병합/F16은 Mac 전송 대상이 아니다. 에뮬레이터 기동은 별도로 허가된 경우에만 외부에서 수행한다.

완료와 통과를 구분한다. Colab `SUMMARY.json`이 생겨도 Android 단계·지식표 v1 확정·QA 사람 검수·본학습·실기기 성능은 별도다. 자연어 근거의 지지 여부는 이 smoke의 정확 필드 대조만으로 입증하지 않는다. `review_form.md`는 이후 지식표/QA 전수 1차·20% 2차 사람 검수의 빈 양식이다.

Colab의 native 실행은 CUDA가 필요하다. 모델 수신 전에 `nvcc`·CUDA build cache·`CUDA0`를 확인하고, 생성/임베딩마다 실제 GPU layer offload를 기록한다. stdout·stderr·종료 코드는 실패 검사 전에 새 파일로 게시한다. 생성 결과는 원본 stdout과 고정 runtime의 EOG 표식만 분리한 텍스트를 모두 보존한다. JSON 내용·fence를 고치는 처리는 없으며 빈 출력/JSON 실패는 별도 상태로 보고한다. Android 경로는 CPU 설정을 유지한다.

`qa_family`는 내장 합성 메타데이터 750개를 나누는 도구다. `python -m llm.qa_family --out <새 폴더>`를 실행하면 사건, 이미지, 촬영 묶음, 설명 변형으로 연결된 항목을 묶고 seed 0으로 525/75/150 분할을 기록한다. 원천 분할과 QA 분할은 따로 기록한다. 시각 선별에서 유래한 가족은 평가에서 제외한다. 이 도구에는 실제 JSONL 수신, QA 생성, 학습 기능이 없다. 지식표 승인 열은 합성 입력용 예시다.

`embedding_compare`는 이미 수집한 합성 벡터와 어휘 전용 토큰 기록을 비교한다. native 실행에서 HF 입력의 명시적 `<|im_end|>` 뒤에 `<|endoftext|>`가 붙는 차이를 확인했다. `python -m llm.build_embedding_notebook --out <새 폴더>`는 조건을 하나씩 바꿔 비교하는 노트북을 로컬에 만든다. 생성 명령에는 설치, 다운로드, Drive 접근이 없다. 노트북을 실행하려면 별도 승인, 자산 SHA-256, 독립 Colab CPU VM이 필요하다. 기존 기술 시험 설정과 Qwen3-VL-2B-Instruct 진단 노트북은 그대로 사용한다. 진단 기록에서 이 모델의 파일 태그는 `vl2b`다.

## 임베딩 비교의 Colab 입력

[노트북 생성기](build_embedding_notebook.py)는 격리된 CPU 런타임의 입력·출력 위치와 승인 JSON을 확인하는 셀을 만듭니다. [비교 실행기](embedding_ablation.py)의 승인 JSON은 E01 자원 분리 여부, 실행 만료 시각, 비교 계획과 자산 목록, 실행 소스의 SHA-256을 묶습니다. 보관된 경로에 남은 회차 이름은 이 런타임의 입력 폴더를 식별합니다. 지문이 다르면 승인받은 실행 사본의 소스와 입력을 다시 확인하세요.

## S1 v0.2 합성 폰 기록

[호출 스키마](contracts/s1_v02/phone_call.v0.2.schema.json)와 [로컬 레코드 스키마](contracts/s1_v02/analysis_local_record.v0.2.schema.json)는 예전 생성기 주석의 호출·차단·기록 단계를 공개 형식으로 설명합니다. Kotlin 구현에서 같은 단계가 어떻게 기록되는지는 [앱의 S1 안내](../mobile/S1.md)에서 확인할 수 있습니다.

기대값 소스의 `gate G5`는 입력 검증에서 호출이 막혔을 때 남기는 로컬 기록의 규칙이다. 생성 시도는 없으며, 호출·요청·스냅숏 가운데 검증기에 실제로 건넨 바이트만 각 항목의 증거로 참조한다. 기기에 저장한 이벤트 원본은 별도 항목에 기록한다. 레코드 스키마의 `C's trusted state`는 요청과 이벤트 ID 등을 대조하는 데 쓰는 호스트 앱의 세션 상태를 뜻한다. [합성 기대값 소스](s1_phone_expect_v02.py) · [로컬 기록 스키마](contracts/s1_v02/analysis_local_record.v0.2.schema.json)

`report 19`가 붙은 두 사례는 기록의 이벤트 ID를 대조하려고 저장 원본을 다시 읽는 과정에서도 실패한다. 너무 긴 숫자 토큰은 `INVALID_JSON`, 중복 키는 `DUPLICATE_JSON_KEY`가 되며 두 실패 단계는 모두 `parse`다. 정수 경계 사례의 `D canonical`은 서버의 독립 JSON 정규화 결과를 가리킨다. 합성 자료 생성기는 그 결과를 손으로 만든 폰 기대값과 별도 칸에 기록한다. [합성 자료 생성기](s1_phone_goldens_v02.py)

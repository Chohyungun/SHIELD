# 경량 언어모델 기술 smoke

기본 동작은 오프라인이다. import·시험·승인 기록 검수는 가중치를 받지 않는다. 원본 다운로드와 모델 실행은 승인 해시·유효한 smoke 슬롯·Colab 전용 경로 확인 후에만 가능하다. 지식표 정본·앱·프로젝트 루트 의존성은 수정하지 않는다.

실행 흐름은 수동 Colab 노트북 생성 → 사용자가 T4 GPU/모두 실행 → 사전 승인 기록 게시 → 세 모델의 고정 파일 수신/해시 검사 → 두 생성 후보의 합성 2-step LoRA/병합 → 자체 Q4와 임베딩 비교 → 새 Drive 실행 폴더에 게시 → 에뮬레이터 확인이다. 한 후보의 SFT가 실패해도 다른 후보를 시험하고 실패를 기록한다. 합성 smoke를 본학습 1회나 최종 평가에 합산하지 않는다.

수동 노트북은 `python -m llm.build_notebook --drive-work-relative <작업폴더/nova508_work> --out <비공개 새 ipynb>`로 만든다. 코드 commit·파일 해시·모델 revision·개별 승인 원문이 첫 코드 셀에 고정된다. Python 3.11 GPU 환경(torch 2.6 CUDA 12.4)과 converter CPU 환경(torch 2.11)을 분리해 Colab 기본 환경을 보존한다. 실제 노트북은 사용자별 작업 위치를 포함하므로 Git에 넣지 않는다.

`approval inspect`는 승인 기록을 검수한다. `approval download`, `colab_smoke`, `embedding_probe`, `quantize`는 각각 독립 CLI로도 동작한다. `manual_smoke`는 이 단계를 조정하고 새 파일만 Drive 마운트에 게시한다. 기존 파일이 있으면 덮어쓰기 대신 실패한다. 모든 단계의 원시 로그·receipt를 보존하며 모델 채택은 자동으로 하지 않는다.

`android/build.py`는 정확한 runtime checkout과 NDK/CMake로 `llama-completion`·`llama-embedding`을 빌드한다. `android/run.py`는 이미 연결된 arm64 에뮬레이터만 사용하며 원본 SFT→Q4→Android 빌드 기록을 해시로 연결한다. Mac 전송 모델은 지정된 양자화 산출물 폴더 안에 있어야 하며 실제 파일 합계 4 GB 한도를 검사한다. 에뮬레이터 기동·종료나 `mobile/` 연결은 하지 않는다.

`android/embedding.py`는 같은 합성 EOS 프롬프트와 last pooling·L2 설정으로 Android CPU 벡터를 기록하고 Colab Q4·HF 기준과 각각 비교한다. 승인·원본 수신 receipt·기준/양자화 기록·모델/Android 바이너리의 해시를 먼저 검사한다. 두 실행 조정기는 기기 수신 파일도 sha256으로 대조하고, 성공/실패/timeout의 원시 스트림을 보존하며 이 호출이 만든 UUID 임시 폴더만 정리한다. Colab 원본/병합/F16은 Mac 전송 대상이 아니다. 에뮬레이터 기동은 별도로 허가된 경우에만 외부에서 수행한다.

완료와 통과를 구분한다. Colab `SUMMARY.json`이 생겨도 Android 단계·지식표 v1 확정·QA 사람 검수·본학습·실기기 성능은 별도다. 자연어 근거의 지지 여부는 이 smoke의 정확 필드 대조만으로 입증하지 않는다. `review_form.md`는 이후 지식표/QA 전수 1차·20% 2차 사람 검수의 빈 양식이다.

수동 노트북 개정 2는 Colab native 실행을 CUDA 필수로 한다. 모델 수신 전에 `nvcc`·CUDA build cache·`CUDA0`를 확인하고, 생성/임베딩마다 실제 GPU layer offload를 기록한다. stdout·stderr·종료 코드는 실패 검사 전에 새 파일로 게시한다. 생성 결과는 원본 stdout과 고정 runtime의 EOG 표식만 분리한 텍스트를 모두 보존한다. JSON 내용·fence를 고치는 처리는 없으며 빈 출력/JSON 실패는 별도 상태로 보고한다. Android 경로는 CPU 설정을 유지한다.

1111a의 `qa_family`는 내장 합성 메타데이터 750개만 받는 별도 CLI다. `python -m llm.qa_family --out <새 폴더>`로 사건·이미지·촬영 묶음·설명 변형의 연결 성분과 seed 0의 525/75/150 분할을 기록한다. 원천 분할과 QA 분할을 따로 보존하며 V 가족은 평가에 넣지 않는다. 실제 JSONL 수신·QA 생성·학습 경로는 없다. K 승인표 열은 가정이며 실제 승인표가 아니다.

`embedding_compare`는 기존 합성 벡터·어휘 전용 토큰 기록만 재집계한다. HF 입력의 명시적 `<|im_end|>` 뒤에 native가 `<|endoftext|>`를 추가한 차이를 확인했다. `python -m llm.build_embedding_notebook --out <새 폴더>`는 이 차이를 비롯한 한 요인씩의 대조 노트북만 로컬에 만든다. 노트북은 별도 실행 게이트·자산 해시·독립 Colab CPU VM이 필요하다. 설치·다운로드·Drive 접근은 수행하지 않는다. 기존 smoke 설정과 vl2b 진단 노트북은 바꾸지 않는다.

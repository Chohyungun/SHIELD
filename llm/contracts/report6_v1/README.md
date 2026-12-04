# Report6 v1 실모델 호출과 SFT 실행

공통 계약 SHA-256 `c83b5c384a5829e4a29ca781b77354a4c8742680434430774674cb3ff4a87ec0`. 앱 호출은 [phone_call.v1](phone_call.v1.schema.json), 전송 가능한 운영 결과는 [explanation.v1](explanation.v1.schema.json)을 쓴다. 기존 S1 합성 프로필과 별도의 E02 두 클래스용 진입점이다.

2026-11-30 생성 모델 전환은 [Qwen3.5-2B 고정 안내](QWEN35.md)를 따른다. 아래 과거 리허설 경로의 1.7B 실행 기록은 이력이다.

정식 학습을 재현하려면 당시 승인한 소스 묶음과 학습 데이터, 모델·런타임 승인 파일을 별도로 확보해야 한다. 문헌 추출에는 사용 권한을 확인한 입력이 따로 필요하다. 공개 예제와 새 Linux 학습 경로는 [설명 모델과 평가 실행 문서](../../../docs/LANGUAGE_MODELS.md)를 따른다.

## 정식 학습에 쓴 고정 소스

정식 학습의 당시 Colab 시작 셀은 승인한 소스 ZIP을 확인한다. ZIP을 푼 루트에는 `SOURCE_COMMIT`과 `configs/llm/report6_cell_inputs.sha256`이 있다. Git 체크아웃을 쓰는 worker는 `SOURCE_COMMIT` 대신 추적 파일에 변경이 없는 `HEAD`를 확인한다. `RUN_CONFIG.json`의 `source_commit`과 `source_manifest_sha256`에는 승인된 실행 소스의 커밋과 파일 목록 자체의 SHA-256을 넣는다. 셀과 worker는 목록에 적힌 각 파일도 소스 루트에서 찾아 대조한다. [보관한 Colab 시작 셀](https://github.com/Chohyungun/SHIELD/blob/a26cf2b75f3667a0323617a122942465487357be/colab/report-sft/f-formal-bootstrap.py)

별도로 받은 승인 파일은 같은 소스 루트 아래 `configs/llm/approvals/text35_2b.json`과 `configs/llm/approvals/runtime_report6_qwen35.json`에 있어야 한다. 두 파일의 SHA-256은 고정 목록과 각각 `RUN_CONFIG.json`의 `base_approval_sha256`, `runtime_approval_sha256`에도 맞아야 한다.

공개 트리의 [파일 목록](../../../configs/llm/report6_cell_inputs.sha256)은 과거 실행에서 확인한 경로와 지문을 읽는 데 쓸 수 있다. 공개 체크아웃에는 승인 파일 두 개가 빠져 있고 일부 소스 바이트도 달라, 승인 파일만 보태서 `L1_SOURCE`로 지정하면 검사를 통과하지 못한다. 소스 묶음에 들어 있던 원본 목록을 사용한다.

## 리허설과 정식 학습

1. 승인한 실행 소스를 Colab의 새 디렉터리에 푼다. 학습은 Python 3.11~3.13과 `llm/requirements-report6-train.txt`를 쓰고, 변환은 `llm/requirements-report6-convert.txt`를 쓰는 별도 환경에서 실행한다.
2. `DATASET.json`, `train.jsonl`, `validation.jsonl` 세 파일을 별도 입력 폴더에 둔다. 리허설과 정식은 같은 셀이 읽는 데이터 원장으로 구분한다. 리허설은 `rehearsal-*` 실행 ID, 300/50, 1 epoch 기본(2 선택 가능), Qwen3.5-2B LoRA r16, 19 optimizer step/epoch다. 정식 학습에는 자동 계약 검사를 통과한 학습 525건과 검증 75건을 쓴다. 봉인 150건의 본문은 평가용으로 분리하며 학습에는 그 지문만 전달한다. 학습은 사전 점검 완료를 확인한 뒤 3 epoch·99 step로 실행한다.
3. [설정 예시](../../../configs/llm/report6_run_config.example.json)에서 새 `RUN_CONFIG.json`을 만든다. 소스 커밋과 파일 목록, 데이터 원장, 수신 receipt, 승인 파일의 SHA를 넣는다. 고정 llama.cpp 체크아웃과 `llama-quantize` SHA, 변환 Python 경로도 지정한다. 모델 원본과 수신 receipt는 승인된 Colab 스냅샷을 사용한다. 아래 실행 셀은 다운로드나 환경 설치를 하지 않는다.
4. [L1_SFT_CELL.py](../../L1_SFT_CELL.py)에 `L1_SOURCE`, `L1_PYTHON`, `L1_CONFIG`, `L1_CONFIG_SHA256`을 지정한다. 설정과 파일 지문을 확인하면 worker가 GPU, 디스크 공간, 학습 환경과 350개 또는 600개 전체의 토큰 경계를 점검하고 학습을 시작한다.
5. 결과는 `/content/nova508_l1/<run_id>/` 아래 `adapter/`, `merged/`, `gguf/model-F16.gguf`, `gguf/model-Q4_K_M.gguf`, `PROMPT.json`, `TRAINING.json`, `QUANTIZATION.json`, `SHA256SUMS`에 저장된다. 정식만 미세조정 전 대조 Q4도 변환한다. 리허설은 Run ID, 학습·양자화 원장의 `rehearsal` 표지, 데이터 해시를 계속 보존한다. 완료 파일의 SHA-256을 대조한 뒤 지정된 비공개 결과 폴더에 복사한다.

기존 계획 시간은 정식 학습·검증·저장 1~3시간, 병합·변환 30~60분이다. 리허설 학습 단계는 19 step이며 첫 step과 5 step마다 표시되는 ETA로 확인한다. 기기와 입력 길이에 따라 달라진다. Colab 학습, Gradle 빌드, 실폰 실행은 각각 승인된 환경에서 진행한다.

## 리허설 평가 기록 읽기

`run-e`는 저장된 `rehearsal-20261130e` 실행을 가리킨다. 평가 모듈은 이 실행의 자산과 고정 검증 50행을 대조한다. `L1f_MODEL_READY`는 검증한 병합 BF16 모델과 토크나이저를 준비하고 모델을 CUDA에 올린 뒤, 첫 응답을 생성하기 전에 출력한다. [리허설 평가 모듈](../../report6_rehearsal_eval.py)

소스 주석의 `Q1's v1 envelope`는 별도 채점기에 넘기는 Report6 설명 v1 응답 형식이다. 채점기 파일도 SHA-256을 확인한다. 채점 입력의 `generator.gguf_sha256`에는 Q4 실행이면 GGUF 파일의 SHA-256을, BF16 실행이면 병합 파일 경로와 지문 목록의 SHA-256을 넣는다. [설명 v1 스키마](explanation.v1.schema.json)

분리형 LoRA 비교의 `targets.log`에서 `L1G_ADAPTER_TARGETS N`은 Q4 기본 모델과 어댑터의 호환 검사를 마친 대상 텐서 수다. `check`의 기본값은 186이다. 기본 모델의 어휘, 대상 이름과 개수, LoRA A/B 텐서의 rank 16과 기본 텐서에 맞는 차원, alpha 32를 모두 확인한 뒤 이 값을 기록한다. [어댑터 변환과 검사 모듈](../../report6_ablation_gguf.py)

QLoRA의 [NF4 사전 검사](../../report6_ablation_training.py)는 CUDA 모드에서 BF16을 지원하는 NVIDIA L4를 확인한다. 소형 합성 모델에서 NF4 계층을 확인하고 역전파와 옵티마이저 단계 뒤 LoRA 가중치가 바뀌었는지 검사한다. 결과 JSON을 쓴 뒤 `L1G_NF4_PREFLIGHT_PASS`를 출력한다. 비교 실행기는 `NF4_PREFLIGHT.json`의 경로와 SHA-256을 학습 설정에 전달한다.

## Android 앱 연결

- E02 클래스 맵은 `e02-scratch-flaking-nc2-v1`, 검출 모델은 확정 계약의 TFLite SHA에 고정한다. `mode`는 `production` 또는 `internal_rehearsal`. 요청에는 앱이 계산한 원본 묶음 바이트 SHA-256과 고정 자산 원장 SHA를 넣는다. `verified_scope_ids`는 사람이 확인한 항목의 범위 ID만 허용한다. 정보가 없으면 빈 배열을 전달한다.
- 묶음의 주 표기는 **한 화면 최대 n개**다. 누적은 **누적 관측 n회(같은 결함 반복 관측 포함)** 표시다. 손상 깊이와 개별 물리 결함 개수는 추정하지 않는다. 입력은 검출 요약·대표 프레임 상자 분포·적격 후보 텍스트만 사용한다.
- `llm/android/report6_native.h`의 C ABI를 Android JNI에서 호출한다. 임베딩과 생성은 직렬로 호출하며 각 호출이 모델/컨텍스트를 풀고 반환한다. `cancel`은 앱의 취소/시간제한, `first_token`은 생성 첫 토큰 시각 기록에 연결한다. 반환값 0만 출력이 유효하다. 1은 인자/예산, 2는 취소, 3은 로드/실행 오류, 4는 토큰 한도에서 잘림이다. ABI에 모델은 로컬 검증 파일 경로, 입력은 UTF-8, 출력은 길이와 함께 넘긴다. 앱은 백그라운드 작업으로 실행한다.
- `report6.py`와 `python -m llm.report6_phone invoke`가 같은 호출의 호스트 참조 구현이다. 자산 지문, 묶음 버전·검출 모델·클래스 맵·UUIDv5·바이트 지문을 먼저 확인한다. 모델이 준비되지 않았으면 호출 전 상태를 표시한다. 의미·수치·중복 키 검증 실패 시 `failed`와 빈 설명을 반환한다. 검색 0건의 유보 문장도 실제 모델 출력의 검증을 통과해야 `no_kb_hit`가 된다.
- 리허설 패키지는 검수 전 문헌 문구를 지식표 자산에 싣지 않는다. 패키지의 네 합성 행은 `synthetic_rehearsal_only` 범위를 지정한 연결 시험에서만 검색한다. 없는 범위 시험은 `verified_scope_ids: []`로 보낸다. 리허설 결과는 `{"rehearsal":true,"transport_allowed":false,"explanation":{…}}` 로 로컬 보관한다. 앱 UI의 리허설 표지를 유지하고 USB·서버·Discord 전송 후보 목록에서 제외한다. 정식 자산은 리허설 LoRA와 가중치를 거부한다.

호스트 CLI 도움말의 `L1`은 Report6의 실모델 호출 경로를 가리킨다. `build`는 모델과 검색 자산을 준비하고, `invoke`는 요청과 원본 검출 묶음으로 설명을 생성한다. `probe`는 아래 정식 검증 사례에서 F16과 Q4를 비교한다. `L1 실모델 호출의 요청/자산 핀 불일치`가 나오면 요청 필드 집합과 UUID 표기, 호출 스키마 버전과 모드, 자산 원장·검출 모델·원본 묶음의 SHA-256, 클래스 맵 버전을 먼저 대조한다. [호스트 CLI](../../report6_phone.py)

호스트 빌드 예시

```sh
cmake -S llm/android -B /tmp/nova508-report6-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SOURCE=/path/to/pinned/llama.cpp
cmake --build /tmp/nova508-report6-host --target nova508-report6
```

Android는 앱의 Gradle/JNI에서 동일 CMake 타깃을 `arm64-v8a`로 연결한다. 호스트 도우미의 자산 빌드 예시

```sh
python -m llm.report6_phone build --internal-rehearsal \
  --native /path/to/nova508-report6 --native-sha256 "$NATIVE_SHA" \
  --training "$RUN/TRAINING.json" --training-sha256 "$TRAIN_SHA" \
  --quantization "$RUN/QUANTIZATION.json" --quantization-sha256 "$QUANT_SHA" \
  --generation "$RUN/gguf/model-Q4_K_M.gguf" --prompt "$RUN/PROMPT.json" \
  --embedding /path/to/approved/embedding-Q4_K_M.gguf --out /path/to/new/rehearsal-assets
```

정식은 `--knowledge`, `--knowledge-permissions`와 그 SHA, 검증 검색 원장의 SHA 및 `--minimum`을 추가한다. 승인 원장의 `entries[entry_id]`에는 `review: "O"`, `reviewed_by`, `reviewed_at`, `rights_ref`, `scope_id`, `sft`, `embedding`, `private_apk`가 필요하다. 승인 YAML SHA는 `knowledge_sha256`으로 고정한다. 목적별 Boolean은 사람의 결정과 권리 증빙을 반영한다.

## 지식 ID와 검색 검증

문헌 추출에는 사용 권한을 확인한 PDF 폴더와 별도 문헌 목록이 필요합니다. 추출 스크립트에 `NOVA508_DRIVE_PROJECT`, `NOVA508_CORPUS_DOCUMENTS`, `NOVA508_CORPUS_OUTPUT`을 지정하세요. 검수표 변환의 `--server-source`에는 서버 코드가 있는 공개 클론을 지정할 수 있습니다. 검색 기준 검증에는 승인한 데이터 원장의 `--dataset-sha256`과 `--validation-rows`를 지정합니다.

ID는 YAML 로더에서 정규화한 배열 `[category_id, kind, doc_id, page, section, scope, text]`에 UTF-8 공백 없는 JSON과 SHA-256을 적용한 값이다. 선택 절은 JSON null을 쓰며 Unicode 코드 포인트와 문자열 안 공백을 보존한다. [시험 벡터](entry_id_vectors.v1.json)에는 한글, 빠진 절, 인용부호, 줄바꿈 및 합성형 Unicode를 포함했다.

`entries.json`의 ID 오름차순에 `vectors.f32`의 1,024차원 little-endian 행을 대응시킨다. 승인 Qwen3-Embedding-0.6B Q4는 지정 SHA로 고정한다. 말단 토큰 151645를 한 번 붙인 뒤 last pooling·L2를 적용한다. 폰은 클래스·범위로 먼저 줄인 뒤 코사인 전수 비교로 클래스·종류별 한 행을 선택한다. 생성 프로필은 비사고 Qwen ChatML, 문맥 2,048, 입력 1,536/출력 512, greedy다.

`python -m llm.report6_phone probe`는 **정식 검증셋**에서 4유형별 고정 3개를 선택해 F16/Q4의 최초 출력, 근거 ID, 금지 주장 패턴 및 지연을 기록한다. RQ3의 블라인드 4군 평가와 실폰 TTFT/PSS는 별도로 측정한다. 독립 RQ3 평가 자료는 Colab 학습 입력 폴더에 넣지 않는다.

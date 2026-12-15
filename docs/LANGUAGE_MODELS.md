# 설명 모델과 평가를 터미널에서 실행하기

공개 체크아웃에서는 문헌 추출과 합성 문답 생성, 라벨 검증, 작은 모델의 LoRA 학습, 블라인드 평가 순서 생성, 기존 평가 결과 집계를 실행할 수 있습니다. 보고서에 쓰인 원문, 검수 원장, 정식 SFT 입력과 봉인 평가셋, 학습 가중치는 이용 범위에 따라 별도로 관리합니다.

## 공개 예제로 문답 750건 확인

Python 3.11과 `uv`가 있는 컴퓨터에서 저장소 루트로 이동합니다.

```bash
uv run --locked --extra language python -m llm.report6_local smoke-data --out .scratch/report6-example
uv run --locked --extra language python -m llm_eval.score \
  --schema llm/contracts/report6_v1/explanation.v1.schema.json \
  .scratch/report6-example/sealed_example/sealed.contract-input.jsonl
```

첫 명령은 이 저장소에서 만든 가상의 근거 4개로 문답 750건을 생성합니다. 두 번째 명령은 예제 봉인 분할 150건의 라벨을 독립 채점기로 다시 확인합니다. `SMOKE.json`에 분할별 파일 지문과 검사 건수가 나옵니다. 학습·검증은 `training/`, 예제 봉인 분할은 `sealed_example/`에 저장됩니다. 같은 출력 경로에 다시 쓰지 않으므로 재실행할 때 새 폴더를 지정하세요.

| 분할 | 관찰 | 근거 연결 | 유보 | 요청 거절 | 합계 |
|---|---:|---:|---:|---:|---:|
| 학습 | 210 | 105 | 105 | 105 | 525 |
| 검증 | 30 | 15 | 15 | 15 | 75 |
| 봉인 예제 | 60 | 30 | 30 | 30 | 150 |

검사는 정해진 입력에서 만든 라벨을 대상으로 합니다. 생성 모델을 호출하지 않습니다. 공개 예제의 지문과 점수는 정식 SFT 입력 및 정식 봉인 채점 결과와 구분합니다. [분할과 문답 생성기](../llm/report6_data.py) · [자동 채점기](../llm_eval/score.py)

## 권한을 확보한 문헌에서 시작할 때

텍스트 PDF 하나를 로컬에서 시험하려면 Poppler의 `pdftotext`, `pdftoppm`을 준비합니다. `--pages`에는 지정한 PDF의 실제 페이지 수를 넣습니다. 스캔 PDF는 PDF 경로와 페이지 번호를 인자로 받는 로컬 OCR 실행 파일을 `--ocr`로 지정할 수 있습니다.

```bash
mkdir -p .scratch
uv run --locked --extra language python -m llm.report6_local extract-pdf \
  --pdf /path/to/authorized.pdf --document-id LOCAL-01 --pages 1 \
  --out .scratch/local-chunks.json
```

출력에는 PDF 쪽 번호, 인쇄 쪽 번호를 읽을 수 있는 경우 해당 번호, 문단 조각과 추출 방식이 들어갑니다. 문헌 추출 직후의 조각은 미검수 상태입니다. 원인·조치 후보로 사용하려면 적용 대상과 조건, 원문 내용, 사용 권한을 확인하고 채택·제외 결정을 기록합니다. 과거 34개 PDF 배치 추출은 별도 문헌 인벤토리와 파일 지문을 읽습니다. 이 인벤토리는 배포하지 않습니다. [문헌 추출과 검색 인덱스 코드](../llm/report6_corpus.py)

검수 대상 표가 있으면 아래 명령으로 외부 통신 없이 DeepSeek 검토 계획을 점검할 수 있습니다. 팀의 정식 문답을 만드는 도구는 특정 입력 파일들의 SHA-256과 보호된 E02 인벤토리를 검사한 뒤에만 실행합니다. 채택 88행과 제외 22행의 당시 원장, 팀 검토 목록, B 채점기와 E02 동결 인벤토리가 필요합니다. 초안 경로와 정식 동결 경로의 입력을 구분합니다. [검토 계획 도구](../llm_eval/deepseek_review.py) · [정식 v1 데이터 생성기](../llm/report6_formal_v1.py)

```bash
uv run --locked --extra language python -m llm_eval.deepseek_review /path/to/approved_review_rows.csv \
  --kind knowledge --out .scratch/review-plan
uv run --locked --extra language python -m llm.report6_formal_v1 --help
```

## LoRA 학습 환경 확인

다음 명령은 작은 무작위 초기화 Qwen3.5를 CPU에 올리고 LoRA를 한 스텝 학습합니다. 저장한 어댑터를 다시 열어 가중치가 일치하는지 확인한 뒤 병합합니다. 모델 체크포인트나 계정은 필요 없습니다.

```bash
uv venv --python 3.11 .scratch/report6-train
uv pip install --python .scratch/report6-train/bin/python -r llm/requirements-report6-train.txt
.scratch/report6-train/bin/python -m llm.report6_training --device cpu \
  --package-receipt .scratch/report6-packages.json --result .scratch/report6-tiny-lora.json
```

Mac ARM64에서 이 과정이 완료됐습니다. 어댑터 대상 15개와 텐서 30개를 검사했습니다. GPU의 정식 2B 학습과 휴대폰 생성 지연은 이 시험으로 측정하지 않습니다. [고정 모델·토크나이저·GGUF 조건](../llm/contracts/report6_v1/QWEN35.md)

## 승인된 입력으로 GPU 학습

학습은 Linux CUDA와 GPU 가용 메모리 12 GiB 이상, 변환까지 포함한 작업 루트의 여유 20 GiB 이상을 요구합니다. 고정 구성은 Python 3.11~3.13과 PyTorch 2.10.0 CUDA 12.8입니다. 아래 예시는 Python 3.11을 사용합니다. 학습과 CPU 변환 환경을 분리합니다.

```bash
uv venv --python 3.11 .scratch/report6-cuda
uv pip install --python .scratch/report6-cuda/bin/python \
  --index https://download.pytorch.org/whl/cu128 'torch==2.10.0' 'torchvision==0.25.0'
uv pip install --python .scratch/report6-cuda/bin/python -r llm/requirements-report6-train.txt
uv venv --python 3.11 .scratch/report6-converter
uv pip install --python .scratch/report6-converter/bin/python \
  --index https://download.pytorch.org/whl/cpu 'torch==2.10.0' 'torchvision==0.25.0'
uv pip install --python .scratch/report6-converter/bin/python -r llm/requirements-report6-convert.txt
```

로컬 작업 루트에는 가중치가 들어 있는 승인된 기존 Qwen 스냅샷과 완료 원장을 준비합니다. 정식 모드의 `DATASET.json`에는 `train.jsonl` 525건과 `validation.jsonl` 75건의 지문을 적습니다. 봉인 150건은 본문 대신 지문만 학습 원장으로 넘깁니다. 승인된 llama.cpp 체크아웃과 CPU `llama-quantize`를 준비한 뒤 파일 지문을 대조합니다. 모델·런타임 승인 파일은 `configs/llm/approvals/`에 두며 과거 소스 목록과 승인 파일은 [정식 학습 계약](../llm/contracts/report6_v1/README.md)에서 확인합니다.

새 로컬 작업의 경우 검토한 체크아웃을 커밋한 뒤 `pin-source`로 기존 필수 파일의 SHA-256 목록을 만들 수 있습니다. 생성된 소스 목록은 검토용이며 승인 자체를 부여하지 않습니다. `RUN_CONFIG.json`에는 승인한 목록의 SHA-256, 해당 Git 커밋, 두 승인 파일의 SHA-256과 이 컴퓨터의 절대 경로를 기록합니다. [실행 설정 키 예시](../configs/llm/report6_run_config.example.json)

```bash
uv run --locked --extra language python -m llm.report6_local pin-source \
  --out /path/to/work/local-source.sha256
.scratch/report6-cuda/bin/python -m llm.report6_sft \
  --work-root /path/to/work --source-manifest /path/to/work/local-source.sha256 \
  --config /path/to/work/RUN_CONFIG.json --sha256 APPROVED_CONFIG_SHA256 --check-only
```

검사를 통과한 환경에서 `--check-only`를 빼면 작업 루트의 `runs/<run_id>`에 어댑터, 병합 모델, GGUF 및 학습·양자화 원장이 생성됩니다. 같은 실행 ID가 있으면 중단합니다. 기존 Colab 실행을 바이트 단위로 재현할 때는 당시 소스 ZIP, 승인 목록, 가중치와 데이터 원장을 사용합니다. 현재 체크아웃은 새 로컬 실행용입니다.

| 방법 | 실행 조건과 확인 방법 |
|---|---|
| LoRA | 기본 worker 경로. 정식 3 epoch는 99 optimizer step이다. CPU 작은 모델에서 업데이트·저장·재로드·병합까지 확인했다. |
| QLoRA | `ablation_method: qlora`와 승인된 고정 정식 데이터 지문을 사용한다. L4 BF16, `bitsandbytes==0.49.2`, NF4 이중 양자화 preflight 원장이 필요하다. `python -m llm.report6_ablation_training --qlora-preflight /path/to/work/NF4.json --device cuda`를 해당 CUDA 가상환경에서 실행한다. |
| CAR-LoRA | `ablation_method: carlora`와 같은 고정 데이터 및 L4 BF16 비교 조건을 사용한다. 학습 중 동결한 원본에서 압축 왕복을 다시 계산한다. 작은 CPU 텐서의 압축 오차와 복원을 별도 테스트로 확인했다. |

별도 어댑터 기준 모델과 병합 모델 비교는 `python -m llm.report6_ablation_eval --help`에서 실행할 수 있습니다. `evaluate`는 고정 검증 75건, B 채점기, 근거 컨텍스트, 학습 산출물을 필요로 합니다. `compare`는 이미 만들어진 채점 영수증을 모읍니다. 공개 확인에서는 정식 GPU 세 방식의 전체 학습을 다시 돌리지 않았습니다. [당시 Colab 실행 이력](https://github.com/Chohyungun/SHIELD/tree/a26cf2b75f3667a0323617a122942465487357be/colab/report-sft)

## 보고서 블라인드 평가

```bash
mkdir -p .scratch/rq3-example
uv run --locked --extra language python -m rq3_eval --root .scratch/rq3-example plan-blind --synthetic
```

공개 스케줄 예제는 합성 보고서 60개와 추가 합성 질의 90개로 두 평가자의 블라인드 평가 순서를 만듭니다. 보고서 60개는 고정 서식, 기본 모델, RAG, RAG+SFT 네 방식입니다. 추가 질의에서 고정 서식에 해당하는 칸을 실제 읽기에는 배정하지 않아 평가자마다 510개가 나옵니다. 생성된 전체 계획의 `decode`에는 방식 배정이 있으므로 평가자에게는 `public`만 전달합니다. 이 명령은 보고서 생성이나 사람 점수를 채우지 않습니다.

팀의 정식 보고서 평가는 동일 검사 60건과 고정된 문헌 스냅샷, 사람의 블라인드 평가 점수가 필요합니다. 자동 채점 계획은 `python -m llm_eval.deepseek_judge --contexts /path/to/contexts.jsonl --outputs /path/to/outputs.jsonl plan`, 기존 결과 집계는 `python -m llm_eval.judge_report --help`에서 확인합니다. `plan`은 외부 호출 없이 준비 건수를 확인합니다. [RQ3 코드와 과거 원장 조건](../rq3_eval/README.md)

## 시각 선별 원장과 기존 결과 확인

```bash
uv run --locked python -m vlm scope /path/to/scope.json
uv run --locked python -m vlm verify-ledger /path/to/events.jsonl \
  --chain CHAIN --campaign CAMPAIGN --reserve-usd RESERVED_PER_ITEM
uv run --locked python -m vlm summarize /path/to/diagnostic-table.json \
  --planned PLANNED_COUNT --reserve-usd RESERVED_PER_ITEM
```

`scope.json`은 `selection`, `holdout`, `population`, `collected`, `engine`을 한 JSON 객체에 담습니다. `scope`는 키, 묶음, 이미지 해시 및 CRC가 보호 분할과 겹치는지 확인한 뒤 건수만 출력합니다. `verify-ledger`는 수집한 이벤트 JSONL의 순서·지문·예약과 결과 연결을 확인합니다. `summarize`는 `nova508-diag-pilot-table-v1`의 기존 행에서 구조 준수, 금지 주장, 호출 수와 예약 비용을 집계합니다. 입력한 값은 기존 원장의 조건을 사용합니다. 세 명령 모두 이미지와 API에 접근하지 않습니다. 당시 유료 실행에는 별도 Drive 범위와 승인된 원장, 모델 응답이 필요했습니다. [시각 선별 이력](https://github.com/Chohyungun/SHIELD/tree/a26cf2b75f3667a0323617a122942465487357be/colab/visual-screening) · [초기 언어모델 진단 재개 기록](https://github.com/Chohyungun/SHIELD/tree/a26cf2b75f3667a0323617a122942465487357be/colab/language-model-recovery)

## 테스트

```bash
uv run --locked --extra dev --extra language --extra server python -m pytest -q tests/llm tests/llm_eval tests/vlm
```

가중치나 PyTorch가 필요한 경우에는 해당 환경이 없으면 건너뛰는 테스트가 있습니다. 위의 작은 모델 학습은 별도 고정 가상환경에서 실행합니다.

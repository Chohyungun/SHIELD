# 터미널에서 검출 학습과 평가 실행

Colab 없이 저장소 루트에서 실행합니다. 아래 첫 절은 공개 합성 이미지로 Local, Pooled, FedAvg와 공통 검증을 끝까지 확인합니다. 다음 두 절은 승인된 E02 자료와 별도 실선박 GPU 재학습에 필요한 입력을 설명합니다.

## 공개 합성 이미지로 CPU 점검

Python 3.11과 `uv`가 필요합니다. Linux에서 Fedora/Ubuntu 등 배포판이 OpenCV의 `libGL.so.1`을 별도로 제공하면 해당 시스템 패키지를 설치하세요. 컨테이너에서 FedAvg를 실행할 때는 Ray에 여유가 있도록 공유 메모리를 384MiB 이상으로 설정합니다. GPU 드라이버와 사전학습 가중치는 이 점검에서 필요하지 않습니다.

```bash
uv sync --locked --extra detection --extra fl
bash scripts/detector-demo.sh .scratch/first-run
```

<details>
<summary>개별 명령 보기</summary>

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p .scratch
export YOLO_CONFIG_DIR="$PWD/.scratch/yolo"
uv run --no-sync python -m data.prepare fixture --out .scratch/detector-data

work=.scratch/detector-cpu
data=.scratch/detector-data/training
configs=(--config configs/train/base.yaml
         --config configs/train/e02_v1.yaml
         --config configs/train/e02_terminal_smoke.yaml)

for silo in s1 s2 s3; do
  uv run --no-sync python -m training.run "${configs[@]}" \
    --set arm=local --set "local_silo=$silo" \
    --data "$data" --work "$work" --run-id "local-$silo"
done
uv run --no-sync python -m training.run "${configs[@]}" \
  --data "$data" --work "$work" --run-id pooled
uv run --no-sync python -m fl.simulate "${configs[@]}" --set arm=fedavg \
  --data "$data" --work "$work" --run-id fedavg

uv run --no-sync python -m training.detector_val --data "$data" --work "$work" \
  --run-id local-s1 --run-id local-s2 --run-id local-s3 \
  --run-id pooled --run-id fedavg --out "$work/val-comparison.json"
```

</details>

위 블록은 Bash입니다. 기본 잠금 파일의 Linux PyTorch가 CUDA 라이브러리를 함께 설치하는 환경에서는 아래 CPU 전용 가상환경을 선택할 수 있습니다. 이 경우 같은 블록의 `uv run --no-sync python`을 가상환경의 `python`으로 바꿉니다. 이는 PyTorch 및 라이브러리 핵심 버전을 고정하는 대체 설치이며 전체 잠금 파일과는 다릅니다.

```bash
python3.11 -m venv .venv-detector-cpu
. .venv-detector-cpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.1 torchvision==0.29.1
python -m pip install ultralytics==8.4.184 pycocotools==2.0.11 \
  omegaconf==2.4.0 pydantic==2.14.1 'flwr[simulation]==1.42.0' \
  pyyaml==6.0.3 pillow==13.0.0 numpy==2.4.6 psutil==7.2.2 \
  opencv-python==5.0.0.93 pandas==3.1.0 matplotlib==3.11.2 tqdm==4.70.1 rich==14.3.4
```

데이터 준비 단계는 `classes.yaml`, `subset_images.csv`, `annotations.jsonl`, `COMPLETE`와 사진을 해시로 확인해 `training/`에 풉니다. `noniid`의 `s1/s2/s3`에서 긁힘 302와 도막떨어짐 303을 각각 검출 클래스 0, 1로 사용합니다. 정상 101은 상자가 없는 배경입니다. 같은 촬영 그룹은 두 분할에 걸치지 않습니다. 입력 구조와 사용자 데이터 준비는 [데이터 실행 가이드](DATA_PREPARATION.md)를 따르세요.

- **Local**은 한 사일로의 이미지만 학습합니다. **Pooled**는 세 사일로 이미지를 한 모델에 모아 학습합니다. **FedAvg**는 같은 초기 모델을 세 클라이언트로 보내고 각 클라이언트의 고유 학습 이미지 수로 업데이트의 가중평균을 구합니다. 한 라운드당 각 클라이언트는 1 epoch를 학습합니다. 집계는 로컬 Flower/Ray 시뮬레이션입니다.
- 학습 기록은 `$work/runs/<id>/result.json`, `metrics_round_0001.json`, `$work/checkpoints/<id>/round_0001.pt`를 사용합니다. 완료한 ID는 보존됩니다. 실험을 다시 할 때 새 작업 디렉터리나 ID를 지정하세요.
- `detector_val`은 보고용 체크포인트의 해시, 데이터와 분할, 초기 모델과 공통 학습 설정을 확인한 다음 다섯 모델을 모두 **같은 세 사일로의 검증 이미지**에 채점합니다. 보고서에는 사일로별 COCO mAP50, mAP50–95, 운영 임계값의 재현율과 정상 이미지당 오탐, 사일로별 mAP50–95 평균이 들어갑니다. 정답 상자가 없는 사일로의 mAP는 비워 두고 평균에서 제외합니다. 64×64, 임의 초기화, 1라운드 점검의 지표로 현장 성능을 판단할 수 없습니다.

Linux ARM64에서 합성 학습 48장, 검증 14장으로 세 Local 모델과 Pooled·FedAvg 모델을 학습하고, 다섯 모델을 같은 14장에 채점했습니다. FedAvg는 세 클라이언트가 모두 참여했습니다.

## Colab E02v2와 같은 승인 자료로 실행

`configs/train/e02_v1.yaml`의 640px YOLO11n·5 epoch×20라운드는 기본 E02 설정입니다. 실제 후기 Colab의 `g` 계열은 **YOLO11s·640px·BF16 AMP·mosaic 1.0·마지막 40 epoch 해제**와 E02v2 노이즈/EMA를 사용했습니다. `k` 계열은 960px이고, `m`의 mosaic 제거, `p_revised`의 YOLO11m, seed 및 박스 가중치 변형은 별도 실행입니다. 앞의 CPU 설정을 이 기록에 대입할 수 없습니다.

승인된 동일한 E02v2 subset·가중치와 코드 스냅샷을 제공할 수 있다면 Colab 셀에서 호출했던 모듈을 Linux에서 직접 실행할 수 있습니다. 작업 위치는 로컬 디렉터리입니다. 필요한 항목은 다음과 같습니다.

- `WORK/subsets/e02_v2_20261129a`의 봉인된 subset과 그 참조 shard, `WORK/approvals/e02v2_demo_interim_20261129.json`의 train/val 승인
- `WORK/approvals/e02v2_pretrained_20261129.json`의 가중치 핀과 `WORK/e02v2/status/pretrained_yolo11s.json` 다운로드 영수증 및 완료 표지
- `SCRATCH/weights/yolo11s.pt`의 동일 입력 가중치와 BF16을 지원하는 H100, A100 또는 L4
- 실행별 원래 코드 스냅샷의 checkout. 최신 checkout으로 새 결과를 만들 수 있지만 보존된 수치의 재현 여부는 원래 스냅샷으로 따로 검증해야 합니다.

```bash
# WORK는 승인된 로컬 자료의 루트, SCRATCH는 로컬 임시 작업 폴더입니다.
: "${WORK:?set WORK}" "${SCRATCH:?set SCRATCH}"
mkdir -p "$SCRATCH"
commit=$(git rev-parse HEAD)
common=(--work "$WORK" --vm "$SCRATCH" --code "$PWD" --commit "$commit"
        --arch yolo11s --imgsz 640 --precision amp_bf16 --mosaic 1.0
        --mosaic-off-epochs 40)

uv run --no-sync python -m training.e02v2_demo run "${common[@]}" --run-tag g
uv run --no-sync python -m training.e02v2_demo_fedavg run "${common[@]}" --run-tag g
for silo in s1 s2 s3; do
  uv run --no-sync python -m training.e02v2_demo_fedavg run "${common[@]}" \
    --silos "$silo" --run-tag "local_$silo"
done

# 같은 승인된 val에서 운영 임계값을 비교합니다.
for family in demo_interim demo_interim_fedavg; do
  uv run --no-sync python -m training.e02v2_demo_sweep \
    --work "$WORK" --vm "$SCRATCH" --code "$PWD" --family "$family" --run-tag g
done
for silo in s1 s2 s3; do
  uv run --no-sync python -m training.e02v2_demo_sweep \
    --work "$WORK" --vm "$SCRATCH" --code "$PWD" \
    --family demo_interim_local --run-tag "local_$silo"
done
```

보존 위치는 `WORK/e02v2/<family>/<run-tag>/`입니다. GPU 메모리나 실행 시간에 따라 완료 epoch가 달라질 수 있으므로 영수증의 수치를 확인합니다. 기존 실행 태그가 있으면 복사한 별도 작업 루트에서 재실행하세요. 봉인 test/R0는 공개 점검과 진단에서 열지 않습니다. 별도로 승인되어 동결된 평가를 수행할 때는 당시 코드의 `training.e02v2_demo_test_once`와 `training.e02v2_final_eval`을 원래 허가 및 원장과 함께 사용합니다.

## 별도 실선박 GPU 재학습

이 작업은 E02 세 군 비교와 별도인 YOLO11x 적응 실험입니다. 원래 기록은 입력 1280px, 총 30 epoch, AdamW, 학습률 0.001, cosine 스케줄, AMP, seed 0입니다. 1–15회는 L4에서 batch 4로 완료됐고, 16–30회는 학습 상태를 이어받아 T4에서 batch 2로 완료됐습니다. 실행 노트북 이름이 GPU 모델의 실측 근거가 되지는 않습니다.

```bash
uv sync --locked --extra detection --extra field
```

### 승인 자료를 YOLO 형식으로 준비

E02의 승인 및 참조 shard와, 연구자가 라벨링한 필드 JPEG/TXT ZIP을 직접 제공합니다. ZIP 최상위 폴더는 `field_adapt_1201/`이며, `manifest.json`이 이미지·라벨 상대경로, SHA-256, 크기, 클래스별 박스 수, 출처와 영상 시각을 지정합니다. 준비 명령은 해당 양식의 승인된 원본을 재사용합니다. 새 영상을 자동으로 라벨링하거나 분할하지 않습니다. 동일 영상에서 train/val이 모두 나오면 val 시각이 모든 train 시각보다 뒤인지, 원래 제외된 두 영상이 train/val에 들어오지 않았는지 확인합니다.

```bash
: "${WORK:?approved subset folder tree}" "${SCRATCH:?scratch folder}" "${BASE_APPROVAL:?approval record}"
: "${BASE_SHA:?subset COMPLETE digest}" "${FIELD_ZIP:?approved local field-label ZIP}" "${FIELD_ZIP_SHA:?ZIP SHA-256}"
uv run --no-sync python -m training.field_detector prepare \
  --work "$WORK" --scratch "$SCRATCH" --approval "$BASE_APPROVAL" \
  --subset-id e02_v2_20261129a --subset-complete-sha256 "$BASE_SHA" \
  --field-zip "$FIELD_ZIP" --field-zip-sha256 "$FIELD_ZIP_SHA" --output .scratch/field-data
```

출력은 학습용 `dataset.yaml`, 검증용 `validation.json`, 박스 검사와 보강 비율을 기록한 `prepared.json`입니다. 필드 학습 이미지는 원본을 포함해 장당 최대 4회까지만 사용합니다. 같은 영상의 앞부분과 뒷부분에서 뽑은 사진은 서로 관련된 표본입니다.

### 학습 또는 이어 학습

준비한 로컬 `dataset.yaml`에는 `path`, `train`, `val`, `names`를 둡니다. `train`과 `val`은 준비된 이미지 디렉터리 또는 디렉터리 목록입니다. YOLO 레이블 클래스 순서는 `scratch_302`, `flaking_303`입니다. 기존 기록과 비교하려면 승인된 2,705장 AI Hub train/691장 val에 같은 실선박 보강 학습 36장과 같은 영상의 뒷부분에서 뽑은 검증 14장으로 준비합니다. 기존 실험의 재표집을 포함한 YOLO 입력과 학습용 원본은 공개 저장소에 없습니다. 사용할 데이터의 권리와 분할을 먼저 확인하세요.

```bash
: "${FIELD_DATASET:?dataset.yaml}" "${INITIALIZER:?trusted YOLO11x PT}"
uv run --no-sync python -m training.field_detector train \
  --dataset "$FIELD_DATASET" --weights "$INITIALIZER" \
  --weights-sha256 7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24 \
  --device cuda --batch 4 --output .scratch/field-uninterrupted
```

15회차 이후를 재현할 때는 `--resume`과 함께 당시 epoch 15의 **원본 학습용** 체크포인트를 `--weights`에 지정하고 그 SHA-256을 제공합니다. 이어서 `--results-csv`, `--previous-best`, `--previous-best-sha256`으로 같은 지점의 기록을 제공하고, T4에서 `--batch 2`를 사용합니다. 일반 추론용으로 optimizer/EMA를 제거한 `best.pt`로는 재개할 수 없습니다. PT 파일은 신뢰한 출처의 것만 사용하세요.

### 검증과 일곱 편의 영상

검증 디렉터리는 `validation.json`과 거기서 참조하는 상대경로의 사진을 포함합니다. 인덱스 최상위 키는 `aihub`, `field`이며 두 배열의 항목 형식은 아래와 같습니다. `boxes`는 0부터 시작하는 클래스와 정규화된 YOLO 중심 좌표 및 폭·높이입니다. 배경은 빈 배열입니다.

```json
{"key":"image-001","rel":"images/val_field/image-001.jpg","width":960,"height":444,"boxes":[[0,0.45,0.55,0.10,0.06]]}
```

```bash
: "${FIELD_VAL:?validation directory}" "${BEST:?trained checkpoint}" "${BEST_SHA:?checkpoint SHA-256}"
uv run --no-sync python -m training.field_detector select \
  --weights "$BEST" --weights-sha256 "$BEST_SHA" --device cuda \
  --dataset-root "$FIELD_VAL" --field-val-basis "같은 영상 뒷부분" \
  --output .scratch/field-val.json

: "${VIDEO:?local video path}" "${VIDEO_SHA:?original video SHA-256}"
uv run --no-sync python -m training.field_detector video \
  --weights "$BEST" --weights-sha256 "$BEST_SHA" --device cuda \
  --validation-report .scratch/field-val.json --video "$VIDEO" --video-sha256 "$VIDEO_SHA" \
  --output .scratch/field-video-01.jsonl
```

선택 단계는 전체 화면/타일, TTA, 클래스별 또는 공통 NMS, IoU, confidence를 조합한 168개 설정을 같은 검증 사진에 비교해 하나를 기록합니다. 영상마다 원본 SHA와 출력 이름을 바꿔 같은 정책으로 실행합니다. JSONL에는 모든 프레임 번호, PTS(마이크로초), 원본 가로·세로, 검출 상자가 남습니다. 영상 검출 건수는 라벨이 있는 평가의 mAP나 실제 결함 확정 건수가 아닙니다. Linux CPU에서는 합성 ZIP에서 YOLO 입력을 생성하고, 시간 순서가 뒤집힌 분할을 거부하는지 확인했습니다. 합성 이미지에 168개 설정을 비교하고 MP4 두 프레임의 PTS까지 기록했습니다. 일곱 편의 원본 영상, GPU 성능, 정식 봉인 평가를 재검증하려면 원래 승인 자료와 장치가 필요합니다.

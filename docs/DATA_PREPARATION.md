# 검출 학습 데이터 준비

아래 명령은 저장소 루트에서 실행합니다. Python 3.11과 `uv`가 필요합니다. 처음에는 합성 ZIP으로 원천 사진과 라벨을 대조하고 학습 데이터까지 만듭니다. AI Hub 이용 권한이나 현장 촬영 자료 없이 실행할 수 있습니다.

## 합성 ZIP부터 학습 입력까지

```bash
uv run --locked python -m data.prepare fixture --out .scratch/detector-data
```

| 생성 경로 | 내용 |
|---|---|
| `source/` | 고정 시드로 생성한 합성 JPEG와 AI Hub 양식의 합성 라벨 ZIP |
| `prepared/audit/`, `prepared/manifest/` | 이미지-라벨 대조, 제외·격리 사유, 가상 사일로와 분할 배정, SHA-256 |
| `prepared/pilot/` | 선택한 원본 JPEG와 라벨의 tar 샤드, 이미지 단위 상자 JSONL |
| `prepared/subset/` | 학습용 클래스 맵·상자 JSONL·샤드. `COMPLETE`와 `SHA256SUMS`로 봉인 |
| `training/` | 샤드와 각 JPEG의 해시를 대조해 해제한 `training.run --data` 입력 |
| `yolo/data.yaml` | 동일한 JPEG와 YOLO 라벨이 들어 있는 Ultralytics 입력 |

기본 합성 입력은 JPEG 906장을 만들고, 세 가상 사일로의 학습 48장과 검증 14장을 선택합니다. 스크래치(302)와 도막떨어짐(303)의 상자는 54개입니다. YOLO 클래스는 각각 0과 1입니다. 양품(101)의 라벨 TXT는 비어 있습니다. 합성 파일은 `.scratch` 안에서 관리합니다. 같은 경로를 재사용하려면 새 출력 디렉터리를 지정합니다. YOLO 폴더를 옮기면 `data.yaml`의 `path`도 새 절대 경로로 고칩니다.

같은 데이터를 읽어 학습을 시작하는 명령은 [검출 모델 실행](DETECTOR_RUN.md)에 있습니다.

## AI Hub에서 승인받은 ZIP 준비

1. 본인 계정으로 **선박 도장 품질 측정 데이터**(데이터셋 키 71447)를 신청하고, 이용 승인과 처리 환경에 적용되는 조건을 확인합니다. 승인된 계정으로 웹에서 받거나 공식 `aihubshell`과 자신의 API 키를 사용합니다. [AI Hub 데이터셋과 이용 조건](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=115&dataSetSn=71447&topMenu=) · [공식 Shell 사용법](https://aihub.or.kr/devsport/apishell/list.do)
2. `aihubshell -mode l -datasetkey 71447`로 파일 목록을 확인합니다. 내려받을 원천과 라벨 파일의 `filekey`를 목록에서 골라 아래 예제에 사용합니다. 공식 도구는 내려받은 조각을 합치고 압축을 풉니다. AI Hub는 받을 데이터 크기의 2~3배 저장 공간 확보를 안내합니다. [AI Hub Shell 가이드, 4~5쪽](https://www.aihub.or.kr/static/pdf/aihubshell_%EA%B0%80%EC%9D%B4%EB%93%9C.pdf#page=4)

```bash
# 사용 승인을 받은 환경의 전용 작업 디렉터리에서 실행합니다.
set +x
read -rs SHIELD_AIHUB_API_KEY
aihubshell -mode d -datasetkey 71447 \
  -filekey '<조회한 원천·라벨 filekey를 쉼표로 연결>' \
  -aihubapikey "$SHIELD_AIHUB_API_KEY"
unset SHIELD_AIHUB_API_KEY
```

명령을 시작한 뒤 첫 입력에서 키를 붙여넣고 Enter를 누릅니다. 키와 승인 내역은 Git, 공유 로그, 노트북 셀에 남기지 않습니다. 이 저장소의 Python 명령에는 AI Hub 키를 전달할 필요가 없습니다.

3. 다운로드 뒤 얻은 내부 **TL/VL 라벨 ZIP**과 **TS/VS 이미지 ZIP**을 그대로 둡니다. 원래 Training/Validation 소속은 접두어로 기록합니다. 중첩 폴더와 공급자 파일명의 공백·밑줄 표기를 모두 읽습니다. 예를 들어 `TL_도막_손상_스크래치.zip`과 `TL_도막 손상_스크래치.zip`은 같은 라벨 묶음의 다른 이름이므로 둘 중 하나를 둡니다. 다운로드가 끊긴 조각이나 내용 없는 파일은 완료된 ZIP으로 이름을 바꾸지 않습니다.

## 승인 원본으로 새 파일럿 준비

승인받은 **로컬 Linux 또는 Colab**에서 실행합니다. `label_root`와 `image_root`는 각각 승인 ZIP을 내려받은 디렉터리입니다. 두 종류가 같은 공식 다운로드 트리에 있으면 두 필드에 같은 상위 디렉터리를 넣어도 됩니다. 아래 설정을 Git에서 제외된 `configs/local/aihub_paths.yaml`에 저장합니다.

로컬 Linux에서는 승인 기록에 환경과 세 루트의 절대 경로도 명시합니다. `approval.roots`에는 심볼릭 링크를 해소한 실제 경로를 적습니다. 준비할 경로가 승인 기록과 다르거나 Colab 승인을 Linux에 적용하면 실행이 중단됩니다. 원천 ZIP과 별도로 확보한 작업 디렉터리에 결과를 씁니다.

```yaml
mode: real
runtime: linux
approval:
  by: "<승인자>"
  at: "<승인 날짜>"
  ref: "<로컬 Linux에서 이용·처리를 승인한 기록>"
  runtime: linux
  roots:
    label_root: /path/to/authorized/aihub-zips
    image_root: /path/to/authorized/aihub-zips
    work_root: /path/to/authorized/shield-work
label_root: /path/to/authorized/aihub-zips
image_root: /path/to/authorized/aihub-zips
work_root: /path/to/authorized/shield-work
```

승인 조건에 Colab 처리가 포함되면, Colab 런타임에서 아래 형태를 사용합니다.

```yaml
# configs/local/aihub_paths.yaml
mode: real
runtime: colab
approval:
  by: "<승인자>"
  at: "<승인 날짜>"
  ref: "<이용·처리를 승인한 기록>"
label_root: /content/<승인된 ZIP 디렉터리>
image_root: /content/<승인된 ZIP 디렉터리>
work_root: /content/<원천 ZIP 밖의 작업 디렉터리>
```

실행 전 `SHIELD_DATA_WORK_ROOT`에는 위에서 지정한 `work_root`를 넣습니다.

```bash
uv run --locked python -m data.prepare approved \
  --paths configs/local/aihub_paths.yaml \
  --subset-config configs/data/subset_scratch_flaking.yaml \
  --out "$SHIELD_DATA_WORK_ROOT/subsets/two-class-pilot"
```

- 먼저 ZIP의 파일 목록을 대조하고 COCO 양식의 라벨과 다각형을 감사합니다. 각 결함의 외접 상자를 사용합니다. 워터스포팅(201), 이물질포함(207)은 이 데이터에서 이미지 단위 라벨입니다.
- 촬영 시각·파일명·부위·폴리곤으로 묶음을 만든 뒤, 시드와 설정에 따라 세 가상 사일로를 배정합니다. 같은 묶음은 각 분할 방식 안에서 한 칸에만 들어갑니다. 라벨 감사 및 분할 상태는 `audit/audit_summary.json`, `split_decision.json`, `manifest/split_report.json`에 남습니다. 실제 선박이나 세션의 독립성은 원천 식별자와 별도 검토로 확인해야 합니다.
- 서브셋에는 train·val만 들어갑니다. `pilot/meta.json`의 `selection_report`로 클래스별 부족 수와 `excluded`의 크기·EXIF 제외 사유를 확인합니다. 같은 원본 파일명이 여러 ZIP에 있거나, 선택한 JPEG의 바이트가 분할이나 사일로를 건너 중복되면 조립을 중단합니다. 다른 인코딩이나 비슷한 장면까지 비교하려면 별도 근접 중복 대조가 필요합니다.
- 학습 후보와 샤드를 만들고 검증할 때 쓸 디스크 공간을 확보합니다. 조립된 서브셋에는 선별한 원본이 들어 있으므로 원본과 같은 접근 제한을 적용합니다. 학습·보정·검증에서 본 촬영은 독립 평가에 다시 쓰지 않습니다.

학습에 사용할 서브셋은 `two-class-pilot/subset/COMPLETE` 값을 검토한 승인 기록을 별도 YAML로 남깁니다. 아래 다섯 필드는 [학습 입력 검사](../training/paths.py)가 읽습니다. 해시를 복사하는 동작이 접근 승인을 대신하지 않습니다.

```yaml
# configs/local/subset_approval.yaml
subset_id: two-class-pilot
complete_sha256: "<subset/COMPLETE의 SHA-256 문자열>"
approved_by: "<승인자>"
approved_at: "<승인 날짜>"
ref: "<해당 서브셋 사용 승인 기록>"
```

```bash
uv run --locked python -m data.prepare materialize \
  --prepared "$SHIELD_DATA_WORK_ROOT/subsets/two-class-pilot" \
  --approval configs/local/subset_approval.yaml \
  --out "$SHIELD_DATA_WORK_ROOT/runs/pilot-input" --yolo
```

공통 학습 루프는 `pilot-input/training`을 읽습니다. YOLO 입력도 필요할 때 `--yolo`를 붙입니다. 실제 자료를 생성형 합성 입력으로 지정하면 학습 출처가 달라지므로, 이 경로는 합성 표지를 만들지 않습니다.

## 발표 실험의 동결 서브셋

발표에 사용한 **동결 E02 4,071장**을 조립하는 코드는 공개되어 있습니다. 클릭 한 번으로 동결 입력을 만드는 데 필요한 당시의 선별표, 원천 수집 조각, 검토 원장, 승인 기록은 별도로 확보해야 합니다. 새 파일럿이나 합성 48·14장으로 발표 수치를 다시 계산할 수 없습니다. 가상 사일로 판정 시험 594장과 공통 보류 447장도 각각 당시 배정을 확인합니다. [재현 조건](REPRODUCIBILITY.md)

1. 승인한 AI Hub 원천 ZIP과 라벨 ZIP에서 긁힘(302) 및 양품(101)을 사용해 E01을 조립합니다. 당시 선별본을 반복할 때는 `data.e01_subset`의 긁힘 풀·수집 색인·양품 인벤토리와 `data.assemble_e01`의 고정 선별표 SHA-256 및 원천 조각을 사용합니다. 공급자 TAR 안에 여러 조각으로 들어온 VS ZIP은 [원천 조각 검증 도구](../data/vs_source.py)로 짝 라벨과 대조하고 결합할 수 있습니다. [E01 선택](../data/e01_subset.py) · [E01 조립](../data/assemble_e01.py)
2. E02에는 긁힘·도막떨어짐의 추가 후보와 실제로 승인된 검토 결과를 붙입니다. [E02 배정 도구](../training/e02_assignment.py)는 E01 이미지표·그룹, 라벨 감사표, 추가 원천 색인과 라벨, 검토 원장, 긁힘 기준표, 훈련 제외 목록을 대조합니다. 기준표가 다르거나 검토에서 채택되지 않은 건은 자동으로 채우지 않습니다. 결과에는 `assignments.jsonl`, `boxes.jsonl`, `train_exclude.local.yaml`, `summary.json`, `SHA256SUMS`가 들어갑니다.
3. 승인받은 Linux 또는 Colab에서 위 배정의 SHA-256과 E01 승인 기록을 지정해 R0와 v2를 별도 디렉터리에 조립합니다. 아래 변수에는 해당 업무에서 승인한 경로와 **사전에 기록한** SHA-256을 사용합니다. [E02 서브셋 조립](../training/e02_subset.py)

```bash
uv run --locked --extra detection python -m training.e02_assignment \
  --e01 "$APPROVED_SUBSETS_ROOT/$APPROVED_E01_FOLDER_NAME/subset_images.csv" \
  --groups "$E01_GROUPS_JSON" --audit "$E01_AUDIT_IMAGES_CSV" \
  --audit-config configs/data/audit.yaml \
  --labels "$ACCEPTED_E02_LABEL_METADATA" --review "$E02_REVIEW_JSONL" \
  --machine "$E02_MACHINE_REVIEW_JSON" --raw-dir "$APPROVED_E02_SOURCE_PARTS" \
  --scratch-pool "$E01_SCRATCH_POOL_JSONL" --reference "$E02_SCRATCH_REFERENCE_JSONL" \
  --train-exclude "$E01_TRAIN_EXCLUSIONS_JSON" --out "$APPROVED_E02_ASSIGNMENTS"

uv run --locked --extra detection python -m training.e02_subset \
  --subsets "$APPROVED_SUBSETS_ROOT" --e01 "$APPROVED_E01_FOLDER_NAME" \
  --v2 e02-v2 --r0 e02-r0 --raw-dir "$APPROVED_E02_SOURCE_PARTS" \
  --inputs "$APPROVED_E02_ASSIGNMENTS" --inputs-sha256 "$PINNED_ASSIGNMENT_SUMS_SHA256" \
  --e01-approval "$APPROVED_E01_USE_RECORD"
```

E02 v2는 E01 이미지 샤드를 해시로 참조합니다. v2 폴더만 옮기면 학습 입력이 완성되지 않으므로 [E02 입력 준비 및 학습](DETECTOR_RUN.md)에서 해당 샤드 및 훈련 제외 설정을 함께 확인합니다. R0는 추가 학습용으로 가져오지 않습니다.

팀이 촬영한 실선박 영상과 별도 GPU로 학습한 모델은 AI Hub 파일럿의 입력에 포함하지 않습니다. 현장 영상 사용 권한 없이도 위 합성 경로를 그대로 실행할 수 있습니다.

## 현장 원본에서 YOLO ZIP 만들기

현장 검출기의 입력 ZIP을 새로 조립하려면 Python 환경 외에 `ffmpeg`가 필요합니다. 승인받은 원영상과 사진, 다음 표의 로컬 기록을 사용합니다. 명령은 기존에 정한 프레임 시각과 채택·보류 결정을 재사용합니다.

| 입력 | 읽는 필드 |
|---|---|
| `index.json` | 행 배열. 각 행에 대상 JPEG 이름 `file`, 원본 파일명 `source`, `W`·`H`. 영상이면 `video`와 초 단위 `t_sec`, 사진이면 원본 파일명인 `photo` |
| `labels.json` | JPEG 이름별 `boxes`. 상자는 `[종류, 왼쪽, 위, 오른쪽, 아래]` 순서의 0–100 좌표. 종류 0은 긁힘, 1은 도막떨어짐. `drop`이나 보류 판정이 있는 행은 제외 |
| `ambiguous.json` | 당시의 판단 보류 메모 배열. stage에 보존된 목록과 일치해야 함 |
| `holdout_index.json` | `videos`의 보류 파일명, SHA-256, 해상도·프레임 수·FPS. 원본 파일의 지문을 확인하며 같은 파일을 이름만 바꿔 넣어도 제외 |
| `stage/manifest.json` | 채택된 `items`, `train`·`val` 분할, 영상·시각 또는 사진 출처, JPEG 해시·해상도, 종류별 상자 수, `labeler`. 클래스 순서, 보류 영상, 모호한 사례 원장도 위 입력과 대조 |

```bash
uv run --locked python -m data.field_archive extract \
  --media-root "$APPROVED_FIELD_MEDIA" --index "$FIELD_RECORDS/index.json" \
  --holdout-index "$FIELD_RECORDS/holdout_index.json" --out .scratch/field-frames

uv run --locked python -m data.field_archive pack \
  --media-root "$APPROVED_FIELD_MEDIA" --index "$FIELD_RECORDS/index.json" \
  --holdout-index "$FIELD_RECORDS/holdout_index.json" --frames-root .scratch/field-frames \
  --labels "$FIELD_RECORDS/labels.json" --ambiguous "$FIELD_RECORDS/ambiguous.json" \
  --stage-manifest "$FIELD_RECORDS/stage/manifest.json" \
  --report .scratch/field-packing.json --out .scratch/field-reviewed.zip
```

`extract`는 영상의 지정 시각에서 한 프레임을 읽고 사진에는 EXIF 회전을 적용합니다. 원해상도와 일치하는 JPEG를 품질 95로 저장합니다. 인코더 버전에 따라 JPEG 바이트가 달라질 수 있습니다. stage의 해시와 다르면 당시 저장한 승인 JPEG 폴더를 `--frames-root`에 지정하거나 새로 추출한 화면에서 라벨과 분할을 다시 검토합니다.

`pack`은 당시 stage에서 채택한 행만 가져옵니다. 원장의 작성자 표기를 보존하므로 AI 1차 주석이 사람 검수로 바뀌지 않습니다. 원장에 분할이나 채택 근거가 없거나, 상자의 순서·경계·크기 또는 이미지 해시가 맞지 않는 행은 보고서에 사유를 남깁니다. 모호한 자유형 메모에서 새 라벨을 만들지 않습니다. 배경으로 채택된 사진의 라벨 TXT는 비워 둡니다.

당시 채택 원장 50행을 대조한 결과, 학습 36장과 검증 13장이 이 검사를 통과했습니다. 검증 사진 1장은 상자 좌표가 유효하지 않아 재검토 대상으로 남았습니다. 발표 당시 검증 입력은 14장이므로, 좌표를 바로잡거나 해당 사진을 제외한 뒤 얻은 평가 결과에는 새 입력 버전을 기록하세요.

기존 현장군의 계약에 따라 동일 영상의 검증 시각은 학습 구간 뒤에 둡니다. 보류 영상은 ZIP에 넣지 않고 해시가 있는 메타데이터만 남깁니다. 서로 다른 파일로 찍은 동일 장소를 자동으로 알아낼 수 없으므로 당시 사진 제외와 별도 보류 결정은 stage에서 유지해야 합니다. 이 ZIP은 보류 영상 5·6의 기존 해상도와 프레임 계약을 읽는 [현장 검출기 준비 명령](DETECTOR_RUN.md#별도-실선박-gpu-재학습)에 넘깁니다. ZIP·원장·현장 사진은 승인된 로컬 범위에 둡니다.

# E01 폰 기준 자료 — 봉인된 val 50장 추출 · 기준 검출

단계 A 게시본(`exports/e01/e01-reference-conversion`)의 선택표가 정한 `selected.phone` 50장만 꺼내, 같은 50장에 대한 FedAvg seed 0 의 FP16 · INT8 TFLite 기준 검출과 정답 상자를 새 폴더 `exports/e01_phone/<job_id>/` 에 게시한다. 폰 쪽 검출과 Colab 쪽 검출이 얼마나 일치하는지 보기 위한 자료다. 선택 · 임계값은 바꾸지 않는다. 폰 mAP 는 계산하지 않는다.

## 무엇을 읽고 무엇을 읽지 않는가

- 읽는 것: 단계 A 게시본 전체(검증), subset 의 표 파일(SHA256SUMS 로 대조), 선택된 50장이 들어 있는 shard 의 **그 50개 멤버만**.
- 읽지 않는 것: train · test · 보류 이미지와 선택되지 않은 val 이미지의 바이트. shard 전체 해시는 다른 분할의 바이트까지 읽으므로 하지 않고, 꺼낸 멤버마다 선택표의 `image_sha256` 과 대조한다. shard 의 tar 헤더는 훑는다(이름 · 크기만).
- 전처리 · 후처리는 단계 A 의 val 채점과 같은 경로다: 학습 코드 9e24178 의 `DetectionDataset`(PIL EXIF 적용 · RGB · letterbox 640) → LiteRT CPU 1스레드 → 좌표 ×640 → `PostCfg.deploy_mode`(conf 0.25 · NMS IoU 0.7 · max_det 300) → `to_original_boxes`. 좌표는 EXIF 적용 원본 프레임의 xywh 다.
- 폰 앱의 디코드 · 크기 조정은 이 경로와 구현이 다르다(Android 디코더 · 앱 전처리). 그 차이는 맞추지 않는다. 일치 비교가 재는 대상이다.
- FedAvg 의 INT8 은 val 판정에서 배포 대상이 아니다. INT8 기준 검출은 폰 INT8 실행과의 대조용으로만 둔다.

## 승인 파일(실행 담당자가 사용자 승인 뒤에 쓴다)

Colab 작업과 폰 도구(`--kind real`)가 **같은 JSON 한 파일**을 받는다. 일곱 필드가 모두 비어 있지 않은 문자열이어야 한다.

```json
{"subset_id": "e01-frozen-subset",
 "complete_sha256": "<subset COMPLETE 의 값>",
 "approved_by": "<승인자와 승인 기록>",
 "approved_at": "<시각>",
 "ref": "<승인 범위 설명>",
 "scope": "phone_import_val50",
 "selection_sha256": "<게시본 private/selection_private.json 의 sha256>"}
```

학습 코드의 승인 읽기는 앞의 다섯 필드만 읽고 나머지를 허용하므로 파일을 나누지 않는다. Colab 에서는 `<DRIVE_WORK>/approvals/` 아래에 있어야 하고 노트북 값의 `APPROVAL_SHA256` 과 파일 해시가 같아야 한다. 다른 용도의 승인 파일을 재사용하지 않는다.

## 실행 순서

1. 코드 묶음: `python -m export.e01_bundle --repo . --commit <커밋> --out <파일>` 로 만든 tar 를 `<DRIVE_WORK>/code/<커밋>.tar` 로 올린다(기존 파일 덮어쓰기 금지). 학습 코드 묶음 `9e24178….tar` 는 단계 A 때 올린 것을 그대로 쓴다.
2. 노트북 `e01_phone_ref.ipynb` 의 값 셀을 채운 사본을 올린다. `PUBLICATION_SHA256SUMS_SHA256` 은 단계 A 게시본 `SHA256SUMS` 파일의 sha256 이다. `JOB_ID` 는 새 값.
3. CPU 런타임 · Python 3.13 에서 모두 실행. Drive 계정 팝업은 사용자가 누른다. 실패하면 셀을 다시 돌리지 않고 로그를 회수한 뒤 새 `JOB_ID` 로 다시 한다.
4. 게시 폴더: `images/` 50개, `reference_fp16.json`, `reference_int8.json`, `labels.json`, `manifest.json`, `SHA256SUMS`, `COMPLETE.json`(게시 54파일).
5. Mac 사본은 `~/nova508_data/` 아래에 `exports/e01_phone/<job_id>/` 구조를 유지해 두고 검증한다.

```sh
python -c "from pathlib import Path; from export.e01_publish import verify; \
print(verify(Path('$PHONE_REF'), '$JOB_ID', scope='e01_phone'))"
```

6. 폰 실사진 실행(조건마다 새 job · 새 출력 폴더, `--publication` 은 단계 A 게시본 사본을 그대로 가리킨다):

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id e01-reference-conversion \
  --job-id <새 job> --model fedavg --precisions fp16 --accels cpu --reps 1 \
  --kind real --approval "$PHONE_APPROVAL" --images "$PHONE_REF/images" \
  --apk "$S1_APK" --serial "$ANDROID_SERIAL" --out <새 폴더>
```

게이트가 정한 조건은 FP16 × CPU, FP16 × GPU, INT8 × CPU(대조용) 각 1회다.

7. 일치 비교(조건마다):

```sh
python -m mobile.tools.e01_phone_agreement \
  --phone <폰 출력>/sessions/attempt-0/<정밀도>_<가속기>_r0/detections.json \
  --inputs <폰 출력>/input_manifest.json \
  --reference "$PHONE_REF/reference_<정밀도>.json" --labels "$PHONE_REF/labels.json" \
  --out <결과 JSON>
```

## 주장 범위

50장 · 한 기기 · 한 회차의 검출 대응 수와 운영점 정밀도 · 재현율이다. 폰 mAP 가 아니다. 50장은 val 에서 고정 seed 로 뽑은 것이며 선택에 폰 결과를 쓰지 않았다. 이미지 바이트는 Drive 의 새 게시 폴더, 승인된 로컬 폴더, 폰의 job 폴더(실행 뒤 삭제 · 잔여 0 확인)에만 둔다.

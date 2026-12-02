# E01 폰 기준 자료

[E01 기준 모델 변환](README-e01.md)의 게시본(`exports/e01/e01-reference-conversion`)에서 `selected.phone`으로 정한 val 이미지 50장을 꺼낸다. 같은 50장의 FedAvg seed 0 FP16·INT8 TFLite 기준 검출과 정답 상자를 `exports/e01_phone/<job_id>/`에 게시한다. 기존 선택과 임계값으로 폰과 Colab의 검출 결과를 대조한다. 재실행에는 승인된 원본 변환 게시본과 학습 스냅샷이 필요하다.

## 무엇을 읽고 무엇을 읽지 않는가

- 변환 게시본 전체를 검증하고 서브셋 표 파일을 SHA256SUMS와 대조한다. shard에서 읽는 이미지 바이트는 선택된 50개 멤버로 제한한다.
- 읽지 않는 것: train · test · 보류 이미지와 선택되지 않은 val 이미지의 바이트. shard 전체 해시는 다른 분할의 바이트까지 읽으므로 하지 않고, 꺼낸 멤버마다 선택표의 `image_sha256` 과 대조한다. shard 의 tar 헤더는 훑는다(이름 · 크기만).
- 변환 때의 val 채점 경로를 그대로 쓴다. 학습 코드 `9e24178`의 `DetectionDataset`에서 PIL로 EXIF 방향을 적용하고 RGB와 letterbox 640으로 전처리한다. LiteRT CPU 1스레드로 추론한 뒤 좌표를 640배 하고 `PostCfg.deploy_mode`(conf 0.25, NMS IoU 0.7, max_det 300)와 `to_original_boxes`를 적용한다. 결과는 EXIF 방향을 적용한 원본 프레임의 xywh다.
- 폰 앱의 디코드 · 크기 조정은 이 경로와 구현이 다르다(Android 디코더 · 앱 전처리). 그 차이는 맞추지 않는다. 일치 비교가 재는 대상이다.
- FedAvg 의 INT8 은 val 판정에서 배포 대상이 아니다. INT8 기준 검출은 폰 INT8 실행과의 대조용으로만 둔다.

## 승인 파일

사용자가 승인하면 실행을 맡은 사람이 JSON 승인 파일 한 개를 발급한다. Colab 작업과 폰 도구(`--kind real`)에 같은 파일을 넘긴다. 일곱 필드는 모두 비어 있지 않은 문자열이어야 한다.

```json
{"subset_id": "e01-frozen-subset",
 "complete_sha256": "<subset COMPLETE 의 값>",
 "approved_by": "<승인자와 승인 기록>",
 "approved_at": "<시각>",
 "ref": "<승인 범위 설명>",
 "scope": "phone_import_val50",
 "selection_sha256": "<게시본 private/selection_private.json 의 sha256>"}
```

학습 로더는 `subset_id`, `complete_sha256`, `approved_by`, `approved_at`, `ref`를 키 이름으로 읽는다. 폰 기준 자료 코드는 같은 파일에서 `scope`와 `selection_sha256`도 대조한다. Colab에서는 `<DRIVE_WORK>/approvals/` 아래에 파일을 두고 그 해시를 노트북의 `APPROVAL_SHA256`에 넣는다. 폰 반입용으로 발급한 승인 파일을 사용한다.

## 실행 순서

1. `python -m export.e01_bundle --repo . --commit <커밋> --out <파일>`로 만든 tar를 새 `<DRIVE_WORK>/code/<커밋>.tar`에 올린다. 학습 코드는 이전 변환에서 사용한 `9e24178` tar를 그대로 쓴다. 이 학습 커밋은 공개 Git 이력에 없다.
2. `e01_phone_ref.ipynb`의 값 셀을 채운 사본을 올린다. `PUBLICATION_SHA256SUMS_SHA256`에 변환 게시본의 `SHA256SUMS` 해시를 넣고 `JOB_ID`는 새로 정한다.
3. CPU 런타임과 Python 3.13에서 실행한다. Drive 계정 팝업은 사용자가 승인한다. 실행에 실패하면 VM 로그를 확인하고 새 `JOB_ID`로 다시 시작한다.
4. 게시 폴더: `images/` 50개, `reference_fp16.json`, `reference_int8.json`, `labels.json`, `manifest.json`, `SHA256SUMS`, `COMPLETE.json`(게시 54파일).
5. Mac 사본은 `~/nova508_data/` 아래에 `exports/e01_phone/<job_id>/` 구조를 유지해 두고 검증한다.

```sh
python -c "from pathlib import Path; from export.e01_publish import verify; \
print(verify(Path('$PHONE_REF'), '$JOB_ID', scope='e01_phone'))"
```

6. 실사진은 조건마다 새 job과 출력 폴더로 실행한다. `--publication`에는 변환 게시본 사본을 지정한다.

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id e01-reference-conversion \
  --job-id <새 job> --model fedavg --precisions fp16 --accels cpu --reps 1 \
  --kind real --approval "$PHONE_APPROVAL" --images "$PHONE_REF/images" \
  --apk "$S1_APK" --serial "$ANDROID_SERIAL" --out <새 폴더>
```

FP16 CPU, FP16 GPU, 대조용 INT8 CPU를 각각 1회 실행한다.

7. 일치 비교(조건마다):

```sh
python -m mobile.tools.e01_phone_agreement \
  --phone <폰 출력>/sessions/attempt-0/<정밀도>_<가속기>_r0/detections.json \
  --inputs <폰 출력>/input_manifest.json \
  --reference "$PHONE_REF/reference_<정밀도>.json" --labels "$PHONE_REF/labels.json" \
  --out <결과 JSON>
```

## 비교 범위

한 기기에서 50장을 한 번씩 실행해 검출 대응 수와 운영점 정밀도·재현율을 계산한다. 폰 mAP는 계산하지 않는다. 50장은 val에서 고정 seed로 뽑았으며 이 선택에는 폰 결과를 쓰지 않았다. 이미지 파일은 Drive의 새 게시 폴더와 승인된 로컬 폴더, 폰의 job 폴더에만 둔다. 폰에서는 실행 뒤 job 폴더를 지우고 이미지가 0장인지 확인한다.

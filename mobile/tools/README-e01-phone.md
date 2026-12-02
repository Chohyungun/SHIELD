# 기존 S1 APK로 E01 측정

이 도구는 이미 설치된 S1 APK의 측정 모드를 쓴다. 로컬 APK의 SHA-256이 `0f4cac9d7ec84a41`로 시작하고 설치된 APK의 전체 SHA-256과 같아야 실행한다. 기본 모델은 FedAvg seed 0의 FP16이다. Pooled seed 0이나 INT8 속도 비교도 선택할 수 있다. 결과에는 검증을 마친 게시 manifest의 모델과 배포 정밀도를 기록한다. APK와 변환 산출물은 따로 준비해야 한다.

## 실행 순서

1. E01 변환 산출물의 로컬 사본을 `.../exports/e01/<job_id>/` 구조로 준비한다. 실행할 때 `export.e01_publish.verify`로 게시물 전체를 검증한다.
2. 폰을 켜고 잠금을 해제한다. 기기 serial, S1 APK 파일, 새 출력 폴더를 인수로 전달한다.
3. 합성 예행을 먼저 실행한다. 통과 후 새 job ID·새 출력 폴더로 기본 반복 순서표를 실행한다. `measure_matrix.plan(seed=0)`의 반복 블록 안 무작위 조건 순서를 그대로 쓴다.
4. 실사진은 사용자 승인 기록과 정확히 선택된 50장의 별도 입력 폴더를 준비한 뒤에만 실행한다. 승인 파일이 없거나 scope·subset·selection 해시가 다르면 **기기 명령 전에 거부**한다.
5. result.json의 상태, 회차별 종료 사유, cleanup의 `verified_zero`, private_store의 가용성과 변화 수를 확인한다. 실패나 잔여가 있으면 정상 완료로 인용하지 않는다.

실행 전에 로컬에서 환경변수를 설정한다. `E01_PUBLICATION`은 게시 폴더, `E01_PUBLICATION_ID`는 그 폴더의 게시 ID, `S1_APK`는 기존 S1 APK 파일, `ANDROID_SERIAL`은 실제 폰 serial, `E01_PHONE_OUT`은 아직 없는 로컬 출력 폴더다. 실제 값은 저장소에 넣지 않는다.

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id "$E01_PUBLICATION_ID" \
  --job-id e01-phone-synth-rehearsal --model fedavg --precisions fp16 \
  --accels cpu --reps 1 --n-images 20 --duration-s 10 \
  --kind synthetic --apk "$S1_APK" --serial "$ANDROID_SERIAL" \
  --out "$E01_PHONE_OUT"
```

예행 뒤 새 job ID·출력 위치로 반복 측정한다. FP16/INT8 × CPU/GPU/NPU × 3회 = 18세션이다. NPU 요청과 실제 위임 근거는 별개 필드다.

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id "$E01_PUBLICATION_ID" \
  --job-id e01-phone-synth-matrix --model fedavg --precisions fp16,int8 \
  --accels cpu,gpu,npu --reps 3 --n-images 50 --duration-s 20 \
  --kind synthetic --apk "$S1_APK" --serial "$ANDROID_SERIAL" \
  --out "$E01_PHONE_OUT"
```

Pooled 배포 판은 `--model pooled --precisions int8`로 선택한다. FedAvg INT8은 속도 비교 조건이며, val 정확도 저하는 변환 보고서에 기록된 판정을 따른다. 기본 합성 지연 측정은 warmup 10프레임·최소 5초를 제외한다. 가속기와 반복 수는 기존 plan을 쓰며, 조건 사이 냉각은 기존 cool_down(33°C, 대기 상한 인수 20초)을 재사용한다.

## 전송·정리·기기 명령 경계

입력은 앱 외부 저장소의 `inputs/<job_id>/`, 모델과 sidecar는 `models/<job_id>/`에 넣는다. 두 폴더 모두 해당 job 전용이며 앱은 기존 `input_path=<job_id>`·`model=<job_id>/<파일>` extras로 읽는다. 폴더 안에 예상하지 않은 항목이 있으면 측정하지 않는다. 기존 다른 job 파일은 재사용하거나 지우지 않는다.

`transfer_state.json`은 push 전에 기기 지문, 소유권과 기대 크기·SHA256을 기록한다. 지문은 serial과 `ro.product.model`·`ro.soc.model`을 고정 JSON으로 직렬화한 SHA256이며, serial 원문은 장부·결과에 남기지 않는다. 기기에서 `stat`와 `sha256sum`으로 확인한 파일만 재사용한다. 빠졌거나 다른 파일은 그 기기·job의 소유권 장부가 있는 경우에만 다시 보낸다. 장부가 없는 기존 파일은 덮어쓰지 않는다. 호스트 원본이 검증 후 바뀌거나 원격 경로가 링크이면 거부한다. 합성 입력은 재시작 때에도 고정 생성기(seed 0, 1008×454 PNG)의 바이트를 재검사한다.

부분 전송에서 중단됐다면 **동일 기기·동일 인수·동일 출력 위치**에 `--resume`만 더한다. 도구는 `transfer_state.json`에서 기기 지문, 게시 ID, 모델과 입력의 일치 여부를 보고 형식과 소유 경로도 확인한다.
다른 기기에 연결했거나 장부가 없거나 손상됐거나 기기 지문 필드가 빠졌으면 앱 실행, mkdir, push, 삭제 전에 거부한다. 정상 완료한 job도 재개할 수 없다.

실패한 측정의 `result.json`은 `attempts/`에 보존한다. 재개하면 모든 측정 조건을 처음부터 실행하고 새 세션은 `sessions/attempt-N/`에 쓴다.

성공·실패 모두 마지막에 자신이 넣었거나 이전 시도에서 장부로 소유한 파일만 `rm -f`로 정리한다. 재귀 삭제는 사용하지 않는다. 두 job 폴더의 모든 하위 항목을 다시 세어 0이어야 `verified_zero=true`다. 빈 job 디렉터리는 남는다. 잔여 또는 통신 실패는 정리 실패로 남기고 job 상태를 error로 바꾼다. 모델·sidecar도 이 정리에 포함한다. 앱이 만든 세션 기록과 비공개 저장소는 삭제하지 않는다.

명령 통로는 허용된 인수 모양만 실행한다. install/uninstall/reboot/root, pm clear/uninstall/disable/hide, settings put, svc, cmd package, wipe, 전체 logcat 비우기, 임의 shell 실행, job 밖 삭제는 거부한다. 전후 비공개 저장소 비교는 예비 실행기와 같은 `run-as`의 읽기 전용 find+sha256sum을 사용하며 cache/code_cache는 제외한다. 경로 내용은 저장하지 않고 파일 수·변경/추가/삭제 수만 기록한다. 비공개 저장소를 읽을 수 없으면 비교 불가로 남기며 정상 완료를 주장하지 않는다.

에뮬레이터 serial과 `ro.kernel.qemu=1`을 거부한다. 처음 실행과 각 회차 시작 전 잠금/화면 상태를 확인한다. 설치 APK가 다르면 시작하지 않는다. logcat은 확인한 앱 PID에만 한정하고 버퍼를 비우지 않는다. `phone_session.start/latest_session/wait_footer/parse_delegation`, `summarize.summarize`, `measure_matrix.plan/cool_down`, `synth_media`를 재사용한다. 전체 로그를 비우는 기존 run_session과 범용 install/cleanup 경로는 호출하지 않는다.

## 결과와 실제로 읽는 S1 필드

`result.json`에는 조건별·회차별 model p50/p95/mean, 단계별 p50, 최대 PSS, 온도·thermal 상태, runtime과 앱 PID logcat의 위임 근거, 종료 사유, 명령 종류별 수와 거부 명령의 연산 종류가 남는다. 성공한 회차들의 p50/p95/mean 각각에 원래 회차 값, 중앙값, 범위를 함께 남긴다. 실패 회차는 회차 목록에 남고 성공 집계에서 제외한다. 한 회차 예행을 반복 측정의 대표값으로 부르지 않는다.

회차마다 `header.json`의 `input_path`, `data_origin`, `tag`, 모델 SHA와 가속 조건이 요청과 같은지 확인한다.
실기기의 `file_images` 세션이어야 한다. 불일치하면 측정 파일과 성공 집계를 만들기 전에 중단하고, 전송한 파일을 정리한다.
요청값과 관측값은 실패했을 때도 `provenance.requested`와 `provenance.observed`에서 볼 수 있다.

`summarize`는 `frames.jsonl`의 warmup과 단계별 시간(ms), `resources.jsonl`의 PSS·배터리 온도·thermal 상태·headroom,
header의 model/runtime과 footer의 end_reason을 검증하고 요약한다. 검출 파일의 `kind`는 대조를 통과한 세션의 `data_origin`에서 정하고,
job 최상위 `kind`에는 요청을 기록한다. 합성은 `synthetic`, `aihub_71447`은 `real`이다.

원본 header, resources, logcat은 결과 폴더에 두지 않는다. 임시 폴더에서 요약한 뒤 검출 필드와 요약만 보존한다.
serial, 홈 경로, 계정은 결과 문자열에서 가리고 명령 인수 전체는 기록하지 않는다.

각 `sessions/attempt-N/<정밀도>_<가속기>_r<회차>/`에는 `summary.json`, `detections.json`이 있다. 검출은 S1 측정 로그의 `i`, `warmup`, `src.{ref,w,h}`, `n_det`, `dets`에서 가져온다. `src.ref`는 이미지 파일명이고 좌표는 EXIF 적용 원본 프레임의 COCO xywh다. dets의 각 항목은 `[x,y,w,h,score,classIndex]`, E01 classIndex는 0이다. S1은 한 프레임에서 최대 50개만 로그에 저장한다.

## 실사진 원본과 기준 검출

아래 설명은 E01 게시 코드를 검토한 내용이다. 검토 당시 Drive나 게시물에서 실데이터를 열지 않았다.

- 게시물의 `private/selection_private.json`에는 `selected.phone` 50개 alias와 `rows`의 alias/image_key/image_sha256/split/tar_shard/tar_member 등이 있다.
- 변환 게시물은 선택표만 싣고 실제 후보 이미지 바이트는 별도 입력으로 둔다. Colab 준비 단계에서는 VM의 `<vm_root>/data/val/images/<alias>`에 원본 바이트의 hardlink가 생긴다. 원천 Drive 산출물은 `<drive_work>/subsets/e01-frozen-subset/<tar_shard>` 안의 `<tar_member>`다. 위치는 선택표의 해당 val 행으로 결정해야 하며 이름을 추정하지 않는다.
- `comparisons.json`은 val 8장의 배열 대조 집계이고 `val_report.json`은 val 601장의 사일로별/평균 집계다. `evaluate()`의 이미지별 검출은 메모리에서 채점한 뒤 게시하지 않는다. 폰 후보 50장의 Colab TFLite 기준 검출과 원본 라벨도 게시물에 **없다**.

승인을 받은 뒤 [폰 비교용 참조 생성](../../export/colab/README-e01-phone-ref.md) 절차로 50장의 원본, FP16 및 INT8 TFLite 기준 검출, 정답 상자를 `exports/e01_phone/<job_id>/`에 준비한다. 이 절차는 선택표와 SHA로 원본을 찾고 같은 50장을 추론하므로 검증된 변환 산출물을 재사용할 수 있다. 참조 생성과 폰 측정에 같은 승인 JSON을 쓴다.

실사진 승인 JSON은 `subset_id`, `complete_sha256`, `approved_by`, `approved_at`, `ref`, `scope`, `selection_sha256`의 비어 있지 않은 문자열을 모두 요구한다. subset_id는 `e01-frozen-subset`, scope는 정확히 `phone_import_val50`, 두 SHA는 검증한 게시 선택표의 identity와 파일 SHA에 일치해야 한다. 승인자는 실제 승인 기록으로 파일을 작성해야 한다. 승인 파일 자체는 기기에 보내거나 결과에 복사하지 않는다.

실사진 측정은 합성 명령에 `--kind real --approval "$PHONE_APPROVAL" --images "$VAL50_DIR"`를 넣고 새 job ID와 출력 폴더로 실행한다.
`PHONE_APPROVAL`에는 위 승인 JSON을, `VAL50_DIR`에는 선택된 alias 50개의 원본 이미지 폴더를 지정한다. 실행 전에 각 SHA와 val 소속을 대조한다.

실사진 모드는 50장 한 번의 검출 확보를 위해 duration=0, measure_frames=50, warmup=0으로 실행한다. 기존 Kotlin은 warmup=0이어도 첫 프레임을 warmup으로 기록한 뒤 측정으로 전환한다. duration=0의 measure 입력은 반복하지 않으므로 **검출 대조는 첫 프레임을 포함한 50장, 지연 요약은 warmup 1장을 뺀 49장(`model_ms.n=49`)**이다. 모든 50장의 검출 로그가 없으면 실패한다. 이 회차의 지연은 합성 지연과 섞지 않는다. 가짜 adb 시험도 이 첫 프레임·비반복 순서를 반영하지만 실제 APK 실행을 검증한 것은 아니다.

## 일치 비교

```sh
python -m mobile.tools.e01_phone_agreement \
  --phone "$SESSION_DIR/detections.json" --inputs "$PHONE_JOB_OUT/input_manifest.json" \
  --reference "$COLAB_REFERENCE" --labels "$VAL50_LABELS" --out "$AGREEMENT_JSON"
```

reference나 labels가 없으면 해당 인수를 빼면 된다. 결과에는 각각 `없음`이 남고, 기준 없는 대응 수를 만들지 않으며 라벨 없는 정밀도·재현율을 계산하지 않는다. 도구 입력은 real 기록으로 제한한다. 회차·조건마다 따로 실행한다.

호스트 도구가 읽는 로컬 형식은 다음과 같다.

- 기준 JSON: schema=`nova508.e01.phone_reference/v1`, frame=`exif_applied`, confidence=0.25, selection_sha256, model_sha256, images 객체. images의 key는 선택 alias이고 값은 sha256, width, height, n_det, dets(위 6열)이다. 기준 검출은 상한으로 잘리지 않은 전체 운영점 결과여야 한다.
- 라벨 JSON: schema=`nova508.e01.phone_labels/v1`, frame=`exif_applied`, selection_sha256, images 객체. 값은 sha256, width, height, boxes이다. boxes는 `[x,y,w,h,classIndex]` 목록이며 정상 이미지는 빈 목록이다.

모델·선택·이미지 SHA와 EXIF 적용 크기를 대조한다. 각 이미지의 첫 프레임을 선택하며 중복 관측 수를 남긴다. warmup 검출도 비교에는 쓸 수 있지만 지연 요약과 구별한다. 해당 이미지의 관측 중 하나라도 n_det과 저장 수가 다르면 상한에 걸린 프레임/원 수/저장 수를 표시하고 그 이미지를 전체 합계에서 제외한다. 누락 이미지는 따로 표시한다. 남은 이미지에서 같은 클래스의 IoU ≥ 0.5 후보를 IoU 내림차순으로 일대일 대응하고 각 대응의 점수 차를 기록한다. 동점은 원 인덱스 순이다. 라벨 평가는 conf ≥ 0.25 검출을 점수 내림차순으로 처리해 미사용 라벨 중 최대 IoU와 대응하고, 제외되지 않은 이미지들의 TP/FP/FN을 합산한 정밀도·재현율을 낸다. 분모 0은 null이다. **mAP는 계산하지 않는다.**

## 데스크톱 FP32 기준

합성 폰 job의 `input_manifest.json`과 `synthetic_inputs/`를 그대로 입력한다. 정밀도는 TFLite FP32 고정이며 ONNX FP32는 `--onnx`로 추가한다.

```sh
python -m mobile.tools.e01_desktop_baseline \
  --publication "$E01_PUBLICATION" --publication-id "$E01_PUBLICATION_ID" --model fedavg \
  --inputs "$E01_PHONE_OUT" --threads 1 --warmup 10 --samples 50 --reps 3 \
  --onnx --out "$HOST_BASELINE_JSON"
```

host CPU·Python/OS/아키텍처·논리 CPU 수·스레드 수·runtime을 기록한다. 같은 이미지 SHA를 확인하고 디코드·PIL bilinear letterbox는 시간 측정 밖에서 처리한다. 시간 범위는 기존 runner.run의 layout/set/invoke/get이다. 각 회차마다 워밍업을 분리하며 p50/p95/mean과 회차 중앙값·범위를 기록한다. ONNX runtime이 없으면 unavailable로 기록하고 설치하지 않는다. 필수 TFLite 실패나 runtime 오류는 실패다. `platform=host`이고 폰의 모델 단계 시간과 직접 섞어 속도비를 주장하지 않는다.

## 검증과 주장 범위

기본 시험은 `python -m pytest tests/mobile tests/export/test_mobile_tools.py tests/export/test_mobile_fixtures.py tests/export/test_mobile_gitignore.py -q`로 실행한다. 폰 시험은 가짜 adb를 쓴다. 실제 subprocess 호출, 설치, 기기 접근, 모델 다운로드는 시험 범위 밖이다.

합성 입력으로 실제 사진의 검출 성능·디코드 지연을 주장하지 않는다. 한 기기·선택된 모델/입력/가속 조건에 한정한다. 폰 mAP는 없으며 배터리 %로 J/frame을 계산하지 않는다. 실제 S22+의 nested model/input 경로, 전송 복구, run-as 권한, CPU/GPU/NPU 실행과 위임 근거는 실폰에서 직접 확인해야 한다.

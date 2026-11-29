# E01 단계 B — 기존 S1 측정 모드의 호스트 도구

이 도구는 새 Android 코드·APK·하네스를 만들지 않는다. 이미 설치된 S1 APK의 SHA 접두사 `0f4cac9d7ec84a41`와 사용자가 지정한 로컬 APK의 전체 SHA256을 확인한 뒤, 설치된 APK의 전체 SHA256도 같아야 실행한다. 모델은 기본 FedAvg seed 0·FP16이다. Pooled seed 0 또는 INT8 속도 비교를 명시적으로 선택할 수 있다. 모델 선택과 배포 정밀도는 검증한 게시 manifest에서 기록하며 val 판정을 바꾸지 않는다.

## 실행 순서

1. 실행 담당자가 단계 A 게시물의 **로컬 사본**을 준비한다. 사본은 `.../exports/e01/<job_id>/` 구조를 유지한다. 호스트 도구가 시작할 때 `export.e01_publish.verify`로 다시 검증한다. COMPLETE의 존재만으로는 시작하지 않는다.
2. 폰을 사용자가 켜고 잠금을 해제한다. 기기 serial, 기존 S1 APK 파일, 새 출력 폴더를 실행 인수로 전달한다. 이 문서의 명령을 자동으로 실행하지 않는다.
3. 합성 예행을 먼저 실행한다. 통과 후 새 job ID·새 출력 폴더로 기본 반복 순서표를 실행한다. `measure_matrix.plan(seed=0)`의 반복 블록 안 무작위 조건 순서를 그대로 쓴다.
4. 실사진은 사용자 승인 기록과 정확히 선택된 50장의 별도 입력 폴더를 준비한 뒤에만 실행한다. 승인 파일이 없거나 scope·subset·selection 해시가 다르면 **기기 명령 전에 거부**한다.
5. result.json의 상태, 회차별 종료 사유, cleanup의 `verified_zero`, private_store의 가용성과 변화 수를 확인한다. 실패나 잔여가 있으면 정상 완료로 인용하지 않는다.

다음 환경변수는 실행 담당자가 로컬에서 지정한다. `E01_PUBLICATION`은 위 게시 job 폴더, `S1_APK`는 기존 S1 APK 파일, `ANDROID_SERIAL`은 실제 폰 serial, `E01_PHONE_OUT`은 아직 없는 로컬 출력 폴더다. 실제 값은 저장소에 넣지 않는다.

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id <job_id> \
  --job-id e01-phone-synth-rehearsal --model fedavg --precisions fp16 \
  --accels cpu --reps 1 --n-images 20 --duration-s 10 \
  --kind synthetic --apk "$S1_APK" --serial "$ANDROID_SERIAL" \
  --out "$E01_PHONE_OUT"
```

예행 뒤 새 job ID·출력 위치로 반복 측정한다. FP16/INT8 × CPU/GPU/NPU × 3회 = 18세션이다. NPU 요청과 실제 위임 근거는 별개 필드다.

```sh
python -m mobile.tools.e01_phone_job \
  --publication "$E01_PUBLICATION" --publication-id <job_id> \
  --job-id e01-phone-synth-matrix --model fedavg --precisions fp16,int8 \
  --accels cpu,gpu,npu --reps 3 --n-images 50 --duration-s 20 \
  --kind synthetic --apk "$S1_APK" --serial "$ANDROID_SERIAL" \
  --out "$E01_PHONE_OUT"
```

Pooled 배포 판은 `--model pooled --precisions int8`로 선택한다. FedAvg INT8은 속도 비교 조건이며, 게이트가 기록한 val 정확도 저하를 없었던 것으로 처리하지 않는다. 기본 합성 지연 측정은 warmup 10프레임·최소 5초를 제외한다. 가속기와 반복 수는 기존 plan을 쓰며, 조건 사이 냉각은 기존 cool_down(33°C, 대기 상한 인수 20초)을 재사용한다.

## 전송·정리·기기 명령 경계

입력은 앱 외부 저장소의 `inputs/<job_id>/`, 모델과 sidecar는 `models/<job_id>/`에 넣는다. 두 폴더 모두 해당 job 전용이며 앱은 기존 `input_path=<job_id>`·`model=<job_id>/<파일>` extras로 읽는다. 폴더 안에 예상하지 않은 항목이 있으면 측정하지 않는다. 기존 다른 job 파일은 재사용하거나 지우지 않는다.

`transfer_state.json`은 push 전에 기기 지문, 소유권과 기대 크기·SHA256을 기록한다. 지문은 serial과 `ro.product.model`·`ro.soc.model`을 고정 JSON으로 직렬화한 SHA256이며, serial 원문은 장부·결과에 남기지 않는다. 기기에서 `stat`와 `sha256sum`으로 확인한 파일만 재사용한다. 빠졌거나 다른 파일은 그 기기·job의 소유권 장부가 있는 경우에만 다시 보낸다. 장부가 없는 기존 파일은 덮어쓰지 않는다. 호스트 원본이 검증 후 바뀌거나 원격 경로가 링크이면 거부한다. 합성 입력은 재시작 때에도 고정 생성기(seed 0, 1008×454 PNG)의 바이트를 재검사한다.

부분 전송에서 중단됐다면 **동일 기기·동일 인수·동일 출력 위치**에 `--resume`만 더한다. 장부의 기기 지문과 게시 ID·모델·입력 바인딩이 같아야 하며 형식과 소유 경로도 검사한다. 다른 기기, 지문 없는 옛 장부, 깨지거나 없어진 장부는 소유 복원 전에 거부하며 앱 실행·mkdir·push·삭제를 포함한 기기 쓰기를 하지 않는다. 옛 장부를 자동 승격하지 않는다. 정상 완료한 job은 재개하지 않는다. 실패한 측정이 있었다면 이전 result는 `attempts/`에 보존하고 새 시도의 세션은 별도 `sessions/attempt-N/` 아래에 쓴다. 재개는 이전 회차의 이어 측정이 아니라 새 시도의 전체 조건 실행이다.

성공·실패 모두 마지막에 자신이 넣었거나 이전 시도에서 장부로 소유한 파일만 `rm -f`로 정리한다. 재귀 삭제는 사용하지 않는다. 두 job 폴더의 모든 하위 항목을 다시 세어 0이어야 `verified_zero=true`다. 빈 job 디렉터리는 남는다. 잔여 또는 통신 실패는 정리 실패로 남기고 job 상태를 error로 바꾼다. 모델·sidecar도 이 정리에 포함한다. 앱이 만든 세션 기록과 비공개 저장소는 삭제하지 않는다.

명령 통로는 허용된 인수 모양만 실행한다. install/uninstall/reboot/root, pm clear/uninstall/disable/hide, settings put, svc, cmd package, wipe, 전체 logcat 비우기, 임의 shell 실행, job 밖 삭제는 거부한다. 전후 비공개 저장소 비교는 예비 실행기와 같은 `run-as`의 읽기 전용 find+sha256sum을 사용하며 cache/code_cache는 제외한다. 경로 내용은 저장하지 않고 파일 수·변경/추가/삭제 수만 기록한다. 비공개 저장소를 읽을 수 없으면 비교 불가로 남기며 정상 완료를 주장하지 않는다.

에뮬레이터 serial과 `ro.kernel.qemu=1`을 거부한다. 처음 실행과 각 회차 시작 전 잠금/화면 상태를 확인한다. 설치 APK가 다르면 시작하지 않는다. logcat은 확인한 앱 PID에만 한정하고 버퍼를 비우지 않는다. `phone_session.start/latest_session/wait_footer/parse_delegation`, `summarize.summarize`, `measure_matrix.plan/cool_down`, `synth_media`를 재사용한다. 전체 로그를 비우는 기존 run_session과 범용 install/cleanup 경로는 호출하지 않는다.

## 결과와 실제로 읽는 S1 필드

`result.json`에는 조건별·회차별 model p50/p95/mean, 단계별 p50, 최대 PSS, 온도·thermal 상태, runtime과 앱 PID logcat의 위임 근거, 종료 사유, 명령 종류별 수와 거부 명령의 연산 종류가 남는다. 성공한 회차들의 p50/p95/mean 각각에 원래 회차 값, 중앙값, 범위를 함께 남긴다. 실패 회차는 회차 목록에 남고 성공 집계에서 제외한다. 한 회차 예행을 반복 측정의 대표값으로 부르지 않는다.

기존 summarize는 `frames.jsonl`의 warmup·ms.{recv,decode,pre,quality,model,post,display,e2e}, `resources.jsonl`의 pss_kb·battery_temp_c·thermal_status·headroom, header의 model/runtime, footer의 end_reason을 검증·요약한다. 새로운 도구는 header의 `input_path`(이번 job), `data_origin`, 회차 `tag`, 모델 artifact SHA와 가속 조건을 요청과 대조하고 file_images 모드·실제 기기 여부도 확인한다. 불일치 회차는 측정 파일 저장·성공 집계 전에 실패하며 다음 회차를 시작하지 않고 자기 파일을 정리한다. `provenance.requested`와 `provenance.observed`에 요청값과 세션 관측값을 각각 기록하고, 불일치 실패에도 두 값을 남긴다. 검출 파일의 `kind`는 대조를 통과한 세션의 `data_origin`에서 정한다(`synthetic` → `synthetic`, `aihub_71447` → `real`). job 최상위 `kind`는 요청 종류다. 원본 header/resources/logcat은 출력 폴더에 남기지 않는다. 로컬 임시 폴더에서 요약한 뒤 제한된 요약과 검출 필드만 보존한다. serial·홈 경로·계정은 결과 문자열에서 가리고, 명령 인수 전체를 기록하지 않는다.

각 `sessions/attempt-N/<정밀도>_<가속기>_r<회차>/`에는 `summary.json`, `detections.json`이 있다. 검출은 S1 측정 로그의 `i`, `warmup`, `src.{ref,w,h}`, `n_det`, `dets`에서 가져온다. `src.ref`는 이미지 파일명이고 좌표는 EXIF 적용 원본 프레임의 COCO xywh다. dets의 각 항목은 `[x,y,w,h,score,classIndex]`, E01 classIndex는 0이다. S1은 한 프레임에서 최대 50개만 로그에 저장한다.

## 실사진 원본·기준 검출의 현 상태

단계 A의 c01701d 코드 경로를 검토했다. 실제 Drive/게시 실데이터를 이 구현 작업에서 열지 않았다.

- 게시물의 `private/selection_private.json`에는 `selected.phone` 50개 alias와 `rows`의 alias/image_key/image_sha256/split/tar_shard/tar_member 등이 있다.
- 실제 후보 이미지 바이트는 A 게시 목록에 없다. Colab 준비 단계에서는 VM의 `<vm_root>/data/val/images/<alias>`에 원본 바이트의 hardlink가 생긴다. 원천 Drive 산출물은 `<drive_work>/subsets/e01-frozen-subset/<tar_shard>` 안의 `<tar_member>`다. 위치는 선택표의 해당 val 행으로 결정해야 하며 이름을 추정하지 않는다.
- `comparisons.json`은 val 8장의 배열 대조 집계이고 `val_report.json`은 val 601장의 사일로별/평균 집계다. `evaluate()`의 이미지별 검출은 메모리에서 채점한 뒤 게시하지 않는다. 폰 후보 50장의 Colab TFLite 기준 검출과 원본 라벨도 게시물에 **없다**.

필요한 최소 후속 작업은 사용자 승인 뒤 실행 담당자가 선택표와 SHA에 맞는 50장의 원본 바이트를 VM 준비 폴더 또는 승인된 subset shard에서 별도 입력 폴더로 내보내고, 같은 50장·같은 정밀도에 TFLite 운영점 추론을 수행해 원본 좌표 검출과 라벨을 별도로 기록하는 것이다. 전체 변환 재실행은 필요 조건이 아니며 이번 배정에서 Colab 재실행·실사진 추출·폰 반입을 하지 않는다.

이 후속 작업은 `export/colab/README-e01-phone-ref.md` 의 Colab 작업으로 구현됐다. 50장 원본 바이트와 FP16 · INT8 기준 검출, 정답 상자는 `exports/e01_phone/<job_id>/` 에 게시되며, 아래 승인 JSON 한 파일을 그 작업과 이 도구가 함께 쓴다.

실사진 승인 JSON은 `subset_id`, `complete_sha256`, `approved_by`, `approved_at`, `ref`, `scope`, `selection_sha256`의 비어 있지 않은 문자열을 모두 요구한다. subset_id는 `e01-frozen-subset`, scope는 정확히 `phone_import_val50`, 두 SHA는 검증한 게시 선택표의 identity와 파일 SHA에 일치해야 한다. 승인자는 실제 승인 기록으로 파일을 작성해야 한다. 승인 파일 자체는 기기에 보내거나 결과에 복사하지 않는다.

승인 후 명령은 합성 명령에서 `--kind real --approval "$PHONE_APPROVAL" --images "$VAL50_DIR"`를 명시하고 새 job/output을 쓴다. 입력 폴더에는 선택된 50개 alias만 있어야 하며 각 SHA와 val 소속을 검증한다. real은 50장 한 번의 검출 확보를 위해 duration=0, measure_frames=50, warmup=0으로 실행한다. 기존 Kotlin은 warmup=0이어도 첫 프레임을 warmup으로 기록한 뒤 측정으로 전환한다. duration=0의 measure 입력은 반복하지 않으므로 **검출 대조는 첫 프레임을 포함한 50장, 지연 요약은 warmup 1장을 뺀 49장(`model_ms.n=49`)**이다. 모든 50장의 검출 로그가 없으면 실패한다. 이 회차의 지연은 합성 지연과 섞지 않는다. 가짜 adb 시험도 이 첫 프레임·비반복 순서를 반영하지만 실제 APK 실행을 검증한 것은 아니다.

## 일치 비교

```sh
python -m mobile.tools.e01_phone_agreement \
  --phone "$SESSION_DIR/detections.json" --inputs "$PHONE_JOB_OUT/input_manifest.json" \
  --reference "$COLAB_REFERENCE" --labels "$VAL50_LABELS" --out "$AGREEMENT_JSON"
```

reference나 labels가 없으면 해당 인수를 빼면 된다. 결과에는 각각 `없음`이 남고, 기준 없는 대응 수를 만들지 않으며 라벨 없는 정밀도·재현율을 계산하지 않는다. 도구 입력은 real 기록으로 제한한다. 회차·조건마다 따로 실행한다.

새 호스트 도구의 로컬 입력 형식(공용 계약 변경 아님):

- 기준 JSON: schema=`nova508.e01.phone_reference/v1`, frame=`exif_applied`, confidence=0.25, selection_sha256, model_sha256, images 객체. images의 key는 선택 alias이고 값은 sha256, width, height, n_det, dets(위 6열)이다. 기준 검출은 상한으로 잘리지 않은 전체 운영점 결과여야 한다.
- 라벨 JSON: schema=`nova508.e01.phone_labels/v1`, frame=`exif_applied`, selection_sha256, images 객체. 값은 sha256, width, height, boxes이다. boxes는 `[x,y,w,h,classIndex]` 목록이며 정상 이미지는 빈 목록이다.

모델·선택·이미지 SHA와 EXIF 적용 크기를 대조한다. 각 이미지의 첫 프레임을 선택하며 중복 관측 수를 남긴다. warmup 검출도 비교에는 쓸 수 있지만 지연 요약과 구별한다. 해당 이미지의 관측 중 하나라도 n_det과 저장 수가 다르면 상한에 걸린 프레임/원 수/저장 수를 표시하고 그 이미지를 전체 합계에서 제외한다. 누락 이미지는 따로 표시한다. 남은 이미지에서 같은 클래스의 IoU ≥ 0.5 후보를 IoU 내림차순으로 일대일 대응하고 각 대응의 점수 차를 기록한다. 동점은 원 인덱스 순이다. 라벨 평가는 conf ≥ 0.25 검출을 점수 내림차순으로 처리해 미사용 라벨 중 최대 IoU와 대응하고, 제외되지 않은 이미지들의 TP/FP/FN을 합산한 정밀도·재현율을 낸다. 분모 0은 null이다. **mAP는 계산하지 않는다.**

## 데스크톱 FP32 기준

합성 폰 job의 `input_manifest.json`과 `synthetic_inputs/`를 그대로 입력한다. 정밀도는 TFLite FP32 고정이며 ONNX FP32는 `--onnx`로 추가한다.

```sh
python -m mobile.tools.e01_desktop_baseline \
  --publication "$E01_PUBLICATION" --publication-id <job_id> --model fedavg \
  --inputs "$E01_PHONE_OUT" --threads 1 --warmup 10 --samples 50 --reps 3 \
  --onnx --out "$HOST_BASELINE_JSON"
```

host CPU·Python/OS/아키텍처·논리 CPU 수·스레드 수·runtime을 기록한다. 같은 이미지 SHA를 확인하고 디코드·PIL bilinear letterbox는 시간 측정 밖에서 처리한다. 시간 범위는 기존 runner.run의 layout/set/invoke/get이다. 각 회차마다 워밍업을 분리하며 p50/p95/mean과 회차 중앙값·범위를 기록한다. ONNX runtime이 없으면 unavailable로 기록하고 설치하지 않는다. 필수 TFLite 실패나 runtime 오류는 실패다. `platform=host`이고 폰의 모델 단계 시간과 직접 섞어 속도비를 주장하지 않는다.

## 검증과 주장 범위

기본 시험은 `python -m pytest tests/mobile tests/export/test_mobile_tools.py tests/export/test_mobile_fixtures.py tests/export/test_mobile_gitignore.py -q`로 실행한다. 새 폰 시험은 가짜 adb만 쓰고 실제 subprocess 호출을 금지한다. 설치·실폰 접근이나 모델 다운로드는 시험에 포함하지 않는다.

합성 입력으로 실제 사진의 검출 성능·디코드 지연을 주장하지 않는다. 한 기기·선택된 모델/입력/가속 조건에 한정한다. 폰 mAP는 없으며 배터리 %로 J/frame을 계산하지 않는다. 실제 S22+의 nested model/input 경로, 전송 복구, run-as 권한, CPU/GPU/NPU 실행과 위임 근거는 실행 담당자의 실폰 실행 전까지 미확인이다.

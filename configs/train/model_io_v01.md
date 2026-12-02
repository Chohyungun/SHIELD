# nova508.model_io/v0.1 — 모델 입출력 계약(정본)

- 상태: `draft` — 변경 시 판본을 올리고 모바일·서버 호환성을 확인한 뒤 승인한다.
- 기계 판독본은 `configs/train/model_io_v01.yaml` 이다. 그 안의 `code_refs` 는 시험이 줄 내용을 대조한다.
- 기하 골든 정본(합성)은 `configs/train/geometry_golden_v01.json` 이다. sha256 은 `c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1` 이다.
- 코드 줄 번호는 커밋 528c6e9 기준이다. 이 범위의 training · configs 내용은 최종 평가 실행 코드 9e24178 과 같다.
- [구판 v0 YAML](model_io_v0.yaml)과 `golden_detections_v0.json`은 이전 입력·출력과 시험을 대조할 때 쓰며 파일 지문을 고정한다. 현행 입출력과의 차이는 §10에 적었다. 구판의 `status: draft`는 앱과 서버의 호환성 검토와 승인이 남았음을 나타낸다. YOLO26n의 `unconfirmed`는 당시 변환 모델의 출력 형식을 확인하지 못했다는 뜻이다.

## 1. 범위 · 주장 경계

- 다루는 것은 다음과 같다.
  - 좌표 기하: 입력 프레임, letterbox, 좌표 순방향 · 역방향, 자르기, 유지
  - 정규화 · 채널 · dtype 선언
  - 출력 텐서의 의미
  - 후처리 순서와 profile
  - 클래스 맵 참조
- 아래 항목은 별도 [E01 변환·검증 안내](../../export/colab/README-e01.md)와 [Android 기준 자료 안내](../../export/colab/README-e01-phone-ref.md)에서 다룬다.
  - 화소 보간 오차(cv2 대 Android Bitmap)
  - 모델 변환 · delegate 의 수치 오차
  - FP16 · INT8 정확도
  - 실폰 성능
- 기하 골든 통과를 변환 · 양자화 정확도 통과라고 부르지 않는다. 합성 골든 통과를 실폰 동작이라고 부르지 않는다.

## 2. EXIF를 적용한 입력 프레임

- **해독.** EXIF Orientation 을 적용한 다음 RGB 로 바꾼다. 이 적용 프레임이 라벨 프레임이다. 라벨 크기와 상자는 이 프레임 좌표를 그대로 쓰고, 상자를 다시 회전하지 않는다.
  - 코드: `training/data.py:233-248` `decode_rgb`
  - 쓰는 함수는 Pillow 13.0.0 `ImageOps.exif_transpose` 이다(`PIL/ImageOps.py:759-768`).
- **적용 프레임 크기.** 저장 크기가 (w_s, h_s) 일 때, o ∈ {5, 6, 7, 8} 이면 (w, h) = (h_s, w_s) 이고 그 밖에는 (w_s, h_s) 다.
- **화소 index 대응** (x_s, y_s) → (x_a, y_a):

  | o | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | (x_a, y_a) | (x, y) | (w_s−1−x, y) | (w_s−1−x, h_s−1−y) | (x, h_s−1−y) | (y, x) | (h_s−1−y, x) | (h_s−1−y, w_s−1−x) | (y, w_s−1−x) |

  Pillow 의 대응표는 2 FLIP_LEFT_RIGHT · 3 ROTATE_180 · 4 FLIP_TOP_BOTTOM · 5 TRANSPOSE · 6 ROTATE_270 · 7 TRANSVERSE · 8 ROTATE_90 이다. 골든 `orientation_map` 이 o = 1..8 각각을 고정한다.
- **크기 검사.** 적용 프레임 크기가 라벨 크기와 다르면 오류다(`training/data.py:243-247`).
- **1~8 밖의 값(현재 동작 기술).** 0 이나 9 이상은 회전 없이 원본 그대로 쓰이고, 거부되지 않는다(`PIL/ImageOps.py:801-802`).
  - 앱도 같게 처리한다.
  - 거부 규칙으로 바꾸려면 별도 승인이 필요하다.
- **letterbox 기준.** letterbox 는 적용 프레임 크기로 계산한다(`training/data.py:303`).
- **앱 입력 규칙.**
  - 파일 입력은 EXIF 를 적용한 뒤 크기를 확인한다.
  - 이미 회전된 파일은 EXIF=1 로 표시해 이중 회전을 막는다.
  - 카메라 경로는 회전이 끝난 bitmap 을 프레임으로 쓴다.
  - 학습 코드에는 이에 대응하는 부분이 없다.

## 3. letterbox의 binary64 연산 순서

원본 프레임을 (w, h), 입력을 (W, H) 라 하고, n 은 w 또는 h 다. fl(·) 은 IEEE-754 binary64 로 올바르게 반올림(동점 짝수)한 값이다. rint 는 binary64 값을 동점 짝수로 정수에 반올림한다.

1. `r = min(fl(W/w), fl(H/h))` — `training/preprocess.py:42`. r 은 참고값이다.
2. `s = fl(n·r)`, `new = max(1, rint(s))` → new_w, new_h — `training/preprocess.py:43`
3. `pad_x = ⌊(W − new_w)/2⌋`, `pad_y = ⌊(H − new_h)/2⌋`. 남는 1픽셀은 오른쪽 · 아래로 간다 — `training/preprocess.py:44`
4. 축별 실제 배율 `sx = new_w/w`, `sy = new_h/h` — `training/preprocess.py:29-35`

재현 예: Python 은 `max(1, round(n * min(W / w, H / h)))`, Kotlin 은 `maxOf(1, Math.rint(n * minOf(W.toDouble() / w, H.toDouble() / h)).toInt())`.

**부적합한 계산.** 아래 방식은 이 정의와 다른 값을 낼 수 있다.
- float32 로 계산하기
- 곱 · 나눗셈 순서 바꾸기(예: `n*W/w`)
- 동점을 올림으로 처리하기(Java `Math.round`, Kotlin `roundToInt`)
- 정확 유리수로 계산하기

**정확 유리수와의 차이.** 이 정의는 정확 유리수 계산과 드물게 1픽셀 다르다. 예를 들어 7424×725 → 640×640 에서 정확값 725·640/7424 = 62.5 는 동점이라 62 가 되지만, binary64 곱이 62.50000000000001 이므로 **63** 이 정본이다. 골든 사례 `binary64_tie` 가 이 경우를 고정한다.

이 정의를 정본으로 삼은 이유는 E01 학습과 최종 평가 실행 코드가 이 계산으로 돌았기 때문이다(검증 규칙). 좌표 기준값(§4)은 여전히 정확 유리수다.

**화소 연산(기하 골든 밖).** 채움값은 114(`training/preprocess.py:14`)이며, 학습 코드는 `cv2.INTER_LINEAR`로 크기를 바꾼 뒤 캔버스를 채운다(`training/preprocess.py:50-52`). [전처리 모듈](../../training/preprocess.py) 첫 줄의 이전 절 번호는 이 패딩·리사이즈 규칙을 가리킨다. 그 소스의 바이트는 [E01 변환용 학습 지문 목록](../../export/e01_training_pins.json)에 고정돼 있다.

**입력 크기.** E01 은 640×640 이다(`configs/train/e01_v1.yaml:16-18`). 설정은 32 이상의 32 배수만 받는다(`training/config.py:28-32`).

## 4. 좌표 변환 · 자르기 · 유지

- **순방향(라벨 → 입력).** `x_in = x·new_w/w + pad_x`, `y_in = y·new_h/h + pad_y`. 자르지 않는다.
  - 코드: `training/preprocess.py:56-60` `boxes_to_input`, 증강하지 않는 경로의 호출은 `training/data.py:305`
- **역방향(모델 → 원본 프레임).** `x = (x_in − pad_x)·w/new_w`, `y = (y_in − pad_y)·h/new_h`. 그다음 [0, w] × [0, h] 로 자른다.
  - 코드: `training/preprocess.py:63-67` `boxes_to_original`. 코드는 `/sx` 꼴이고, binary64 로 수 ULP 다를 뿐이다.
  - 공통 r 로 나누는 방식은 부적합하다. 4032×1816 → 640 에서 세로가 어긋난다.
- **유지.** 자른 뒤 `x2 > x1` 이고 `y2 > y1`(엄격 부등호)인 상자만 남긴다.
  - 코드: `training/postprocess.py:85-89` `to_original_boxes`, 평가 경로의 호출은 `training/evaluate.py:504-505`
- **허용오차.** 좌표 기준값은 정확 유리수이고, 구현은 binary64 로 아무 연산 순서나 써도 된다. 좌표는 max_abs ≤ 1e-6 px, rtol 0 이어야 한다. 크기 · 패딩 · r · 유지 여부 · 개수는 정확히 일치해야 한다.
- **float32 구간(1e-6 주장 밖).** cxcywh → xyxy 변환은 float32 로 한다(`training/postprocess.py:66`, `training/postprocess.py:69-70`). 640 축척에서 ULP 는 약 6e-5 px 다. 그래서 기하 골든은 이 변환 **뒤**의 xyxy 에서 시작한다.

## 5. 정규화 · 채널 · dtype · 배치

| 항목 | 값 | 코드 |
|---|---|---|
| 채널 · dtype | RGB, uint8 HWC | `training/data.py:233-248` |
| 축 순서 | HWC → CHW | `training/data.py:331` |
| 배치 | NCHW 로 쌓기 | `training/data.py:339-341` |
| 정규화 | float32, ÷255, mean/std 없음 | `training/evaluate.py:495-496`(평가), `training/engine.py:94`(학습) |
| TFLite 배치 | NHWC(선언값, v0 계승) | `configs/train/model_io_v0.yaml:25`. 학습 코드는 이 꼴을 만들지 않는다. 변환물의 입력 dtype · scale/zp 는 모바일에서 읽는 sidecar 가 선언한다 |

## 6. 출력 텐서

- **raw 꼴.** `[B, 4+nc, A]`, float32 다.
  - 행 0~3 은 cx, cy, w, h 이고 letterbox 입력 픽셀 단위다.
  - 행 4.. 는 시그모이드를 거친 클래스 점수다. objectness 는 없다.
  - 근거: ultralytics 8.4.184 `nn/modules/head.py:206-217` `_inference`, `nn/modules/head.py:219-226` `_get_decode_boxes`(`* self.strides` → 입력 픽셀).
  - 학습 평가 호출 지점은 `training/evaluate.py:495-496` 이다. 출력이 tuple 이면 `[0]` 을 쓴다.
- **앵커 수.** `A = (H/8)(W/8) + (H/16)(W/16) + (H/32)(W/32)`(`configs/train/model_io_v0.yaml:31`). E01(yolo11n, nc=1, 640²)은 `[1, 5, 8400]` 이다.
- **좌표 단위 `box_units`.** 변환 파일마다 sidecar에 `input_px` 또는 `normalized_input`을 선언한다.
  - normalized_input 이면 x · w 에 W 를, y · h 에 H 를 **한 번만** 곱해 입력 픽셀로 되돌린다.
  - 학습 코드에는 normalized 경로가 없다.
  - 설치된 ultralytics 의 `utils/export/litert.py:75` 는 LiteRT export 에서 좌표 채널을 입력 크기로 정규화한다고 적고 있다. 실제 변환물이 어느 쪽인지는 미확인이다(§11).
- **로드 거부.** 끝단 NMS 가 포함된 모델(end2end)을 raw 로 읽지 않는다. shape · nc · classes 가 선언과 다르면 앱이 로드를 거부한다.

## 7. 후처리와 실행 프로필

1. 앵커마다 최고 점수 클래스 하나(argmax)를 고른다 — `training/postprocess.py:71`
2. `score ≥ conf` 인 것만 남긴다 — `training/postprocess.py:72`
3. 클래스별 NMS(torchvision `batched_nms`)를 적용하고 상위 max_det 개를 남긴다 — `training/postprocess.py:74`
   - IoU > iou 이면 억제한다.
   - 결과는 점수 내림차순이고, NMS 뒤에 상위 max_det 개를 자른다.
   - NMS 전 후보 수에는 상한이 없다.

| profile | eval | deploy | 근거 |
|---|---|---|---|
| `e01-scratch-nc1` | conf 0.001 · iou 0.7 · max_det 300 | conf 0.25 · iou 0.7 · **max_det 300** | `configs/train/e01_v1.yaml:28-32` |
| `base`(v0 · 합성 smoke) | conf 0.001 · iou 0.7 · max_det 300 | conf 0.25 · iou 0.7 · max_det **100**(변경 없음) | `configs/train/base.yaml:46-50`, 기본값 `training/config.py:84-88` |

- 배포 상한 300은 E01 프로필에 적용한다. 기본 프로필의 배포 상한은 100이다.
- [중간 과제 스크래치 모델 설정](../../export/configs/m507_yolo11n_640.yaml)은 변환 도구의 별도 프로필이다. 이 문서의 학습 프로필은 그 설정을 덮어쓰지 않는다.

## 8. 레코드와 클래스 맵

**학습 레코드.**
- bbox 는 원본 프레임 픽셀 COCO xywh 이고 소수 3자리다. score 는 소수 6자리다. 둘 다 binary64 값을 동점 짝수로 반올림한다.
  - 코드: `training/postprocess.py:21-22`, `training/postprocess.py:113-116`
- 서버(v0 · v0.2)는 좌표를 3자리 HALF_UP 으로 반올림한다. 학습 레코드와 서버 정규화는 각각의 반올림 규칙을 유지한다.
- 순서는 반올림 뒤 (−score, det_index, x, y) 다(`training/postprocess.py:119`). 사건 배열은 [Android 후처리](../../mobile/app/src/main/java/org/nova508/ondevice/inference/Postprocess.kt)의 검출 순서를 따르고 순번을 기록한다. 학습 레코드의 정렬 기준은 위와 같다.

**레코드 판본.** 학습 레코드의 `model_io_version` 은 `nova508.model_io/v0` 그대로 둔다(`training/postprocess.py:20`). 최종 평가 실행 코드가 고정돼 있기 때문이다. 대응은 다음과 같다.

| 학습 레코드(v0 표기) | v0.1 |
|---|---|
| 프레임 = EXIF 적용 프레임(코드 동작, v0 yaml 문구와 다름) | §2 와 같다 |
| 새 크기 `max(1, round(n*r))` binary64 | §3 과 같다 |
| 축별 역변환 · 자르기 · 엄격 유지 | §4 와 같다 |

**필드 대응.** 레코드 `det_index` 는 사건 `class_index` 이고, 레코드 `aihub_id` 는 사건 `category_id` 다. 레코드 `det_index` 는 사건 `detection_index` 가 **아니다**.

**배포 클래스 맵 `e01-scratch-nc1-v1`**.
- 한 행: index 0 ↔ category_id 302. nc = 1.
- parent 는 `aihub71447-cmap-v0` 이다. 상위 맵 [data/class_map_v0.yaml](../../data/class_map_v0.yaml)에서 302는 det_index 6이다. parent 파일의 sha256 과 클래스 맵의 정준 digest 는 계산 방식이 달라 같은 값이라고 쓰지 않는다.
- 학습 코드의 근거 줄:
  - `configs/train/e01_v1.yaml:22` `det_classes: [302]`
  - `training/config.py:161-162`(det_classes 개수 = nc)
  - `training/data.py:98` remap {6: 0}
- 학습 산출물의 `class_map_version` 은 `"<서브셋 classes.yaml 판본>+select[302]"` 꼴이다(`training/data.py:99`, `training/data.py:193`). 이것은 학습 출처 문자열이고 배포 맵 이름이 아니다.
- 클래스 맵은 서버에 등록하고 변환 과정에서 sidecar를 쓴다. 학습 코드에서는 배포 맵 파일을 쓰지 않는다. 중간 과제 설정의 `m507-scratch-nc1` 맵(class_id 0)은 E01과 분리한다.

## 9. 기하 골든 v0.1(승인 9 + 보강 5 + 방향표)

**파일.**
- `configs/train/geometry_golden_v01.json`, sha256 `c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1`.
- UTF-8(BOM 없음). 바이트는 `json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"` 로 만든다.
- 생성기는 `training/geometry_golden.py` 다(`python -m training.geometry_golden --write`, 파일이 있으면 거부).
  - 오라클은 구현(`training.preprocess` · `training.postprocess`)과 numpy · cv2 를 import 하지 않는다.
  - 크기는 `float(Fraction)` 으로 binary64 를 흉내 내 계산한다. 좌표 · 유지 여부는 정확 유리수로 계산한다.

**최상위 필드.** `schema`(`nova508.model_io.geometry_golden/v0.1`), `model_io_version`, `synthetic: true`, `scope`(§1 의 주장 경계 문장 포함), `generator`, `tolerance`, `orientation_map`, `cases[]`.

**사례(`cases[]`).**
- `approved9` 9종: wide_axis_scale · tall · rectangular_input · odd_padding · half_even_down · half_even_up · minimum_dimension · clip_and_discard · empty. 입력은 정합안 제안 JSON 과 같다.
- `supplement` 5종: square · exif6_portrait · exif8_axis_scale · exif3_no_swap · binary64_tie.
- 각 사례의 필드:
  - `stored_wh` · `exif_orientation` · `frame_wh` · `input_wh`
  - `letterbox{r_binary64, new_wh, pad_ltrb, scale_xy_rational, new_wh_exact_rational, binary64_differs_from_exact}`
  - `forward{frame_xyxy, expected_input_xyxy, expected_input_xyxy_rational}`
  - `inverse{input_xyxy, expected_frame_xyxy, expected_frame_xyxy_rational, retain, expected_record_xywh}`
- 실수 필드는 정확 유리수를 binary64 로 올바르게 반올림한 최단 표기다. 같은 값을 `"p/q"` 문자열로도 둔다.

**`orientation_map`.** 저장 크기 5×3, 표지 화소 (1, 0) 의 o = 1..8 별 `frame_wh` · `point_xy` 다.

**허용오차.**
- 정수 · retain · 개수 · `r_binary64` 는 정확히 일치해야 한다.
- 좌표는 max_abs ≤ 1e-6 px, rtol 0.
- `expected_record_xywh` 는 정확히 일치해야 한다. 이 정확 일치가 성립하는 이유는 다음과 같다(검증 규칙).
  - 좌표 x1 · y1 은 구현 오차가 1e-6 px 이하다. 폭 · 높이는 두 좌표의 차라 오차가 최대 2e-6 px 까지 합쳐진다.
  - 생성기는 레코드 값마다 가장 가까운 소수 3자리 반올림 경계 (k+½)/1000 까지의 거리를 정확 유리수로 계산한다. 이 거리가 2·`coords_abs_px` = 2e-6 px 이하이면 생성을 거부한다(`RECORD_BOUNDARY_MARGIN_PX`, `COORDS_ABS_PX` 에서 유도).
  - 그러므로 좌표 허용오차를 지킨 구현의 값은 기대값과 같은 쪽에 있다. 동점 짝수(B)로 반올림하든 HALF_UP(서버)으로 반올림하든 같은 소수 3자리가 나온다.
  - binary64 뺄셈 자체의 반올림(1e-12 px 수준)은 아래 최소 거리에 비해 무시할 수 있다.
  - 현재 14종에서 경계까지 최소 거리는 **1/6000 px**(약 1.67e-4 px)다. 이 값은 wide_axis_scale 의 y = 454/3, exif8_axis_scale 의 x = 454/3, rectangular_input 의 y = 1589/3 에서 나온다.
- 유지 판정에 쓰이는 폭 · 높이는 정확히 0 이거나 1e-3 px 이상이다.

**배포.**
- 앱의 Python 및 Kotlin 시험과 서버 시험에서는 파일을 바이트 그대로 복사하고 먼저 SHA-256을 대조한다.
- 바꿀 때는 새 판본 파일을 쓰고 덮어쓰지 않는다.
- 소비 의무:
  - 앱 시험은 `inverse` 전부(크기 · 패딩 · r · 좌표 · retain · record)와 `orientation_map` 을 대조한다.
  - `forward`는 학습 경로용이다. 앱 시험에서는 선택 항목이다.
  - 서버 시험은 `expected_record_xywh` 를 서버 3자리 HALF_UP 정규화와 대조한다.
- 복사와 대조는 채택(독립 검토와 승인) 뒤에 한다.

**골든이 잡지 못하는 것.**
- 레코드 반올림 방식(동점 짝수 대 HALF_UP): 골든이 경계 값을 피하므로 차이가 드러나지 않는다. 설계상 그렇다.
- 화소 보간, 모델 출력 수치, 실폰 동작: 범위 밖이다(§1).
- 다중 검출 정렬 · 점수 동점 · NMS: 이 골든은 유지되는 상자가 하나 이하인 사례만 담으므로 검증 범위가 아니다.

## 10. v0 대비 차이(v0 파일은 바꾸지 않음)

| # | v0 문구 | 현재 코드 = v0.1 |
|---|---|---|
| d1 | EXIF 거부(`configs/train/model_io_v0.yaml:11`) | EXIF를 적용한다(`training/data.py:233-248`) |
| d2 | 새 크기 `round(w * r)`, `max(1, ·)` 없음(`configs/train/model_io_v0.yaml:15`) | `max(1, ·)` 를 둔다(`training/preprocess.py:43`) |
| d3 | 새 크기의 연산 정의가 불명확(정확 유리수로 읽힘) | binary64 연산 순서(§3) |
| d4 | EXIF 1~8 밖 값 규정 없음 | 항등(현재 동작 기술, §2) |
| d5 | deploy max_det 100(`configs/train/model_io_v0.yaml:40`) | profile 별: E01 300, base 100(§7) |

v0 골든의 반올림 경계 회피 규칙(`training/golden.py:98-105`, 1000·v 축척 1e-6)은 v0.1 골든에서 좌표 허용오차에 묶어 강화했다. 경계 거리가 2e-6 px(1000·v 축척 2e-3)보다 커야 한다(§9).

## 11. 미확인(추정으로 채우지 않음)

- 변환 모델(TFLite · ONNX 등)의 tensor metadata(shape · dtype · box_units · quant scale/zp): 학습 검토에서는 변환 파일을 열지 않았다. 변환 단계에서 sidecar와 함께 확정한다.
- Android 에서 EXIF Orientation 값이 1~8 밖일 때(0 · 미설정 · 9 이상) 어떤 값으로 들어오는지: 앱에서 확인할 항목이다.
- 실제 E01 result 의 `class_map_version` 문자열 값: 형식만 코드로 확인했고 값은 열지 않았다.
- 배포 APK · 과거 큐 건수: 학습 검토 범위에서 제외했다.
- 화소 보간 비교는 [Android 기준 자료 안내](../../export/colab/README-e01-phone-ref.md)를, FP16·INT8 저하 기준은 [E01 변환·검증 안내](../../export/colab/README-e01.md)를 참고한다.
- record → 사건 대조 어댑터: 이 판본은 §7 · §8 의 규칙 문장까지만 둔다. 어댑터는 앱에서 생성한 골든이 나온 뒤 정한다.

참고: Colab 스냅샷 허용 목록(`training/colab_entry.py:43-50`)에 `configs/train/` 와 `training/` 이 들어 있다. 따라서 이 판본 이후 커밋의 스냅샷 바이트는 달라진다. 최종 평가는 9e24178 묶음만 쓴다.

# 실행 안내

[README](../README.md)

## 서버·웹 합성 시연

Python 3.11, uv를 사용합니다. 의존성 설치에는 네트워크가 필요하지만 합성 시연 자체는 외부 서비스나 모델 파일을 사용하지 않습니다.

```bash
uv sync --extra server --extra dev
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run python -m uvicorn server.app:create_app --factory --host 127.0.0.1 --port 8000
```

다른 터미널에서 같은 로컬 시연 토큰을 지정합니다.

```bash
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run python -m server.tools.replay --base-url http://127.0.0.1:8000 --n 6
```

`replay`는 full, roi, metadata 정책마다 6건씩 총 18건의 합성 사건을 보냅니다. 사진도 스크립트에서 생성합니다. 서버는 검사 기록과 보고서를 `.scratch/server/`에 저장합니다. 같은 seed로 다시 보내면 event_id 중복 처리를 확인할 수 있습니다.

| 주소 | 화면 |
|---|---|
| `http://127.0.0.1:8000` | 검사 목록 |
| `http://127.0.0.1:8000/healthz` | 서버 상태 |

서버는 토큰이 없는 쓰기 요청을 거부합니다. 예시 토큰은 로컬 합성 시연에만 사용하며 외부 서버에서는 자체 토큰과 접근 정책을 설정합니다. Discord 알림의 기본값은 dry-run입니다.

## Python 시험

```bash
uv sync --extra server --extra detection --extra fl --extra dev
uv run pytest tests/data tests/server tests/llm tests/vlm -q
uv run pytest tests/train -q
```

변환 시험은 Python 3.11용 ONNX와 TensorFlow 등 변환 패키지를 설치할 수 있는 환경에서 실행합니다.

```bash
uv run --extra server --extra detection --extra fl --extra export --extra dev pytest tests/export -q
```

기본 pytest 설정은 `resource_heavy` 시험을 제외합니다. Android 네이티브 환경이나 별도 입력 자료가 필요한 시험은 건너뛸 수 있습니다. 통과한 수와 건너뛴 수를 함께 확인하세요. 실제 가중치로 변환하는 절차는 [모델 변환](#모델-변환)을 참고하세요.

## Android

JDK 17, Android SDK 36을 준비합니다. 앱의 최소 Android API는 29입니다. 저장소 루트에서 다음 명령을 실행합니다.

```bash
(cd mobile && ./gradlew testDebugUnitTest assembleDebug)
```

모델은 APK에 포함하지 않습니다. TFLite와 같은 모델의 sidecar를 앱 전용 models 폴더에 넣어야 합니다. 카메라·이미지·동영상 입력을 지원하며 측정용 실행 도구는 `mobile/tools/phone_session.py`에 있습니다. 아래 명령도 저장소 루트에서 실행합니다.

```bash
uv run python -m mobile.tools.phone_session --help
uv run --extra detection python -m mobile.tools.synth_media --help
```

Android 단위시험이나 빌드 성공을 실제 폰의 정확도·속도 측정 결과로 해석하지 않습니다.

## 학습

저장소 루트에서 Python 3.11 프로젝트 환경에 검출과 연합학습 의존성을 설치합니다. Python 시험이나 서버도 사용할 경우 같은 `uv sync` 명령에 각각 `--extra dev`나 `--extra server`를 더합니다.

```bash
uv sync --extra detection --extra fl
uv run --extra detection --extra fl python -m training.run --help
uv run --extra detection --extra fl python -m fl.simulate --help
```

학습은 설정 파일과 승인된 입력·초기 가중치를 명시해 실행합니다. 실제 데이터와 가중치, 학습 승인 기록은 배포하지 않습니다. `configs/train/smoke_synthetic.yaml`은 합성 입력 확인용입니다. 실제 자료를 합성 입력이라고 선언해 경로 검사를 우회하면 안 됩니다.

## 모델 변환

저장소 루트에서 Python 3.11용 ONNX·TensorFlow 등 변환 의존성을 설치할 수 있는 환경을 사용합니다.

```bash
uv sync --extra detection --extra export
uv run --extra detection --extra export python -m export.cli --help
```

`uv sync`는 지정한 의존성으로 환경을 맞춥니다. 같은 환경에서 학습과 변환을 모두 할 때는 실행하는 명령에 필요한 추가 의존성을 함께 지정하세요.

## 언어모델

[언어모델 안내](../llm/README.md)에는 생성·임베딩·Q4 변환의 기술 시험 흐름이 있습니다. `vlm/`은 데이터 준비용 도구이며 휴대폰의 실시간 검출 경로와 별개입니다. 유료 API나 GPU 실행은 별도 설정·예산·승인 기록이 필요합니다. 공개된 예전 실행 설정은 새로운 실행 허가가 아닙니다.

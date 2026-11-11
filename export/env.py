"""외부 호출 차단용 환경 변수. ultralytics · onnx2tf 를 import 하기 전에 부른다.

- YOLO_OFFLINE=1: ultralytics import 때의 DNS 확인(is_online) 을 끈다.
- YOLO_AUTOINSTALL=0: ultralytics 의 누락 패키지 자동 pip 설치를 끈다.
- YOLO_CONFIG_DIR: 설정 파일을 쓸 위치(시험은 임시 디렉터리).
onnx2tf 의 표본 데이터 다운로드는 환경 변수로 못 막는다 — to_tflite 가 보정 데이터를 항상 넘기고
내장 대조(check_onnx_tf_outputs_*) 를 끈다.
"""

from __future__ import annotations

import os
from pathlib import Path

OFFLINE_ENV = {
    "YOLO_OFFLINE": "1",
    "YOLO_AUTOINSTALL": "0",
    "YOLO_VERBOSE": "False",
    "TF_CPP_MIN_LOG_LEVEL": "2",
}


def apply_offline_env(config_dir: str | os.PathLike | None = None) -> dict[str, str]:
    """차단 변수를 강제로 세운다(기존 값이 있어도 덮는다). 세운 값을 돌려준다."""
    applied = dict(OFFLINE_ENV)
    if config_dir is not None:
        applied["YOLO_CONFIG_DIR"] = str(Path(config_dir))
    os.environ.update(applied)
    return applied

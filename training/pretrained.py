"""승인된 공개 사전학습 체크포인트(가벼운 모듈 — torch · ultralytics 를 import 하지 않는다).

docs/REPRODUCIBILITY.md는 Colab VM에서 한 번 받는 가중치의 URL과 지문을 기록한다.
파일의 SHA-256과 바이트 수가 맞을 때만 불러온다.
"""

from __future__ import annotations

PRETRAINED = {
    "yolo11n": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "bytes": 5613764,
    },
}
APPROVED_PRETRAINED = {v["sha256"]: (arch, v["bytes"]) for arch, v in PRETRAINED.items()}

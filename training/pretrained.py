"""승인된 공개 사전학습 체크포인트(가벼운 모듈 — torch · ultralytics 를 import 하지 않는다).

근거: docs/REPRODUCIBILITY.md(표의 URL · sha256 · bytes, 실행 조건 의
"Colab VM 1회 직접 다운로드" 조항). 이 해시 · 바이트와 같은 파일만 신뢰 로드한다.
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

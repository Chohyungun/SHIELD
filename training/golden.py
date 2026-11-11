"""기준 출력 golden_detections_v0.json 생성기(입력·출력 규약-5, 조건 X1).

모델 출력은 손으로 정한 고정 수치(NMS 뒤, 레터박스 입력 좌표 xyxy)다 — 랜덤 모델 출력을 쓰면 플랫폼마다
부동소수 차이로 순서가 흔들린다. 반올림 경계(소수점 아래 .5)에 걸리는 값이 없도록 생성 때 검사한다.
재생성: `python -m training.golden --write`(파일이 이미 있으면 거부 — 계약을 바꿀 때만 지우고 다시 만든다).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.config import EvalCfg
from training.hashing import sha256_bytes
from training.postprocess import (
    BBOX_DECIMALS,
    MODEL_IO_VERSION,
    ModelIdent,
    PostCfg,
    detection_record,
    to_original_boxes,
)
from training.preprocess import letterbox_params

GOLDEN_PATH = "configs/train/golden_detections_v0.json"
# 데이터 클래스 매핑의 det_index 순서를 흉내 낸 합성 매핑.
GOLDEN_DET_AIHUB = (202, 203, 204, 205, 206, 301, 302, 303)
GOLDEN_CMAP = "golden-cmap-v0"
GOLDEN_IDENT = {
    "model_id": "yolo11n",
    "model_version": "golden:v0",
    "artifact_sha256": sha256_bytes(b"nova508 golden v0 synthetic artifact"),
}

CASES = [
    {
        "name": "wide_4032x1816_square640",
        "note": "가로 2.2:1 원본, 정사각 입력. 동점 정렬 · 원본 밖 자름 · 패딩 안 상자 버림을 포함",
        "image_wh": [4032, 1816],
        "input_wh": [640, 640],
        "model_output_input_xyxy": [
            [100.0, 200.0, 160.0, 240.0, 0.9, 3],
            [300.5, 250.3, 340.0, 300.0, 0.75, 0],
            [10.0, 300.0, 30.0, 320.0, 0.6, 2],
            [50.0, 300.0, 70.0, 320.0, 0.6, 2],
            [5.0, 400.0, 25.0, 420.0, 0.6, 1],
            [600.0, 170.0, 650.0, 190.0, 0.5, 7],
            [100.0, 10.0, 120.0, 30.0, 0.4, 5],
        ],
    },
    {
        "name": "tall_1080x1920_square640",
        "note": "세로 사진, 좌우 패딩. 왼쪽 패딩에 걸친 상자는 x=0 에서 자름",
        "image_wh": [1080, 1920],
        "input_wh": [640, 640],
        "model_output_input_xyxy": [
            [200.0, 100.0, 260.0, 180.0, 0.88, 4],
            [150.0, 500.0, 170.0, 560.0, 0.31, 6],
            [130.0, 300.0, 145.0, 320.0, 0.27, 0],
        ],
    },
    {
        "name": "wide_4032x1816_rect640x320",
        "note": "직사각 입력(RQ2 후보) — 세로 패딩 16",
        "image_wh": [4032, 1816],
        "input_wh": [640, 320],
        "model_output_input_xyxy": [[320.0, 100.0, 400.0, 150.0, 0.7, 1]],
    },
    {
        "name": "empty_4032x1816_square640",
        "note": "탐지 없음 — detections 는 빈 목록",
        "image_wh": [4032, 1816],
        "input_wh": [640, 640],
        "model_output_input_xyxy": [],
    },
]


def record_from_case(case: dict) -> dict:
    lb = letterbox_params(*case["image_wh"], *case["input_wh"])
    arr = np.array(case["model_output_input_xyxy"], dtype=np.float64).reshape(-1, 6)
    return detection_record(
        arr[:, :4],
        arr[:, 4],
        arr[:, 5].astype(np.int64),
        lb,
        ident=ModelIdent(**case["identifiers"]),
        det_aihub_ids=tuple(case["det_aihub_ids"]),
        class_map_version=case["class_map_version"],
        post=PostCfg(**case["postprocess"]),
        precision=case["precision"],
    )


def _assert_no_rounding_ties(case: dict) -> None:
    lb = letterbox_params(*case["image_wh"], *case["input_wh"])
    arr = np.array(case["model_output_input_xyxy"], dtype=np.float64).reshape(-1, 6)
    orig, _ = to_original_boxes(arr[:, :4], lb)
    vals = np.concatenate([orig.ravel(), (orig[:, 2:] - orig[:, :2]).ravel()]) * 10**BBOX_DECIMALS
    frac = np.abs(vals - np.floor(vals) - 0.5)
    if (frac < 1e-6).any():
        raise ValueError(f"{case['name']}: 반올림 경계 값 — 입력 수치를 바꿔라")


def build_golden_v0() -> dict:
    post = PostCfg.deploy_mode(EvalCfg()).as_dict()
    cases = []
    for c in CASES:
        case = {
            **c,
            "identifiers": dict(GOLDEN_IDENT),
            "class_map_version": GOLDEN_CMAP,
            "det_aihub_ids": list(GOLDEN_DET_AIHUB),
            "postprocess": post,
            "precision": "fp32",
        }
        _assert_no_rounding_ties(case)
        case["expected_record"] = record_from_case(case)
        cases.append(case)
    return {
        "model_io_version": MODEL_IO_VERSION,
        "synthetic": True,
        "description": "손으로 정한 NMS 뒤 모델 출력 → 경계 어댑터 결과. 실데이터 · 실모델 출력 아님",
        "model_output_columns": ["x1", "y1", "x2", "y2", "score", "det_index"],
        "model_output_coordinates": "letterbox input pixels",
        "cases": cases,
    }


def golden_bytes(obj: dict) -> bytes:
    """키 순서를 보존한다(레코드 필드 순서가 계약의 일부)."""
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = golden_bytes(build_golden_v0())
    if args.write:
        with open(Path(GOLDEN_PATH), "xb") as f:
            f.write(data)
    print(sha256_bytes(data))


if __name__ == "__main__":
    main()

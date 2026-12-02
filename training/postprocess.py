"""점수와 클래스별 NMS로 검출을 거르고 원본 프레임 픽셀 좌표로 되돌린다.

내부 계산은 레터박스 입력 좌표 xyxy 로 하고, 경계 밖으로 나가는 탐지 레코드만 이 모듈의
`detection_record` 한 곳에서 원본 픽셀 COCO xywh 로 바꾼다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torchvision.ops import batched_nms as _batched_nms

from training.config import EvalCfg
from training.preprocess import Letterbox, boxes_to_original

MODEL_IO_VERSION = "nova508.model_io/v0"
BBOX_DECIMALS = 3
SCORE_DECIMALS = 6
R_DECIMALS = 8


@dataclass(frozen=True)
class PostCfg:
    mode: Literal["eval", "deploy"]
    conf: float
    iou: float
    max_det: int

    @classmethod
    def eval_mode(cls, e: EvalCfg) -> PostCfg:
        return cls("eval", e.conf_eval, e.nms_iou, e.max_det_eval)

    @classmethod
    def deploy_mode(cls, e: EvalCfg) -> PostCfg:
        return cls("deploy", e.conf_deploy, e.nms_iou, e.max_det_deploy)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "conf": self.conf, "iou": self.iou, "max_det": self.max_det}


@dataclass(frozen=True)
class ModelIdent:
    model_id: str
    model_version: str
    artifact_sha256: str

    def __post_init__(self):
        if not self.model_id or not self.model_version:
            raise ValueError("model_id · model_version 은 비어 있으면 안 된다")
        h = self.artifact_sha256
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("artifact_sha256 은 소문자 hex 64자")


def postprocess_raw(
    raw: torch.Tensor, cfg: PostCfg
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """원출력 [B, 4+nc, A] → 이미지별 (입력 좌표 xyxy [N,4], score [N], det_index [N]).
    앵커마다 최고 점수 클래스 하나(argmax 단일 라벨), score ≥ conf, 클래스별 NMS, 점수 상위 max_det.
    """
    batched_nms = _agnostic_nms if isinstance(cfg, AgnosticNmsDiagnostic) else _batched_nms
    raw = raw.detach().float().cpu()
    out = []
    for r in raw:
        cx, cy, w, h = r[:4]
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        scores, cls = r[4:].max(0)
        keep = scores >= cfg.conf
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        idx = batched_nms(boxes, scores, cls, cfg.iou)[: cfg.max_det]
        out.append(
            (
                boxes[idx].double().numpy(),
                scores[idx].double().numpy(),
                cls[idx].numpy().astype(np.int64),
            )
        )
    return out


def to_original_boxes(boxes_in: np.ndarray, lb: Letterbox) -> tuple[np.ndarray, np.ndarray]:
    """입력 좌표 → 원본 픽셀 xyxy(잘라냄). 자른 뒤 폭 · 높이가 0 인 상자는 버린다(keep 마스크 반환)."""
    orig = boxes_to_original(boxes_in, lb)
    keep = (orig[:, 2] > orig[:, 0]) & (orig[:, 3] > orig[:, 1])
    return orig, keep


def detection_record(
    boxes_in: np.ndarray,
    scores: np.ndarray,
    det_index: np.ndarray,
    lb: Letterbox,
    *,
    ident: ModelIdent,
    det_aihub_ids: Sequence[int],
    class_map_version: str,
    post: PostCfg,
    precision: str = "fp32",
) -> dict:
    if not isinstance(class_map_version, str) or not class_map_version:
        raise ValueError("class_map_version 은 비어 있지 않은 문자열")
    orig, keep = to_original_boxes(np.asarray(boxes_in, dtype=np.float64).reshape(-1, 4), lb)
    dets = []
    for (x1, y1, x2, y2), s, c, k in zip(orig, scores, det_index, keep, strict=True):
        if not k:
            continue
        dets.append(
            {
                "det_index": int(c),
                "aihub_id": int(det_aihub_ids[int(c)]),
                "score": round(float(s), SCORE_DECIMALS),
                "bbox_xywh": [round(float(v), BBOX_DECIMALS) for v in (x1, y1, x2 - x1, y2 - y1)],
            }
        )
    dets.sort(key=lambda d: (-d["score"], d["det_index"], d["bbox_xywh"][0], d["bbox_xywh"][1]))
    return {
        "model_io_version": MODEL_IO_VERSION,
        "model_id": ident.model_id,
        "model_version": ident.model_version,
        "artifact_sha256": ident.artifact_sha256,
        "class_map_version": class_map_version,
        "precision": precision,
        "image_wh": [lb.w, lb.h],
        "input_wh": [lb.in_w, lb.in_h],
        "letterbox": {
            "r": round(lb.r, R_DECIMALS),
            "new_w": lb.new_w,
            "new_h": lb.new_h,
            "pad_x": lb.pad_x,
            "pad_y": lb.pad_y,
        },
        "postprocess": post.as_dict(),
        "detections": dets,
    }


class AgnosticNmsDiagnostic(PostCfg):
    """Validation-only suppression across classes while retaining original class IDs."""


def _agnostic_nms(boxes, scores, classes, iou):
    return _batched_nms(boxes, scores, torch.zeros_like(classes), iou)

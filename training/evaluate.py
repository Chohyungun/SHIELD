"""평가(구현 규약 제안 — 정의 확정은 검토 책임자의 평가 계약).

- mAP50:95 · mAP50: pycocotools, 평가 모드 탐지(conf 0.001 · max_det 300), maxDets = 평가 max_det, area all.
  클래스 평균은 GT 가 있는 클래스만(macro), GT 0 클래스는 None.
- 클래스 recall · 정상 이미지당 오탐: 배포 모드 탐지(conf τ · max_det 100), IoU ≥ match_iou,
  클래스 안 점수 내림차순 1:1 탐욕 매칭.
- E01 평가 계약 v1 지표(운영점 P/R · 정상 오탐 · 오류 분해 · 자체 mAP)는 `training.scoring` 이 같은 탐지로
  계산해 `contract` 키에 넣는다. 자체 mAP 와 pycocotools mAP 는 같아야 한다(test_train_scoring).
- test · holdout 은 `final=True` 로만 연다. 실행 · split 마다 1회(원장에 같은 run_id · split 이 있으면 거부), 열기
  전에 접근 기록(append-only)에 한 줄을 쓴다. holdout 은 동결 목록 sha256 이 있어야 연다. 최종 평가 명령은
  `training.final_eval`(평가 계약 v1 §4, 실행 조건). 학습 · val 선택 경로는 이 함수를 부르지 않는다.
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib.metadata
import io
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from training.config import EvalCfg
from training.data import (
    EVAL_ASSET_SPLITS,
    DetectionDataset,
    Item,
    SplitAccessError,
    SubsetIndex,
    make_loader,
    select,
)
from training.hashing import pretty_json_bytes
from training.postprocess import PostCfg, postprocess_raw, to_original_boxes
from training.scoring import ImageScore, contract_info, score_image, summarize
from training.store import Published, publish_bytes


class EvalAssetDenied(PermissionError):
    pass


class DuplicateFinalEval(EvalAssetDenied):
    """같은 실행 · split 의 두 번째 최종 평가 요청."""


@dataclass(frozen=True)
class Detections:
    """한 이미지의 탐지(원본 픽셀 xyxy)."""

    boxes_xyxy: np.ndarray
    scores: np.ndarray
    det_index: np.ndarray

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.scores)


def scorer_info(eval_cfg: EvalCfg | None = None) -> dict:
    e = eval_cfg or EvalCfg()
    return {
        "map": {
            "name": "pycocotools",
            "version": importlib.metadata.version("pycocotools"),
            "maxDets": e.max_det_eval,
            "area": "all",
            "mode": PostCfg.eval_mode(e).as_dict(),
        },
        "recall_fp": {
            "name": "nova508.greedy_recall/v0",
            "match_iou": e.match_iou,
            "mode": PostCfg.deploy_mode(e).as_dict(),
        },
        "contract": contract_info(e.conf_deploy, e.nms_iou, e.max_det_deploy),
    }


def _xyxy(item: Item) -> list[tuple[int, np.ndarray]]:
    return [(d, np.array([x, y, x + w, y + h])) for d, x, y, w, h in item.boxes]


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter)


def coco_map(items: list[Item], preds: dict[str, Detections], nc: int, max_det: int = 100) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_counts = [0] * nc
    for it in items:
        for d, *_ in it.boxes:
            gt_counts[d] += 1
    none = {
        "map50_95": None,
        "map50": None,
        "map50_95_per_class": [None] * nc,
        "map50_per_class": [None] * nc,
    }
    if not any(gt_counts):
        return none
    images, anns, dets = [], [], []
    for i, it in enumerate(items, start=1):
        images.append({"id": i, "width": it.width, "height": it.height})
        for d, x, y, w, h in it.boxes:
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": i,
                    "category_id": d + 1,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
        p = preds[it.image_key]
        for (x1, y1, x2, y2), s, c in zip(p.boxes_xyxy, p.scores, p.det_index, strict=True):
            dets.append(
                {
                    "image_id": i,
                    "category_id": int(c) + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(s),
                }
            )
    if not dets:
        zero = [0.0 if n else None for n in gt_counts]
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map50_95_per_class": zero,
            "map50_per_class": list(zero),
        }
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": c + 1, "name": str(c)} for c in range(nc)],
        }
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.maxDets = [1, 10, max_det]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"]  # [T, R, K, A, M] — area all = 0, maxDets max_det = 2

    def ap(p: np.ndarray) -> float | None:
        v = p[p > -1]
        return float(v.mean()) if v.size else None

    per = [ap(prec[:, :, k, 0, 2]) if gt_counts[k] else None for k in range(nc)]
    per50 = [ap(prec[0, :, k, 0, 2]) if gt_counts[k] else None for k in range(nc)]
    present = [v for v in per if v is not None]
    present50 = [v for v in per50 if v is not None]
    return {
        "map50_95": float(np.mean(present)),
        "map50": float(np.mean(present50)),
        "map50_95_per_class": per,
        "map50_per_class": per50,
    }


def greedy_recall(items: list[Item], preds: dict[str, Detections], nc: int, match_iou: float):
    tp, gt = [0] * nc, [0] * nc
    for it in items:
        p = preds[it.image_key]
        by_cls: dict[int, list[np.ndarray]] = {}
        for d, b in _xyxy(it):
            by_cls.setdefault(d, []).append(b)
        for c, boxes in by_cls.items():
            g = np.stack(boxes)
            gt[c] += len(g)
            mask = p.det_index == c
            cand, sc = p.boxes_xyxy[mask], p.scores[mask]
            used = np.zeros(len(g), dtype=bool)
            for j in np.argsort(-sc, kind="stable"):
                ious = _iou(cand[j], g)
                ious[used] = -1.0
                best = int(np.argmax(ious))
                if ious[best] >= match_iou:
                    used[best] = True
                    tp[c] += 1
    return tp, gt


def contract_records(
    items: list[Item], preds_eval: dict[str, Detections], preds_deploy: dict[str, Detections]
) -> list[ImageScore]:
    """계약 채점 재료. 묶음 = group_id."""
    out = []
    for it in items:
        gt = _xyxy(it)
        e, d = preds_eval[it.image_key], preds_deploy[it.image_key]
        out.append(
            score_image(
                it.image_key,
                it.group_id,
                it.is_normal,
                np.array([b for _, b in gt]).reshape(-1, 4),
                np.array([c for c, _ in gt], dtype=np.int64),
                (e.boxes_xyxy, e.scores, e.det_index),
                (d.boxes_xyxy, d.scores, d.det_index),
            )
        )
    return out


def score_detection_set(
    items: list[Item],
    preds_eval: dict[str, Detections],
    preds_deploy: dict[str, Detections],
    nc: int,
    match_iou: float = 0.5,
    max_det_eval: int = 100,
) -> dict:
    m = coco_map(items, preds_eval, nc, max_det_eval)
    tp, gt = greedy_recall(items, preds_deploy, nc, match_iou)
    per_recall = [t / g if g else None for t, g in zip(tp, gt, strict=True)]
    present = [r for r in per_recall if r is not None]
    normals = [it for it in items if it.is_normal]
    fp = [len(preds_deploy[it.image_key]) for it in normals]
    return {
        "n_images": len(items),
        "n_normal": len(normals),
        "gt_per_class": gt,
        **m,
        "recall_per_class": per_recall,
        "recall_macro": float(np.mean(present)) if present else None,
        "recall_micro": sum(tp) / sum(gt) if sum(gt) else None,
        "fp_per_normal_image": sum(fp) / len(normals) if normals else None,
        "normal_images_with_fp_fraction": sum(n > 0 for n in fp) / len(normals)
        if normals
        else None,
        "contract": summarize(contract_records(items, preds_eval, preds_deploy), nc),
    }


def read_access_log(access_log: Path) -> list[dict]:
    p = Path(access_log)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def append_access_row(access_log: Path, row: dict) -> None:
    """append-only 한 줄(잠금 · fsync). 기존 줄은 고치지 않는다."""
    Path(access_log).parent.mkdir(parents=True, exist_ok=True)
    with open(access_log, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)


def open_eval_set(
    index: SubsetIndex,
    split: str,
    *,
    silos: tuple[str, ...],
    experiment: str,
    final: bool,
    access_log: Path,
    run_id: str,
    checkpoint_sha256: str,
    frozen_manifest_sha256: str | None = None,
    extra: dict | None = None,
) -> list[Item]:
    """test · holdout 은 최종 평가로만, 실행 · split 마다 1회. 원장 줄은 추론 전에 쓴다(열람 = 1회 사용)."""
    if split not in EVAL_ASSET_SPLITS:
        return select(index, split, silos)
    if not final:
        raise SplitAccessError(f"{split} 는 최종 평가(final=True)로만 연다")
    if split == "holdout" and not frozen_manifest_sha256:
        raise EvalAssetDenied("holdout 은 비교군 체크포인트 동결 목록(sha256)이 있어야 연다")
    Path(access_log).parent.mkdir(parents=True, exist_ok=True)
    with open(access_log, "a", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)  # 확인 · 기록 사이 경합 차단
        for row in read_access_log(access_log):
            if row.get("run_id") == run_id and row.get("split") == split:
                raise DuplicateFinalEval(
                    f"{run_id} 의 {split} 최종 평가는 이미 {row.get('time_utc')} 에 열렸다(실행당 1회)"
                )
        items = select(index, split, silos, allow_eval_assets=True)
        row = {
            "event": "open",
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "run_id": run_id,
            "experiment": experiment,
            "checkpoint_sha256": checkpoint_sha256,
            "split": split,
            "silos": list(silos) if split != "holdout" else [],
            "n_images": len(items),
            "frozen_manifest_sha256": frozen_manifest_sha256,
            **(extra or {}),
        }
        lk.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        lk.flush()
        os.fsync(lk.fileno())
        fcntl.flock(lk, fcntl.LOCK_UN)
    return items


@torch.no_grad()
def predict(
    model,
    items: list[Item],
    *,
    root: Path,
    imgsz: tuple[int, int],
    posts: list[PostCfg],
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Detections]]:
    """모드별 이미지 탐지(원본 픽셀). 모델의 train/eval 모드는 끝나면 되돌린다."""
    was_training = model.training
    model.eval()
    ds = DetectionDataset(root, items, imgsz, augment=None)
    loader = make_loader(ds, batch_size, seed=0, stream="eval", epoch=0, shuffle=False)
    out: list[dict[str, Detections]] = [{} for _ in posts]
    try:
        for batch in loader:
            raw = model(batch["img"].to(device).float() / 255.0)
            raw = raw[0] if isinstance(raw, (list, tuple)) else raw
            for m, post in enumerate(posts):
                for key, lb, (b, s, c) in zip(
                    batch["image_keys"],
                    batch["letterboxes"],
                    postprocess_raw(raw, post),
                    strict=True,
                ):
                    orig, keep = to_original_boxes(b, lb)
                    out[m][key] = Detections(orig[keep], s[keep], c[keep])
    finally:
        model.train(was_training)
    return out


def evaluate_items(
    model,
    items: list[Item],
    *,
    root: Path,
    imgsz: tuple[int, int],
    eval_cfg: EvalCfg,
    device: torch.device,
    batch_size: int,
    nc: int,
) -> tuple[dict, dict[str, Detections]]:
    preds_eval, preds_deploy = predict(
        model,
        items,
        root=root,
        imgsz=imgsz,
        device=device,
        batch_size=batch_size,
        posts=[PostCfg.eval_mode(eval_cfg), PostCfg.deploy_mode(eval_cfg)],
    )
    scores = score_detection_set(
        items, preds_eval, preds_deploy, nc, eval_cfg.match_iou, eval_cfg.max_det_eval
    )
    return scores, preds_eval


def prediction_rows(items: list[Item], preds: dict[str, Detections]) -> list[dict]:
    """COCO results 형식 예측 파일 행(받는 쪽이 지표를 재계산할 수 있게)."""
    rows = []
    for it in items:
        p = preds[it.image_key]
        for (x1, y1, x2, y2), s, c in zip(p.boxes_xyxy, p.scores, p.det_index, strict=True):
            rows.append(
                {
                    "image_key": it.image_key,
                    "det_index": int(c),
                    "score": round(float(s), 6),
                    "bbox_xywh": [round(float(v), 3) for v in (x1, y1, x2 - x1, y2 - y1)],
                }
            )
    return rows


def write_result(obj: dict, dst_dir: Path, name: str, **publish_kw) -> Published:
    """원 바이트 sha256 sidecar 와 완료 표지를 함께 게시(append-only)."""
    return publish_bytes(pretty_json_bytes(obj), dst_dir, name, **publish_kw)

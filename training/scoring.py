"""E01 검출 결과에서 운영 지표와 오차 범위를 계산한다. 실행 조건은 docs/REPRODUCIBILITY.md에 있다.

- 매칭: 이미지별 · 클래스별, 예측 점수 내림차순(안정 정렬), 아직 매칭 안 된 정답 중 IoU 최대, 1:1, IoU ≥ 임계.
- mAP50 · mAP50-95: 같은 매칭으로 IoU 0.50:0.05:0.95 각각 COCO 101점 보간 AP. 정답이 있는 클래스만 평균.
  pycocotools 와 같은 계산이다(maxDets = 평가 모드 max_det, area all — test_train_scoring 에서 대조).
- 운영점(conf ≥ 운영 conf 로 고른 탐지, 주 IoU 매칭): 정밀도 · 재현율, 정상 이미지 오탐,
  오류 분해 FP 4갈래 · FN 2갈래(IoU 0.1 은 분석용 경계). 합계가 맞지 않으면 예외.
- 구간: 묶음(group_id) 재표집 부트스트랩 95 % 백분위, 반복 1,000, 시드 0, 층화 없음. 같은 묶음 목록이면
  같은 재표집이라 비교군끼리 같은 표본을 쓴다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from training.hashing import sha256_file

SCORER_VERSION = "nova508.scorer/v1"
EVAL_CONTRACT = {
    "name": "E01 평가 계약 v1",
    "path": "docs/REPRODUCIBILITY.md",
    "sha256": "31f2cadfabbbbb2ec66fa94b0b23f63131a1cc14bda09f0c178b80c345acea42",
}
IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
MAIN_IOU = 0.5
NEAR_IOU = 0.1
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
FP_KINDS = ("normal_image", "duplicate", "localization", "background")
FN_KINDS = ("near", "missed")
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 0


class ScoreConsistencyError(AssertionError):
    pass


def scorer_sha256() -> str:
    return sha256_file(Path(__file__))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy 상자 a[N] × b[M] IoU. 넓이 0 상자끼리는 0."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None
    )
    iy = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None
    )
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def greedy_match(
    ious: np.ndarray, scores: np.ndarray, same_class: np.ndarray, thr: float
) -> np.ndarray:
    """예측별 매칭된 정답 번호(없으면 -1). ious[예측, 정답]."""
    n_pred, n_gt = ious.shape
    out = np.full(n_pred, -1, dtype=np.int64)
    used = np.zeros(n_gt, dtype=bool)
    for j in np.argsort(-np.asarray(scores), kind="stable"):
        if not n_gt:
            break
        cand = np.where(same_class[j] & ~used, ious[j], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= thr:
            out[j], used[g] = g, True
    return out


@dataclass(frozen=True)
class ImageScore:
    """한 이미지의 채점 재료. 부트스트랩은 이 레코드를 묶음 단위로 다시 모은다."""

    image_key: str
    bundle: str
    is_normal: bool
    gt_cls: np.ndarray  # [G]
    eval_scores: np.ndarray  # [P] 평가 모드 탐지 점수
    eval_cls: np.ndarray  # [P]
    eval_tp: np.ndarray  # [P, T] IoU 임계별 TP
    op_tp: int
    op_fp: dict[str, int] = field(default_factory=dict)
    op_fn: dict[str, int] = field(default_factory=dict)


def _class_iou(pred_b, pred_c, gt_b, gt_c):
    ious = iou_matrix(pred_b, gt_b)
    same = np.asarray(pred_c)[:, None] == np.asarray(gt_c)[None, :]
    return ious, same


def score_image(
    image_key: str,
    bundle: str,
    is_normal: bool,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    eval_dets: tuple[np.ndarray, np.ndarray, np.ndarray],
    op_dets: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> ImageScore:
    """eval_dets · op_dets = (xyxy[P,4], 점수[P], 클래스[P]) — 원본 픽셀 좌표."""
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls, np.int64).reshape(-1)
    if is_normal and len(gt_cls):
        raise ValueError(f"정상 이미지에 정답 상자가 있다: {image_key}")

    eb, es, ec = (np.asarray(x) for x in eval_dets)
    ious, same = _class_iou(eb, ec, gt_boxes, gt_cls)
    eval_tp = np.stack(
        [greedy_match(ious, es, same, t) >= 0 for t in IOU_THRESHOLDS], axis=1
    ).reshape(len(es), len(IOU_THRESHOLDS))

    ob, os_, oc = (np.asarray(x) for x in op_dets)
    ious, same = _class_iou(ob, oc, gt_boxes, gt_cls)
    m = greedy_match(ious, os_, same, MAIN_IOU)
    fp = dict.fromkeys(FP_KINDS, 0)
    for j in np.where(m < 0)[0]:
        best = float(np.max(np.where(same[j], ious[j], 0.0))) if len(gt_cls) else 0.0
        if is_normal:
            fp["normal_image"] += 1
        elif best >= MAIN_IOU:
            fp["duplicate"] += 1  # 이미 다른 예측이 가져간 정답과 IoU ≥ 0.5
        elif best >= NEAR_IOU:
            fp["localization"] += 1
        else:
            fp["background"] += 1
    matched = np.zeros(len(gt_cls), dtype=bool)
    matched[m[m >= 0]] = True
    fn = dict.fromkeys(FN_KINDS, 0)
    for g in np.where(~matched)[0]:
        col = np.where(same[:, g], ious[:, g], 0.0) if len(oc) else np.zeros(0)
        fn["near" if col.size and col.max() >= NEAR_IOU else "missed"] += 1
    rec = ImageScore(
        image_key,
        bundle,
        is_normal,
        gt_cls,
        es.astype(float),
        ec.astype(np.int64),
        eval_tp,
        int(matched.sum()),
        fp,
        fn,
    )
    if rec.op_tp + sum(fp.values()) != len(os_) or rec.op_tp + sum(fn.values()) != len(gt_cls):
        raise ScoreConsistencyError(f"이미지 합계 불일치: {image_key}")
    return rec


def coco_ap(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float | None:
    """COCO 101점 보간 AP(pycocotools accumulate 와 같은 순서 · 같은 보간)."""
    if n_gt == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    tps = np.cumsum(tp[order]).astype(float)
    fps = np.cumsum(~tp[order]).astype(float)
    rc = tps / n_gt
    pr = tps / (tps + fps + np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    idx = np.searchsorted(rc, RECALL_POINTS, side="left")
    q = np.array([pr[i] if i < len(pr) else 0.0 for i in idx])
    return float(q.mean())


def summarize(records: Sequence[ImageScore], nc: int) -> dict:
    """운영점 지표와 오류 분해의 합계를 대조한 뒤 반환한다."""
    gt_per = np.zeros(nc, dtype=np.int64)
    for r in records:
        gt_per += np.bincount(r.gt_cls, minlength=nc)[:nc]
    scores = np.concatenate([r.eval_scores for r in records]) if records else np.zeros(0)
    cls = np.concatenate([r.eval_cls for r in records]) if records else np.zeros(0, np.int64)
    tp = (
        np.concatenate([r.eval_tp for r in records])
        if records
        else np.zeros((0, len(IOU_THRESHOLDS)), bool)
    )
    per50, per5095 = [], []
    for k in range(nc):
        sel = cls == k
        aps = [coco_ap(scores[sel], tp[sel, t], int(gt_per[k])) for t in range(len(IOU_THRESHOLDS))]
        per50.append(aps[0])
        per5095.append(None if aps[0] is None else float(np.mean(aps)))
    present50 = [v for v in per50 if v is not None]
    present = [v for v in per5095 if v is not None]

    n_tp = sum(r.op_tp for r in records)
    fp = {k: sum(r.op_fp[k] for r in records) for k in FP_KINDS}
    fn = {k: sum(r.op_fn[k] for r in records) for k in FN_KINDS}
    n_fp, n_fn, n_gt = sum(fp.values()), sum(fn.values()), int(gt_per.sum())
    if n_tp + n_fn != n_gt:
        raise ScoreConsistencyError(f"TP {n_tp} + FN {n_fn} ≠ 정답 {n_gt}")
    normals = [r for r in records if r.is_normal]
    normal_fp = [r.op_fp["normal_image"] for r in normals]
    if sum(normal_fp) != fp["normal_image"]:
        raise ScoreConsistencyError("정상 이미지 FP 합계 불일치")
    return {
        "n_images": len(records),
        "n_normal": len(normals),
        "n_bundles": len({r.bundle for r in records}),
        "gt_per_class": gt_per.tolist(),
        "map50": float(np.mean(present50)) if present50 else None,
        "map50_95": float(np.mean(present)) if present else None,
        "map50_per_class": per50,
        "map50_95_per_class": per5095,
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_fn,
        "precision": n_tp / (n_tp + n_fp) if n_tp + n_fp else None,
        "recall": n_tp / n_gt if n_gt else None,
        "fp_breakdown": fp,
        "fn_breakdown": fn,
        "fp_per_normal_image": sum(normal_fp) / len(normals) if normals else None,
        "normal_images_with_fp_fraction": sum(n > 0 for n in normal_fp) / len(normals)
        if normals
        else None,
    }


def bundle_resamples(
    bundles: Sequence[str], n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED
) -> list[np.ndarray]:
    """정렬한 고유 묶음 목록에 대한 복원 추출 번호. 같은 목록 · 시드 → 같은 표본(비교군 공통)."""
    uniq = sorted(set(bundles))
    rng = np.random.default_rng(seed)
    return [rng.integers(0, len(uniq), size=len(uniq)) for _ in range(n)]


BOOTSTRAP_METRICS = (
    "map50",
    "map50_95",
    "precision",
    "recall",
    "fp_per_normal_image",
    "normal_images_with_fp_fraction",
)


def bootstrap(
    records: Sequence[ImageScore],
    nc: int,
    *,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
    summarize_fn: Callable[[Sequence[ImageScore], int], dict] = summarize,
) -> dict:
    """묶음 재표집 95 % 백분위 구간. 재표집에서 정의되지 않는 값(None)은 빼고 그 수를 남긴다."""
    by_bundle: dict[str, list[ImageScore]] = {}
    for r in records:
        by_bundle.setdefault(r.bundle, []).append(r)
    uniq = sorted(by_bundle)
    point = summarize_fn(records, nc)
    vals: dict[str, list[float]] = {m: [] for m in metrics}
    for idx in bundle_resamples(uniq, n, seed):
        sample = [r for i in idx for r in by_bundle[uniq[i]]]
        s = summarize_fn(sample, nc)
        for m in metrics:
            if s[m] is not None:
                vals[m].append(s[m])
    out = {}
    for m in metrics:
        v = np.asarray(vals[m], float)
        lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5])) if v.size else (None, None)
        out[m] = {"point": point[m], "lo": lo, "hi": hi, "n_defined": int(v.size)}
    return {
        "method": "묶음 재표집 부트스트랩, 백분위 95 %, 층화 없음",
        "n_resamples": n,
        "seed": seed,
        "n_bundles": len(uniq),
        "metrics": out,
    }


def contract_info(op_conf: float, nms_iou: float, max_det: int) -> dict:
    return {
        "version": SCORER_VERSION,
        "source_sha256": scorer_sha256(),
        "contract": EVAL_CONTRACT,
        "match": "이미지 · 클래스별, 점수 내림차순, 미매칭 정답 중 최대 IoU, 1:1, IoU ≥ 임계",
        "main_iou": MAIN_IOU,
        "near_iou": NEAR_IOU,
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "ap": "COCO 101점 보간, 정답 있는 클래스 평균",
        "op_conf": op_conf,
        "nms_iou": nms_iou,
        "max_det": max_det,
        "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "unit": "group_id(묶음)"},
    }

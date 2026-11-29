"""평가(구현 규약 §4 · §6 제안 — 정의 확정은 실행 담당자의 평가 계약).

- mAP50:95 · mAP50: pycocotools, 평가 모드 탐지(conf 0.001 · max_det 300), maxDets = 평가 max_det, area all.
  클래스 평균은 GT 가 있는 클래스만(macro), GT 0 클래스는 None.
- 클래스 recall · 정상 이미지당 오탐: 배포 모드 탐지(conf τ · max_det 100), IoU ≥ match_iou,
  클래스 안 점수 내림차순 1:1 탐욕 매칭.
- E01 평가 계약 v1 지표(운영점 P/R · 정상 오탐 · 오류 분해 · 자체 mAP)는 `training.scoring` 이 같은 탐지로
  계산해 `contract` 키에 넣는다. 자체 mAP 와 pycocotools mAP 는 같아야 한다(test_train_scoring).
- test · holdout 은 `final=True` 로만 연다. 실행 · split 마다 1회(원장에 같은 run_id · split 이 있으면 거부), 열기
  전에 접근 기록(append-only)에 한 줄을 쓴다. holdout 은 동결 목록 sha256 이 있어야 연다. 최종 평가 명령은
  `training.final_eval`(평가 계약 v1 §4, 검증 규칙). 학습 · val 선택 경로는 이 함수를 부르지 않는다.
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
from training.hashing import pretty_json_bytes, sha256_bytes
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


class LedgerTampered(EvalAssetDenied):
    """원장 해시 사슬 끊김(줄 삭제 · 수정 · 순서 변경) 또는 원장 · 표지 · 결과 파일 불일치."""


class FreezeMismatch(EvalAssetDenied):
    """원장에 등록된 유일한 동결(첫 freeze 줄)이 없거나 그와 다른 동결 sha(검증 규칙)."""


class ReopenMismatch(EvalAssetDenied):
    """reopen 뒤 재열람 식별값이 최초 open · reopen 줄과 다름(검증 규칙)."""


class InterruptedFinalEval(DuplicateFinalEval):
    """open 만 있고 done 이 없는 (run, split) — reopen 전에는 열지 않는다."""


def line_sha256(line: str) -> str:
    return sha256_bytes(line.rstrip("\n").encode("utf-8"))


def _parse_ledger(text: str, path: Path) -> list[tuple[dict, str]]:
    """(행, 행 sha256) 목록. 각 행의 prev_sha256 = 바로 앞 행 원 바이트의 sha256(첫 행 null)."""
    out, prev = [], None
    for n, line in enumerate(x for x in text.split("\n") if x.strip()):
        try:
            row = json.loads(line)
        except ValueError as e:
            raise LedgerTampered(f"원장 {path.name} {n + 1}행을 읽을 수 없다") from e
        if row.get("prev_sha256") != prev:
            raise LedgerTampered(
                f"원장 {path.name} {n + 1}행에서 해시 사슬이 끊겼다(삭제 · 수정 · 순서 변경)"
            )
        prev = line_sha256(line)
        out.append((row, prev))
    return out


def read_ledger(access_log: Path) -> list[tuple[dict, str]]:
    p = Path(access_log)
    return _parse_ledger(p.read_text(encoding="utf-8"), p) if p.exists() else []


def read_access_log(access_log: Path) -> list[dict]:
    """사슬을 검증한 행 목록(끊겼으면 LedgerTampered)."""
    return [r for r, _ in read_ledger(access_log)]


def append_access_row(access_log: Path, row: dict, check=None) -> str:
    """append-only 한 줄(잠금 · 사슬 검증 · fsync). check(행 목록) 가 예외를 내면 쓰지 않는다. 새 행 sha256 반환."""
    p = Path(access_log)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            rows = _parse_ledger(f.read(), p)
            if check is not None:
                check(rows)
            line = json.dumps(
                {**row, "prev_sha256": rows[-1][1] if rows else None},
                sort_keys=True,
                ensure_ascii=False,
            )
            f.seek(0, os.SEEK_END)
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return line_sha256(line)


MARKER_PREFIX = (
    "ledger_"  # final_ 접두어가 아니다 — reopen 의 "게시 0" 조건과 섞이지 않게(게이트 1111c a)
)


IDENTITY_KEYS = (
    "checkpoint_sha256",
    "frozen_manifest_sha256",
    "model_state_sha256",
    "result_sha256",
)


def registered_freeze(rows: list[tuple[dict, str]]) -> str | None:
    """작업 폴더의 유일한 동결 = 원장 첫 freeze 줄의 sha256(검증 규칙)."""
    return next((r["frozen_sha256"] for r, _ in rows if r.get("event") == "freeze"), None)


def marker_name(split: str, event: str, k: int) -> str:
    return f"{MARKER_PREFIX}{split}_{event}_{k}.json"


def ledger_state(rows: list[tuple[dict, str]], run_id: str, split: str) -> dict:
    sel = [(r, h) for r, h in rows if r.get("run_id") == run_id and r.get("split") == split]
    by = {e: [(r, h) for r, h in sel if r.get("event") == e] for e in ("open", "reopen", "done")}
    n = {e: len(v) for e, v in by.items()}
    if n == {"open": 0, "reopen": 0, "done": 0}:
        state = "fresh"
    elif n["done"] >= 1:
        state = "done"
    elif n == {"open": 1, "reopen": 0, "done": 0}:
        state = "interrupted"
    elif n == {"open": 1, "reopen": 1, "done": 0}:
        state = "reopened"
    elif n["open"] >= 2 and n["done"] == 0:
        state = "interrupted_twice"
    else:
        state = "invalid"
    return {"state": state, "counts": n, "rows": by}


def published_files(run_dir: Path, split: str) -> list[str]:
    d = Path(run_dir)
    return sorted(p.name for p in d.glob(f"final_{split}*")) if d.is_dir() else []


def check_consistency(rows: list[tuple[dict, str]], run_dir: Path, run_id: str, split: str) -> dict:
    """원장 상태 · 표지 수 · 결과 파일이 서로 맞는지(게이트 1111c a). 어긋나면 LedgerTampered."""
    st = ledger_state(rows, run_id, split)
    d = Path(run_dir)
    for ev in ("open", "reopen"):
        marks = sorted(d.glob(f"{MARKER_PREFIX}{split}_{ev}_*.json")) if d.is_dir() else []
        if len(marks) != st["counts"][ev]:
            raise LedgerTampered(
                f"{run_id}/{split}: 원장 {ev} {st['counts'][ev]}줄 ≠ 표지 {len(marks)}개(원장 끝 줄 유실 의심)"
            )
        for (r, h), m in zip(st["rows"][ev], sorted(marks, key=lambda x: x.name), strict=True):
            if json.loads(m.read_text(encoding="utf-8")).get("line_sha256") != h:
                raise LedgerTampered(
                    f"{run_id}/{split}: 표지 {m.name} 의 줄 sha256 이 원장과 다르다"
                )
    if published_files(d, split) and st["counts"]["open"] == 0:
        raise LedgerTampered(f"{run_id}/{split}: 결과 파일이 있는데 원장에 open 이 없다")
    return st


def write_marker(run_dir: Path, split: str, event: str, k: int, row: dict, line_sha: str) -> Path:
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / marker_name(split, event, k)
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"row": row, "line_sha256": line_sha}, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return path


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
    """test · holdout 은 최종 평가로만, 실행 · split 마다 1회(예외: reopen 1회, 검증 규칙). 원장 줄은 추론 전에 쓰고
    바로 open 표지를 실행 폴더에 배타 생성한다(열람 = 1회 사용)."""
    if split not in EVAL_ASSET_SPLITS:
        return select(index, split, silos)
    if not final:
        raise SplitAccessError(f"{split} 는 최종 평가(final=True)로만 연다")
    if not frozen_manifest_sha256:  # 검증 규칙: test 도 동결 뒤에만
        raise EvalAssetDenied(f"{split} 는 비교군 체크포인트 동결 목록(sha256)이 있어야 연다")
    run_dir = Path(access_log).parent / run_id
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
    k = {}

    def check(rows):
        st = check_consistency(rows, run_dir, run_id, split)
        if st["counts"]["done"] == 0 and published_files(run_dir, split):
            raise DuplicateFinalEval(
                f"{run_id}/{split}: done 없이 결과 파일이 일부 게시됐다 — 재실행 거부(사용자 결정)"
            )
        if st["state"] == "done":
            raise DuplicateFinalEval(f"{run_id} 의 {split} 최종 평가는 이미 끝났다(실행당 1회)")
        if st["state"] == "interrupted":
            raise InterruptedFinalEval(f"{run_id}/{split}: 중단됨 — reopen 필요(사람 결정)")
        if st["state"] == "interrupted_twice":
            raise InterruptedFinalEval(f"{run_id}/{split}: 평가 중단 2회 — 사용자 결정")
        if st["state"] not in ("fresh", "reopened"):
            raise DuplicateFinalEval(f"{run_id}/{split}: 원장 상태 {st['state']} — 열지 않는다")
        reg = registered_freeze(rows)
        if reg is None or frozen_manifest_sha256 != reg:
            raise FreezeMismatch(
                f"{run_id}/{split}: 원장에 등록된 유일한 동결과 다르다(또는 동결 없음)"
            )
        if st["state"] == "reopened":  # M2: 최초 open · reopen 줄과 식별값이 모두 같아야 다시 연다
            (first, _), (ro, _) = st["rows"]["open"][0], st["rows"]["reopen"][0]
            for key in IDENTITY_KEYS:
                if not (row.get(key) == first.get(key) == ro.get(key)):
                    raise ReopenMismatch(
                        f"{run_id}/{split}: {key} 가 최초 open · reopen 줄과 다르다"
                    )
        k["n"] = st["counts"]["open"] + 1

    sha = append_access_row(access_log, row, check)
    write_marker(run_dir, split, "open", k["n"], row, sha)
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
    return_deploy: bool = False,
) -> tuple:
    """(지표, 평가 모드 탐지). return_deploy=True 면 배포 모드 탐지도 셋째로 돌려준다(검증 규칙 증거용,
    기본값은 기존 2-튜플 — run · fl · handoff 호출자 그대로)."""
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
    if return_deploy:
        return scores, preds_eval, preds_deploy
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

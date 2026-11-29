"""부록 A v1.1 A1 증거 · 기본 계약 §3 주 지표 CI(검증 규칙, 미니스펙 구현 규약).

첫 승인 최종 평가(`final_eval._score_and_publish`) 안에서 이미 메모리에 있는 `items` · 배포 모드 탐지로
만든다. 모델 호출 0 · 평가 자산 재접근 0. 매칭은 `training.scoring` 의 `iou_matrix` · `greedy_match` ·
`MAIN_IOU` · `NEAR_IOU` 를 그대로 써서 `score_image` 와 같은 순서로 계산하고, 이미지마다 `score_image` 를
같은 입력으로 다시 불러 TP · FP 4갈래 · FN 2갈래가 같은지 확인한다(scoring.py 변경 0).

숫자는 반올림하지 않는다. 배열은 {dtype, shape, values, raw_sha256} — values 는 원 dtype 값을 binary64 로
옮긴 것(float32 → binary64 정확, json repr 왕복 보존), 읽는 쪽은 dtype 으로 되돌려 raw_sha256 을 대조한다.
"""

from __future__ import annotations

import importlib.metadata
import platform
from collections.abc import Sequence

import numpy as np

from training.hashing import canonical_json, sha256_bytes
from training.preprocess import letterbox_params
from training.scoring import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    FN_KINDS,
    FP_KINDS,
    MAIN_IOU,
    NEAR_IOU,
    bundle_resamples,
    greedy_match,
    iou_matrix,
    score_image,
)

SIZE_SOURCE_SCHEMA = "nova508.final_eval.size_source/v1"
CI_SCHEMA = "nova508.final_eval.ci/v1"
ADDENDUM = {
    "name": "E01 평가 계약 v1 부록 A v1.1(입력 상자 크기별 재현율 — 탐색 분석)",
    "path": "E01 평가 계약 부록 A v1.1",
    "sha256": "44e4ae3ec28b6c334ac1d060dc2aa57e0f68d475fa48800f4143662d1740da8f",
    "replaces_v1_sha256": "24f96685774851125dadfc28a06ceeb5ce0133b4e396b820cc2aa29adae8a26f",
}
BASE_CONTRACT = {
    "current_sha256": "71057d5ca92215d95d3913fafc23aff3060bd57bb901ad8a165981e160452aee",
    "code_fixed_sha256": "31f2cadfabbbbb2ec66fa94b0b23f63131a1cc14bda09f0c178b80c345acea42",
}
FRAME = "exif_applied_label_frame(D19)"
GT_ID_RULE = "Item.boxes 정렬 순번(원 주석 ID 없음)"
INPUT_WH = (640, 640)


class EvidenceError(ValueError):
    """증거 파일 형식 · 해시 · 값 오류."""


# ---- 숫자 왕복 -------------------------------------------------------------------------------


def enc(a) -> dict:
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.kind not in "fiub":
        raise EvidenceError(f"보존할 수 없는 dtype: {a.dtype}")
    return {
        "dtype": a.dtype.str,
        "shape": list(a.shape),
        "values": a.reshape(-1).tolist(),
        "raw_sha256": sha256_bytes(a.tobytes()),
    }


def dec(d: dict) -> np.ndarray:
    a = np.asarray(d["values"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])
    if sha256_bytes(np.ascontiguousarray(a).tobytes()) != d["raw_sha256"]:
        raise EvidenceError("배열 raw_sha256 불일치(숫자 왕복 실패 또는 변조)")
    return a


# ---- 묶음 정체성(CI · 분석 공통) ------------------------------------------------------------------


def bundle_identity(
    pairs: Sequence[tuple[str, str]], n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED
) -> tuple[dict, list[str], np.ndarray]:
    """(image_key, group_id) 목록 → 정렬 묶음 · 매핑 · 재표집 인덱스 해시. 인덱스는 scoring.bundle_resamples."""
    uniq = sorted({g for _, g in pairs})
    idx = (
        np.stack(bundle_resamples(uniq, n, seed)).astype(np.int64)
        if uniq
        else np.zeros((n, 0), np.int64)
    )
    ident = {
        "n_bundles": len(uniq),
        "n_resamples": n,
        "seed": seed,
        "sorted_bundles_sha256": sha256_bytes(canonical_json(uniq).encode()),
        "image_bundle_map_sha256": sha256_bytes(canonical_json(sorted(pairs)).encode()),
        "resample_index_sha256": sha256_bytes(np.ascontiguousarray(idx).tobytes()),
        "numpy": np.__version__,
    }
    return ident, uniq, idx


# ---- 이미지 증거 -----------------------------------------------------------------------------


def _gt(item) -> tuple[np.ndarray, np.ndarray]:
    """채점기(evaluate._xyxy)와 같은 순서 · 같은 값."""
    xyxy = np.array([[x, y, x + w, y + h] for _, x, y, w, h in item.boxes], float).reshape(-1, 4)
    cls = np.array([d for d, *_ in item.boxes], dtype=np.int64)
    return xyxy, cls


def image_evidence(item, det, eval_det=None, input_wh: tuple[int, int] = INPUT_WH) -> dict:
    """한 이미지의 정답별 매칭 · 탐지별 종류. eval_det 가 있으면 score_image 와 합계를 대조한다."""
    gb, gc = _gt(item)
    db, ds, dc = (np.asarray(x) for x in (det.boxes_xyxy, det.scores, det.det_index))
    ious = iou_matrix(db, gb)
    same = dc.astype(np.int64)[:, None] == gc[None, :]
    m = greedy_match(ious, ds, same, MAIN_IOU)
    kinds = []
    for j in range(len(ds)):
        if m[j] >= 0:
            kinds.append("tp")
            continue
        best = float(np.max(np.where(same[j], ious[j], 0.0))) if len(gc) else 0.0
        if item.is_normal:
            kinds.append("normal_image")
        elif best >= MAIN_IOU:
            kinds.append("duplicate")
        elif best >= NEAR_IOU:
            kinds.append("localization")
        else:
            kinds.append("background")
    match_det = np.full(len(gc), -1, dtype=np.int64)
    for j in np.where(m >= 0)[0]:
        match_det[m[j]] = j
    fn_kind = []
    for g in range(len(gc)):
        if match_det[g] >= 0:
            fn_kind.append("")
            continue
        col = np.where(same[:, g], ious[:, g], 0.0) if len(dc) else np.zeros(0)
        fn_kind.append("near" if col.size and col.max() >= NEAR_IOU else "missed")

    ref = score_image(
        item.image_key,
        item.group_id,
        item.is_normal,
        gb,
        gc,
        (eval_det.boxes_xyxy, eval_det.scores, eval_det.det_index) if eval_det else (db, ds, dc),
        (db, ds, dc),
    )
    got_fp = {k: kinds.count(k) for k in FP_KINDS}
    got_fn = {k: fn_kind.count(k) for k in FN_KINDS}
    if (kinds.count("tp"), got_fp, got_fn) != (ref.op_tp, ref.op_fp, ref.op_fn):
        raise EvidenceError(f"증거 매칭이 score_image 와 다르다: {item.image_key}")

    lb = letterbox_params(
        item.width, item.height, *input_wh
    )  # 실행이 실제로 쓴 입력 크기(검증 규칙)
    return {
        "image_key": item.image_key,
        "group_id": item.group_id,
        "is_normal": item.is_normal,
        "W": item.width,
        "H": item.height,
        "new_w": lb.new_w,
        "new_h": lb.new_h,
        "sx": lb.new_w / item.width,
        "sy": lb.new_h / item.height,
        "gt": {
            "id": list(range(len(gc))),
            "cls": enc(gc),
            "xyxy": enc(gb),
            "match_det": enc(match_det),
            "fn_kind": fn_kind,
        },
        "det": {
            "rank": enc(np.arange(len(ds), dtype=np.int64)),
            "cls": enc(dc),
            "score": enc(ds),
            "xyxy": enc(db),
            "kind": kinds,
        },
    }


def totals(images: Sequence[dict]) -> dict:
    kinds = [k for im in images for k in im["det"]["kind"]]
    fns = [k for im in images for k in im["gt"]["fn_kind"] if k]
    return {
        "tp": kinds.count("tp"),
        "fp_breakdown": {k: kinds.count(k) for k in FP_KINDS},
        "fn_breakdown": {k: fns.count(k) for k in FN_KINDS},
    }


def contract_totals(contract: dict) -> dict:
    return {
        "tp": contract["tp"],
        "fp_breakdown": dict(contract["fp_breakdown"]),
        "fn_breakdown": dict(contract["fn_breakdown"]),
    }


def reconcile(images: Sequence[dict], contract: dict) -> dict:
    got, want = totals(images), contract_totals(contract)
    diff = {}
    if got["tp"] != want["tp"]:
        diff["tp"] = [got["tp"], want["tp"]]
    for part in ("fp_breakdown", "fn_breakdown"):
        for k in want[part]:
            if got[part].get(k) != want[part][k]:
                diff[f"{part}.{k}"] = [got[part].get(k), want[part][k]]
    return {"ok": not diff, "diff": diff}


def libs() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("torch", "torchvision", "ultralytics", "pycocotools"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def build_size_source(mem: dict[str, tuple], contracts: dict[str, dict], provenance: dict) -> dict:
    """mem[site] = (items, preds_eval, preds_deploy), contracts[site] = 주 결과의 scores[site]["contract"]."""
    sites = {}
    input_wh = tuple(provenance["input_wh"])
    for site, (items, p_eval, p_dep) in mem.items():
        images = [
            image_evidence(it, p_dep[it.image_key], p_eval[it.image_key], input_wh) for it in items
        ]
        ident, _, _ = bundle_identity([(it.image_key, it.group_id) for it in items])
        sites[site] = {
            "contract_totals": contract_totals(contracts[site]),
            "reconciliation": reconcile(images, contracts[site]),
            "bundle_identity": ident,
            "images": images,
        }
    return {
        "schema": SIZE_SOURCE_SCHEMA,
        "addendum": ADDENDUM,
        "base_contract": BASE_CONTRACT,
        "provenance": provenance,
        "frame": FRAME,
        "gt_id_rule": GT_ID_RULE,
        "match_rule": {
            "iou": MAIN_IOU,
            "near_iou": NEAR_IOU,
            "fn": list(FN_KINDS),
            "fp": list(FP_KINDS),
            "order": "점수 내림차순(stable) · 미매칭 정답 중 최대 IoU · 1:1(scoring.greedy_match)",
        },
        "sites": sites,
    }


def build_ci(
    records_by_site: dict[str, list],
    pairs_by_site: dict[str, list],
    nc: int,
    provenance: dict,
    bootstrap_fn,
) -> dict:
    """기본 계약 §3 주 지표 CI. records = evaluate.contract_records(같은 메모리), bootstrap_fn = scoring.bootstrap."""
    sites = {}
    for site, records in records_by_site.items():
        ident, _, _ = bundle_identity(pairs_by_site[site])
        sites[site] = {"bundle_identity": ident, "bootstrap": bootstrap_fn(records, nc)}
    return {
        "schema": CI_SCHEMA,
        "base_contract": BASE_CONTRACT,
        "provenance": provenance,
        "rule": "기본 계약 §3: 묶음 재표집 부트스트랩 95 %, 1,000회, 시드 0, 층화 없음(scoring.bootstrap)",
        "sites": sites,
    }

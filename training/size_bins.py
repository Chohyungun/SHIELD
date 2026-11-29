"""부록 A v1.1 A2~A5 분석(검증 규칙, 미니스펙 구현 규약) — 증거 파일만 읽는다.

입력: `<work>/final_eval/<run_id>/final_<split>_size_source_v1.json`(증거), 같은 폴더의 `final_<split>.json`
(합계 대조), `final_<split>_ci_v1.json`(있으면 묶음 해시 대조). 데이터 · 모델 · 서브셋은 열지 않는다.
출력: `final_<split>_size_bins_v1.json`(실행 하나), `size_bins_summary_<split>_v1.json`(여럿). 새 파일만 —
같은 바이트면 해시 확인으로 끝내고(reused), 다른 바이트면 거부. 기록은 별도 분석 원장(analysis_log.jsonl).

탐색 분석이다. 가설 검정 · 우열 판정 · 학습 · 임계값 · 체크포인트 선택에 쓰지 않는다.

    python -m training.size_bins run --work W --run-id R --split test
    python -m training.size_bins summary --work W --split test --run-id R1 ... [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from training.evaluate import append_access_row, ledger_state, read_ledger
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.preprocess import letterbox_params
from training.scoring import BOOTSTRAP_METRICS
from training.size_evidence import (
    ADDENDUM,
    CI_SCHEMA,
    SIZE_SOURCE_SCHEMA,
    EvidenceError,
    bundle_identity,
    contract_totals,
    dec,
)
from training.store import Published, find_complete, publish_bytes

BINS_SCHEMA = "nova508.final_eval.size_bins/v1"
SUMMARY_SCHEMA = "nova508.final_eval.size_bins_summary/v1"
TITLE = "입력 상자 크기별 재현율 — 탐색 분석"
BINS = ("small", "medium", "large")
EDGES = (1024.0, 9216.0)  # 입력 픽셀² — 왼쪽 포함 · 오른쪽 제외, epsilon 0
CANVAS = 640 * 640
MIN_N = 30  # 표본 부족 표기용 내부 규칙(충분성 판정 아님)
FP_KINDS = ("normal_image", "duplicate", "localization", "background")
CI_NOTE = "정의된 재표집의 백분위 구간"


class AnalysisInputError(ValueError):
    """면적 0 · 비유한 · 형식 오류."""


def analysis_log_path(work: Path) -> Path:
    return Path(work) / "final_eval" / "analysis_log.jsonl"


def size_bin(a: float) -> str:
    if not math.isfinite(a) or a <= 0:
        raise AnalysisInputError(f"상자 입력 면적이 0 이하 · 비유한: {a!r}")
    if a < EDGES[0]:
        return "small"
    if a < EDGES[1]:
        return "medium"
    return "large"


def box_scale(xyxy: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, q, m) — 실제 축별 배율, 반올림 없음."""
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    w, h = xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]
    if np.any(~np.isfinite(xyxy)) or np.any(w <= 0) or np.any(h <= 0):
        raise AnalysisInputError("상자 폭 · 높이가 0 이하 또는 비유한")
    ws, hs = w * sx, h * sy
    a = ws * hs
    return a, a / CANVAS, np.minimum(ws, hs)


def _num(x):
    return None if x is None else float(x)


# ---- 실행 하나 ------------------------------------------------------------------------------


def _site_cells(
    site: str, images: list[dict], idx: np.ndarray, uniq: list[str]
) -> tuple[dict, list, dict]:
    pos = {g: i for i, g in enumerate(uniq)}
    B = len(uniq)
    tp_b = np.zeros((B, 3), np.int64)
    n_b = np.zeros((B, 3), np.int64)
    cells = {
        b: {"n_gt": 0, "tp": 0, "fn_near": 0, "fn_missed": 0, "img": set(), "bund": set()}
        for b in BINS
    }
    fp = {b: dict.fromkeys(FP_KINDS, 0) for b in BINS}
    objects = []
    for im in images:
        sx, sy = float(im["sx"]), float(im["sy"])
        gb = dec(im["gt"]["xyxy"])
        md = dec(im["gt"]["match_det"])
        if len(gb):
            a, q, m = box_scale(gb, sx, sy)
            for g in range(len(gb)):
                b = size_bin(float(a[g]))
                k = BINS.index(b)
                c = cells[b]
                c["n_gt"] += 1
                c["img"].add(im["image_key"])
                c["bund"].add(im["group_id"])
                n_b[pos[im["group_id"]], k] += 1
                fnk = im["gt"]["fn_kind"][g]
                if md[g] >= 0:
                    c["tp"] += 1
                    tp_b[pos[im["group_id"]], k] += 1
                    res = "tp"
                elif fnk in ("near", "missed"):
                    c[f"fn_{fnk}"] += 1
                    res = f"fn_{fnk}"
                else:
                    raise AnalysisInputError(f"미매칭 정답의 FN 종류가 없다: {im['image_key']}")
                objects.append(
                    {
                        "site": site,
                        "image_key": im["image_key"],
                        "gt_id": im["gt"]["id"][g],
                        "a": float(a[g]),
                        "q": float(q[g]),
                        "m": float(m[g]),
                        "bin": b,
                        "result": res,
                    }
                )
        db = dec(im["det"]["xyxy"])
        kinds = im["det"]["kind"]
        if len(db):
            a, _, _ = box_scale(db, sx, sy)
            for j, kind in enumerate(kinds):
                if kind != "tp":
                    fp[size_bin(float(a[j]))][kind] += 1
    n_bundles = len(uniq)
    out = {}
    for k, b in enumerate(BINS):
        c = cells[b]
        n = c["n_gt"]
        rec = c["tp"] / n if n else None
        tps, ns = tp_b[idx, k].sum(1), n_b[idx, k].sum(1)  # 중복 추출 묶음은 횟수만큼
        ok = ns > 0
        vals = tps[ok] / ns[ok]
        lo = hi = None
        flags, note = [], None
        if n == 0:
            flags.append("no_gt")
        else:
            if n < MIN_N:
                flags.append("insufficient")
            if len(c["bund"]) == 1:
                flags.append("single_bundle")  # 점 추정만 — 폭 0 CI 를 내지 않는다
            elif vals.size:
                lo, hi = (float(x) for x in np.percentile(vals, [2.5, 97.5]))
                note = CI_NOTE if vals.size < len(idx) else None
        out[b] = {
            "n_gt": n,
            "tp": c["tp"],
            "fn_near": c["fn_near"],
            "fn_missed": c["fn_missed"],
            "recall": rec,
            "lo": lo,
            "hi": hi,
            "n_defined": int(vals.size) if n else 0,
            "n_resamples": len(idx),
            "ci_note": note,
            "n_images_with_gt": len(c["img"]),
            "n_bundles_with_gt": len(c["bund"]),
            "n_bundles_total": n_bundles,
            "flags": flags,
        }
    return out, objects, fp


def _checks(site: str, bins: dict, fp: dict, images: list[dict], contract: dict) -> list[str]:
    errs = []
    for b, c in bins.items():
        if c["tp"] + c["fn_near"] + c["fn_missed"] != c["n_gt"]:
            errs.append(f"{site}.{b}: TP + FN ≠ N_GT")
    want = contract_totals(contract)
    if sum(c["tp"] for c in bins.values()) != want["tp"]:
        errs.append(f"{site}: 구간 TP 합 ≠ 주 결과 TP")
    for k in ("near", "missed"):
        if sum(c[f"fn_{k}"] for c in bins.values()) != want["fn_breakdown"][k]:
            errs.append(f"{site}: 구간 FN {k} 합 ≠ 주 결과")
    for k in FP_KINDS:
        if sum(fp[b][k] for b in BINS) != want["fp_breakdown"][k]:
            errs.append(f"{site}: FP {k} 구간 합 ≠ 주 결과")
    n_fp = sum(1 for im in images for k in im["det"]["kind"] if k != "tp")
    if sum(sum(v.values()) for v in fp.values()) != n_fp:
        errs.append(f"{site}: FP 구간 합 ≠ 증거 FP 총수")
    return errs


SITES = {"test": ("s1", "s2", "s3"), "holdout": ("holdout",)}
CANON_SEEDS = (0, 1, 2)
APPLICABLE_INPUT_WH = [640, 640]
RUN_KEYS = (
    "experiment",
    "arm",
    "local_silo",
    "seed",
    "checkpoint",
    "model_state_sha256",
    "result_sha256",
)


def _provenance_checks(
    evidence: dict,
    final_result: dict,
    ci: dict | None,
    final_result_sha256: str,
    run_id: str,
    split: str,
) -> list[str]:
    """M1: 세 파일이 같은 실행 · 같은 주 결과에서 나왔는지. 예외 없이 어긋난 항목 목록을 돌려준다."""
    bad = []
    ep = evidence.get("provenance") or {}
    if ci is None:
        bad.append("주 지표 CI 파일 없음")
        cp = {}
    else:
        cp = ci.get("provenance") or {}
        if ci.get("schema") != CI_SCHEMA:
            bad.append(f"CI 스키마 {ci.get('schema')!r} ≠ {CI_SCHEMA}")
    srcs = {"evidence": ep, "ci": cp} if ci is not None else {"evidence": ep}
    for name, p in srcs.items():
        if p.get("final_result_sha256") != final_result_sha256:
            bad.append(f"{name}.final_result_sha256 ≠ 읽은 주 결과 파일 sha256")
        if p.get("run_id") != run_id or p.get("split") != split:
            bad.append(f"{name} run_id/split ≠ 요청 {run_id}/{split}")
        for k in RUN_KEYS:
            if p.get(k) != final_result.get(k):
                bad.append(f"{name}.{k} ≠ 주 결과")
    if final_result.get("run_id") != run_id or final_result.get("split") != split:
        bad.append(f"주 결과 run_id/split ≠ 요청 {run_id}/{split}")
    if ci is not None:
        for k in ("data", "scorer", "input_wh"):
            if ep.get(k) != cp.get(k):
                bad.append(f"evidence.{k} ≠ ci.{k}")
    fc = ((final_result.get("scorer") or {}).get("contract")) or {}
    want_scorer = {"version": fc.get("version"), "source_sha256": fc.get("source_sha256")}
    if ep.get("scorer") != want_scorer:
        bad.append("채점기 버전 · sha 가 주 결과와 다르다")
    frozen = (final_result.get("frozen") or {}).get("sha256")
    if split == "holdout" and not frozen:
        bad.append("holdout 인데 주 결과에 동결 manifest sha 가 없다")
    for name, p in srcs.items():
        if p.get("frozen_manifest_sha256") != frozen:
            bad.append(f"{name}.frozen_manifest_sha256 ≠ 주 결과 동결 sha")
    want_sites = set(SITES.get(split, ()))
    if set(evidence.get("sites", {})) != want_sites:
        bad.append(f"증거 사이트 {sorted(evidence.get('sites', {}))} ≠ {sorted(want_sites)}")
    if set(final_result.get("scores", {})) != want_sites:
        bad.append(
            f"주 결과 사이트 {sorted(final_result.get('scores', {}))} ≠ {sorted(want_sites)}"
        )
    if ci is not None:
        if set(ci.get("sites", {})) != want_sites:
            bad.append(f"CI 사이트 {sorted(ci.get('sites', {}))} ≠ {sorted(want_sites)}")
        for site in sorted(
            want_sites & set(ci.get("sites", {})) & set(final_result.get("scores", {}))
        ):
            con = final_result["scores"][site].get("contract", {})
            mets = (ci["sites"][site].get("bootstrap") or {}).get("metrics", {})
            for m in BOOTSTRAP_METRICS:
                if (mets.get(m) or {}).get("point") != con.get(m):
                    bad.append(f"CI {site}.{m} 점 추정 ≠ 주 결과")
    return bad


def _letterbox_checks(images: list[dict], input_wh) -> list[str]:
    """m2: 증거의 new_w/new_h · sx/sy 가 기록된 입력 크기의 레터박스와 같은지."""
    bad = []
    for im in images:
        lb = letterbox_params(im["W"], im["H"], *input_wh)
        if (im["new_w"], im["new_h"]) != (lb.new_w, lb.new_h) or (im["sx"], im["sy"]) != (
            lb.new_w / im["W"],
            lb.new_h / im["H"],
        ):
            bad.append(f"{im['image_key']}: 증거 레터박스 ≠ input_wh {list(input_wh)}")
    return bad


def analyze(
    evidence: dict,
    final_result: dict,
    ci: dict | None,
    *,
    final_result_sha256: str,
    run_id: str,
    split: str,
) -> dict:
    """증거 · 주 결과 · CI → 크기 구간 결과. 대조 · 출처 실패는 수치를 남기되 interpretable=false."""
    if evidence.get("schema") != SIZE_SOURCE_SCHEMA:
        raise EvidenceError("증거 스키마가 다르다")
    if evidence["addendum"]["sha256"] != ADDENDUM["sha256"]:
        raise EvidenceError("증거의 부록 sha256 이 이 분석 코드의 부록과 다르다")
    prov_bad = _provenance_checks(evidence, final_result, ci, final_result_sha256, run_id, split)
    input_wh = (evidence.get("provenance") or {}).get("input_wh")
    sites, objects, fps, errs, idents = {}, [], {}, [], {}
    for site in sorted(evidence["sites"]):
        sd = evidence["sites"][site]
        images = sd["images"]
        ident, uniq, idx = bundle_identity([(im["image_key"], im["group_id"]) for im in images])
        if ident != sd["bundle_identity"]:
            errs.append(f"{site}: 증거의 묶음 해시와 다시 계산한 해시가 다르다")
        if ci is not None and (ci.get("sites") or {}).get(site, {}).get("bundle_identity") != ident:
            errs.append(f"{site}: 주 지표 CI 의 묶음 해시와 다르다")
        if not sd["reconciliation"]["ok"]:
            errs.append(f"{site}: 증거 생성 때 대조 실패 {sd['reconciliation']['diff']}")
        if input_wh is not None:
            errs += _letterbox_checks(images, input_wh)
        bins, objs, fp = _site_cells(site, images, idx, uniq)
        contract = (final_result.get("scores") or {}).get(site, {}).get("contract")
        if contract is None:
            errs.append(f"{site}: 주 결과에 이 사이트가 없다")
        else:
            if contract_totals(contract) != sd["contract_totals"]:
                errs.append(f"{site}: 증거의 contract_totals 와 주 결과 파일이 다르다")
            errs += _checks(site, bins, fp, images, contract)
        sites[site], fps[site], idents[site] = bins, fp, ident
        objects += objs
    if prov_bad or errs:
        status = "reconciliation_failed"
    elif input_wh != APPLICABLE_INPUT_WH:
        status = "not_applicable"
        errs.append(f"input_wh {input_wh} ≠ {APPLICABLE_INPUT_WH} — 부록 A2 구간 미적용")
    else:
        status = "ok"
    prov = evidence["provenance"]
    return {
        "schema": BINS_SCHEMA,
        "title": TITLE,
        "addendum": ADDENDUM,
        "run": {
            k: prov.get(k) for k in ("run_id", "experiment", "arm", "local_silo", "seed", "split")
        },
        "input_wh": input_wh,
        "status": status,
        "interpretable": status == "ok",
        "provenance_mismatch": prov_bad,
        "errors": errs,
        "bins": {
            "edges_input_px2": list(EDGES),
            "rule": "small 0<a<1024 · medium 1024≤a<9216 · large a≥9216, a=(w·sx)(h·sy)",
        },
        "frame": evidence["frame"],
        "bundle_identity": idents,
        "sites": sites,
        "fp_by_pred_box_size": fps,
        "objects": objects,
        "notes": [
            "표본 부족(insufficient): 1 ≤ N_GT < 30 — 부록 관측값만, 본문 해석 0",
            "묶음 1개(single_bundle): 점 추정만, CI 없음",
            "N_GT ≥ 30 이어도 '충분' 이라고 선언하지 않는다",
            "FP 예측 상자 크기별 건수는 기술 통계 — 구간 정밀도 아님",
            "m(짧은 변)은 연속값 기록용 — 구간 없음",
        ],
    }


class AnalysisReadError(FileNotFoundError):
    pass


def _read(path: Path) -> tuple[dict, str]:
    pub = find_complete(path.parent, path.name)
    if pub is None:
        raise AnalysisReadError(f"완료 표지가 있는 파일이 없다: {path}")
    return json.loads(pub.path.read_bytes()), pub.sha256


def _publish_logged(work: Path, open_row: dict, build) -> Published:
    """analysis_open → (입력 검증 직후) analysis_inputs → analysis_done | analysis_failed. 기존 행은 고치지 않는다."""
    log = analysis_log_path(work)
    append_access_row(log, {"event": "analysis_open", "time_utc": _now(), **open_row})
    seen: dict = {}

    def log_inputs(hashes: dict) -> None:
        append_access_row(
            log, {"event": "analysis_inputs", "time_utc": _now(), **open_row, **hashes}
        )

    try:
        obj, dst, name = build(seen, log_inputs)
        pub = publish_bytes(pretty_json_bytes(obj), dst, name, exclusive=True)
    except Exception as e:
        append_access_row(
            log,
            {
                "event": "analysis_failed",
                "time_utc": _now(),
                **open_row,
                "seen": seen,
                "error": repr(e),
            },
        )
        raise
    append_access_row(
        log,
        {
            "event": "analysis_done",
            "time_utc": _now(),
            **open_row,
            "output": pub.path.name,
            "output_sha256": pub.sha256,
            "reused": pub.reused,
        },
    )
    return pub


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_analysis(work: Path, run_id: str, split: str) -> Published:
    if split not in SITES:
        raise ValueError(f"모르는 split: {split}")
    d = Path(work) / "final_eval" / run_id
    paths = {
        k: d / f"final_{split}{s}.json"
        for k, s in (("evidence", "_size_source_v1"), ("final_result", ""), ("ci", "_ci_v1"))
    }
    code_sha = sha256_file(Path(__file__))
    open_row = {
        "kind": "run",
        "run_id": run_id,
        "split": split,
        "addendum_sha256": ADDENDUM["sha256"],
        "code_sha256": code_sha,
        "numpy": np.__version__,
    }

    def build(seen, log_inputs):
        loaded = {}
        for k in ("evidence", "final_result", "ci"):
            seen[f"{k}_path"] = str(paths[k])
            try:
                loaded[k] = _read(paths[k])
            except AnalysisReadError:
                if k != "ci":
                    raise
                loaded[k] = (None, None)
            seen[f"{k}_sha256"] = loaded[k][1]
        (ev, ev_sha), (fr, fr_sha), (ci, ci_sha) = (
            loaded[k] for k in ("evidence", "final_result", "ci")
        )
        if ev.get("schema") != SIZE_SOURCE_SCHEMA:
            raise EvidenceError("증거 스키마가 다르다")
        hashes = {
            "evidence_sha256": ev_sha,
            "final_result_sha256": fr_sha,
            "ci_sha256": ci_sha,
            "evidence_addendum_sha256": (ev.get("addendum") or {}).get("sha256"),
        }
        log_inputs(hashes)  # m1: 검증 직후 · 계산 전
        out = analyze(ev, fr, ci, final_result_sha256=fr_sha, run_id=run_id, split=split)
        out["inputs"] = {
            "evidence_sha256": ev_sha,
            "final_result_sha256": fr_sha,
            "ci_sha256": ci_sha,
        }
        return out, d, f"final_{split}_size_bins_v1.json"

    return _publish_logged(work, open_row, build)


# ---- 여러 실행 요약 ---------------------------------------------------------------------------


def _arm_key(run: dict) -> str:
    return f"local_{run['local_silo']}" if run["arm"] == "local" else run["arm"]


def _mean_or_none(vals):
    return None if not vals or any(v is None for v in vals) else float(np.mean(vals))


def check_summary_inputs(outputs: list[dict], split: str, seeds: tuple[int, ...]) -> None:
    """M3 · M4: 명시적 거부(해시가 같아도)."""
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"시드 중복: {list(seeds)}")
    runs = [o["run"] for o in outputs]
    ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"run_id 중복: {sorted(i for i in set(ids) if ids.count(i) > 1)}")
    exps = {r["experiment"] for r in runs}
    if len(exps) > 1:
        raise ValueError(f"experiment 혼합: {sorted(map(str, exps))}")
    cells = [(r["experiment"], r["arm"], r["local_silo"], r["seed"]) for r in runs]
    dup = sorted({c for c in cells if cells.count(c) > 1}, key=str)
    if dup:
        raise ValueError(f"같은 (experiment, arm, local_silo, seed) 실행이 둘 이상: {dup}")
    for r in runs:
        if r["split"] != split:
            raise ValueError(f"split 이 섞였다: {r['run_id']}")
        if r["seed"] not in seeds:
            raise ValueError(f"요약 시드 {list(seeds)} 밖의 실행: {r['run_id']} seed {r['seed']}")


def summarize_runs(outputs: list[dict], split: str, seeds: tuple[int, ...] = CANON_SEEDS) -> dict:
    """사이트 평균(비가중 · 하나라도 null → null · CI 없음), Local 자기 사이트, 시드 평균 · 최소 · 최대.

    정식 = test {s1,s2,s3} · holdout {holdout}, 시드 (0, 1, 2). 다른 시드 집합은 preview(complete 없음).
    """
    seeds = tuple(seeds)
    check_summary_inputs(outputs, split, seeds)
    outputs = sorted(outputs, key=lambda o: o["run"]["run_id"])
    preview = tuple(sorted(seeds)) != CANON_SEEDS
    want_sites = SITES[split]
    errs, site_errs = [], []
    ref: dict = {}
    for o in outputs:
        rid = o["run"]["run_id"]
        if set(o["sites"]) != set(want_sites) or set(o["bundle_identity"]) != set(want_sites):
            site_errs.append(f"{rid}: 사이트 {sorted(o['sites'])} ≠ {list(want_sites)}")
        for site in sorted(o["bundle_identity"]):
            ident = o["bundle_identity"][site]
            if ref.setdefault(site, ident) != ident:
                errs.append(f"{rid}.{site}: 묶음 표본이 다른 실행과 다르다")
    sample_ok = not errs
    per_run, cells = {}, {}
    for o in outputs:
        r = o["run"]
        site_rec = {
            s: {b: o["sites"][s][b]["recall"] for b in BINS} for s in want_sites if s in o["sites"]
        }
        mean = (
            {b: _mean_or_none([site_rec[s][b] for s in want_sites]) for b in BINS}
            if set(site_rec) == set(want_sites)
            else None
        )
        per_run[r["run_id"]] = {
            **r,
            "status": o["status"],
            "site_recall": site_rec,
            "site_mean": mean,
        }
        cells[(_arm_key(r), r["seed"])] = per_run[r["run_id"]]
    blocked = not sample_ok or bool(site_errs)
    final_status = "preview" if preview else "complete"

    def seed_stats(get):
        if blocked:
            return {"status": "incomplete", "by_seed": None, "bins": None}
        vals = []
        for sd in seeds:
            v = get(sd)
            if v is None:
                return {"status": "incomplete", "by_seed": None, "bins": None}
            vals.append(v)
        out = {}
        for b in BINS:
            col = [v[b] for v in vals]
            out[b] = (
                None
                if any(c is None for c in col)
                else {"mean": float(np.mean(col)), "min": float(min(col)), "max": float(max(col))}
            )
        return {
            "status": final_status,
            "by_seed": {str(k): v for k, v in zip(seeds, vals, strict=True)},
            "bins": out,
        }

    def ok_cell(key, sd):
        c = cells.get((key, sd))
        return c if c is not None and c["status"] == "ok" else None

    arms = sorted({k for k, _ in cells})
    table = {}
    for key in arms:
        table[key] = {
            "site_mean": seed_stats(lambda sd, k=key: (ok_cell(k, sd) or {}).get("site_mean")),
            "per_site": {
                s: seed_stats(
                    lambda sd, k=key, s=s: ((ok_cell(k, sd) or {}).get("site_recall") or {}).get(s)
                )
                for s in want_sites
            },
        }
    # Local 이 하나라도 있으면 Local_s1 · s2 · s3 셋 다 요구
    if split == "test" and any(k.startswith("local_") for k in arms):

        def self_mean(sd):
            cs = [ok_cell(f"local_{s}", sd) for s in ("s1", "s2", "s3")]
            if any(c is None for c in cs):
                return None
            return {
                b: _mean_or_none(
                    [c["site_recall"][s][b] for c, s in zip(cs, ("s1", "s2", "s3"), strict=True)]
                )
                for b in BINS
            }

        table["local_self_site"] = {
            "site_mean": seed_stats(self_mean),
            "rule": "Local_s1→s1 · Local_s2→s2 · Local_s3→s3",
        }
    stats = [v["site_mean"] for v in table.values()] + [
        x for v in table.values() for x in v.get("per_site", {}).values()
    ]
    if not sample_ok:
        status = "sample_mismatch"
    elif site_errs or any(x["status"] == "incomplete" for x in stats):
        status = "incomplete"
    else:
        status = final_status
    out = {
        "schema": SUMMARY_SCHEMA,
        "title": TITLE,
        "addendum": ADDENDUM,
        "split": split,
        "sites": list(want_sites),
        "seeds": list(seeds),
        "preview": preview,
        "status": status,
        "sample_identity": {"ok": sample_ok, "errors": errs, "by_site": ref},
        "site_errors": site_errs,
        "arms": table,
        "notes": [
            "사이트 평균 = 세 사이트 비가중 산술평균, 한 사이트라도 null 이면 null, 사이트 평균 CI 없음",
            "시드 범위와 묶음 CI 는 서로 다른 변동 요인 — 합치지 않는다",
            "CI 겹침으로 유의성 · 동등성 · 우열을 판정하지 않는다",
        ],
    }
    out["diagnostic" if blocked else "runs"] = (
        per_run  # 표본 · 사이트가 어긋나면 원 관측값은 진단용으로만
    )
    return out


def summary_name(split: str, seeds: tuple[int, ...]) -> str:
    preview = tuple(sorted(seeds)) != CANON_SEEDS
    return f"size_bins_summary_{split}_v1{'_preview' if preview else ''}.json"


def reopen_record(work: Path, split: str, run_ids: list[str]) -> dict:
    """최종 평가 원장의 reopen 횟수 · 사유(검증 규칙). 이 실행 · split 의 open · reopen · done 줄 해시로 묶는다
    (다른 split 줄이 뒤에 쌓여도 같은 바이트)."""
    rows = read_ledger(Path(work) / "final_eval" / "access_log.jsonl")
    reopens, lines = {}, []
    for rid in run_ids:
        st = ledger_state(rows, rid, split)
        reopens[rid] = [
            {"reason": r["reason"], "time_utc": r["time_utc"]} for r, _ in st["rows"]["reopen"]
        ]
        lines += [h for e in ("open", "reopen", "done") for _, h in st["rows"][e]]
    return {
        "reopens": reopens,
        "n_reopen": sum(len(v) for v in reopens.values()),
        "ledger_lines_sha256": sha256_bytes(json.dumps(lines).encode()),
    }


def run_summary(
    work: Path, split: str, run_ids: list[str], out: Path | None = None, seeds=CANON_SEEDS
) -> Published:
    seeds = tuple(seeds)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run_id 중복")  # 원장 기록 전 즉시 거부
    if out is None:
        out = Path(work) / "final_eval" / summary_name(split, seeds)
    elif tuple(sorted(seeds)) != CANON_SEEDS and "_preview" not in Path(out).stem:
        out = Path(out).with_name(Path(out).stem + "_preview" + Path(out).suffix)
    open_row = {
        "kind": "summary",
        "run_ids": sorted(run_ids),
        "split": split,
        "seeds": list(seeds),
        "addendum_sha256": ADDENDUM["sha256"],
        "code_sha256": sha256_file(Path(__file__)),
        "numpy": np.__version__,
    }

    def build(seen, log_inputs):
        outs, shas = [], {}
        for rid in sorted(run_ids):
            o, sha = _read(Path(work) / "final_eval" / rid / f"final_{split}_size_bins_v1.json")
            outs.append(o)
            shas[rid] = sha
            seen[rid] = sha
        check_summary_inputs(outs, split, seeds)
        log_inputs({"inputs_sha256": shas})
        obj = summarize_runs(outs, split, seeds)
        obj["inputs_sha256"] = shas
        obj.update(reopen_record(work, split, sorted(run_ids)))
        return obj, Path(out).parent, Path(out).name

    return _publish_logged(work, open_row, build)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="부록 A 크기 구간 재현율(탐색 분석) — 증거 파일만 읽는다"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run-id", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--run-id", action="append", required=True)
    s.add_argument("--out", type=Path)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    for p in (r, s):
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--split", choices=("test", "holdout"), required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        pub = run_analysis(a.work, a.run_id, a.split)
    else:
        pub = run_summary(a.work, a.split, a.run_id, a.out, tuple(a.seeds))
    print(
        json.dumps(
            {"file": str(pub.path), "sha256": pub.sha256, "reused": pub.reused}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()

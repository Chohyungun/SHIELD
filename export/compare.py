"""출력 대조 지표와 판정. 허용오차 값은 configs/tolerances_v0.yaml(제안값, 평가 계약에서 고정)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

TOLERANCE_FILE = Path(__file__).parent / "configs" / "tolerances_v0.yaml"
_EPS = 1e-12


def _load(path: str | os.PathLike | None) -> dict:
    with open(path or TOLERANCE_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_tolerances(section: str = "desktop", path: str | os.PathLike | None = None) -> dict:
    return _load(path)[section]


def tolerance_status(path: str | os.PathLike | None = None) -> str:
    return _load(path)["status"]


def channel_groups(output_kind: str, nc: int) -> dict[str, slice]:
    """raw `[N, 4+nc, A]`: 축 1 기준. e2e `[N, K, 6]`(x1,y1,x2,y2,score,class): 마지막 축 기준."""
    if output_kind == "raw":
        return {"box": slice(0, 4), "score": slice(4, 4 + nc)}
    if output_kind == "e2e":
        return {"box": slice(0, 4), "score": slice(4, 5)}
    raise ValueError(f"unknown output_kind {output_kind!r}")


def _take(a: np.ndarray, output_kind: str, sl: slice) -> np.ndarray:
    return a[:, sl, :] if output_kind == "raw" else a[..., sl]


def _align(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    """변환기가 마지막 두 축을 바꿔 내보낸 경우만 되돌린다. 그 밖의 shape 차이는 오류."""
    if test.shape == ref.shape:
        return test
    if test.ndim == 3 and test.shape == (ref.shape[0], ref.shape[2], ref.shape[1]):
        return np.transpose(test, (0, 2, 1))
    raise ValueError(f"output shape {test.shape} incompatible with reference {ref.shape}")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a64), np.linalg.norm(b64)
    if na < _EPS and nb < _EPS:
        return 1.0
    return float(a64 @ b64 / max(na * nb, _EPS))


def _topk_jaccard(ref_s: np.ndarray, test_s: np.ndarray, k: int = 100) -> float:
    """raw 점수: 이미지마다 anchor 별 최대 점수 상위 k 집합의 Jaccard 평균(참고값)."""
    vals = []
    for r, t in zip(ref_s, test_s):
        kk = min(k, r.shape[-1])
        a = set(np.argsort(-r.max(0), kind="stable")[:kk].tolist())
        b = set(np.argsort(-t.max(0), kind="stable")[:kk].tolist())
        vals.append(len(a & b) / len(a | b))
    return float(np.mean(vals))


def compare_arrays(ref: np.ndarray, test: np.ndarray, output_kind: str, nc: int) -> dict:
    test = _align(ref, test)
    if not np.all(np.isfinite(test)):
        return {"finite": False, "shape": list(test.shape)}
    metrics: dict = {"finite": True, "shape": list(ref.shape)}
    for name, sl in channel_groups(output_kind, nc).items():
        r, t = _take(ref, output_kind, sl), _take(test, output_kind, sl)
        d = np.abs(r.astype(np.float64) - t.astype(np.float64))
        g = {
            "max_abs": float(d.max()),
            "mean_abs": float(d.mean()),
            "norm_max_abs": float(d.max() / max(np.abs(r).max(), _EPS)),
            "cosine": _cosine(r, t),
        }
        if name == "score" and output_kind == "raw":
            g["topk_jaccard"] = _topk_jaccard(r, t)
        metrics[name] = g
    return metrics


def compare_batch(ref_runner, test_runner, x: np.ndarray, output_kind: str, nc: int,
                  output_index: int = 0) -> dict:
    """배치 1 로 한 장씩 돌려 쌓은 뒤 비교한다."""
    refs, tests = [], []
    for i in range(x.shape[0]):
        xi = x[i : i + 1]
        refs.append(ref_runner.run(xi)[output_index])
        tests.append(test_runner.run(xi)[output_index])
    ref = np.concatenate(refs)
    test = np.concatenate([_align(r, t) for r, t in zip(refs, tests)])
    return compare_arrays(ref, test, output_kind, nc)


def compare_e2e_sorted(ref: np.ndarray, test: np.ndarray) -> dict:
    """e2e `[N, K, 6]` 은 top-k 순서가 동점 처리에 따라 실행기마다 달라 원소별 비교가 무의미하다(단계 7 시행 —
    랜덤 초기화의 동점 점수). 이미지마다 점수를 정렬해 비교하고, 클래스 열이 정수인지 본다(판정은 실 체크포인트)."""
    rs = np.sort(ref[..., 4], -1)
    ts = np.sort(test[..., 4], -1)
    d = np.abs(rs.astype(np.float64) - ts)
    return {"finite": bool(np.all(np.isfinite(test))), "shape": list(test.shape),
            "score_sorted_max_abs": float(d.max()),
            "score_sorted_cosine": _cosine(rs, ts),
            "class_integral": bool(np.all(test[..., 5] == np.round(test[..., 5])))}


def quant_step_error(ref_q: np.ndarray, test_q: np.ndarray) -> int:
    """정수 I/O 출력끼리의 최대 차이(step 수). 같은 scale/zero_point 의 같은 파일 출력에만 쓴다."""
    return int(np.abs(ref_q.astype(np.int64) - test_q.astype(np.int64)).max())


def phone_tolerance_key(precision: str, input_dtype: str, delegate: str,
                        precision_loss_allowed: bool = False) -> str:
    """폰 delegate 출력과 데스크톱 LiteRT CPU 출력의 비교에 쓸 허용치 키(configs 의 phone 절).

    검증 항목: INT8 은 입출력 dtype 으로 나눈다 — float I/O 는 float 출력 오차, 정수 I/O 는 출력 step 수.
    GPU 가 precision loss(FP16 계산) 를 허용하면 정밀도와 상관없이 FP16 등급으로 본다.
    """
    if precision == "int8":
        return "int8_float_io" if input_dtype == "float32" else "int8_int_io"
    if delegate == "gpu" and precision_loss_allowed:
        return "gpu_precision_loss_allowed"
    if precision == "fp16" and delegate == "gpu":
        return "gpu_precision_loss_allowed"
    return f"cpu_{precision}"


def judge(metrics: dict, tol: dict) -> dict:
    """허용오차 판정. role=record 면 판정 없이 통과(기록만)로 돌려준다."""
    if tol.get("role") == "record":
        return {"pass": True, "role": "record", "reasons": []}
    reasons = []
    if not metrics.get("finite", False):
        reasons.append("non-finite output")
    else:
        for name in ("box", "score"):
            g = metrics.get(name)
            if g is None:
                continue
            if "max_norm_abs" in tol and g["norm_max_abs"] > tol["max_norm_abs"]:
                reasons.append(f"{name}: norm_max_abs {g['norm_max_abs']:.3g} > {tol['max_norm_abs']}")
            if "min_cosine" in tol and g["cosine"] < tol["min_cosine"]:
                reasons.append(f"{name}: cosine {g['cosine']:.9f} < {tol['min_cosine']}")
        if "max_quant_steps" in tol:
            steps = metrics.get("quant_steps")
            if steps is None or steps > tol["max_quant_steps"]:
                reasons.append(f"quant_steps {steps} > {tol['max_quant_steps']}")
    return {"pass": not reasons, "role": tol.get("role", "pass"), "reasons": reasons}

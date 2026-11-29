"""폰 측정 세션 로그 요약(공식 수치는 여기서 낸다 — 앱 화면 값은 근사 표시).

    python -m mobile.tools.summarize <세션 디렉터리> [--window 10] [--edge 120]

- 스키마(log_schema.json) 검증 → 단계별 p50/p95(warm-up 제외, numpy linear) · fps · 드롭 · 메모리 · 온도.
- 에너지: header.battery_probe.energy_mode 가 vi_integral 일 때만 E = ∫V·I dt(사다리꼴) 로 계산하고,
  idle 기준 평균 전력을 빼 J/frame 을 낸다. 측정 중 충전 연결이 있으면 내지 않는다. 배터리 % 는 쓰지 않는다.
- 장시간: window_s 창별 fps · 지연 · 온도, 처음 edge_s 와 마지막 edge_s 비교.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import jsonschema
import numpy as np

SCHEMA_PATH = Path(__file__).with_name("log_schema.json")
FILES = ("header.json", "frames.jsonl", "resources.jsonl", "footer.json")
STAGES = ("recv", "decode", "pre", "quality", "model", "post", "display", "e2e")
UNIT_SCALE = {"uA": 1e-6, "mA": 1e-3}


class SchemaError(ValueError):
    pass


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_session(d: str | Path) -> dict:
    d = Path(d)
    return {"dir": d, "header": json.loads((d / "header.json").read_text(encoding="utf-8")),
            "frames": _jsonl(d / "frames.jsonl"), "resources": _jsonl(d / "resources.jsonl"),
            "footer": json.loads((d / "footer.json").read_text(encoding="utf-8"))}


def validate(s: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    defs = schema["$defs"]

    def check(obj, name, where):
        sub = {"$schema": schema["$schema"], "$defs": defs, **defs[name]}
        errors = sorted(jsonschema.Draft202012Validator(sub).iter_errors(obj), key=str)
        if errors:
            raise SchemaError(f"{where}: {errors[0].message} at {list(errors[0].absolute_path)}")

    check(s["header"], "header", "header.json")
    for k, f in enumerate(s["frames"]):
        check(f, "frame", f"frames.jsonl:{k + 1}")
    for k, r in enumerate(s["resources"]):
        check(r, "resource", f"resources.jsonl:{k + 1}")
    check(s["footer"], "footer", "footer.json")


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "mean": None, "min": None, "max": None}
    a = np.asarray(values, np.float64)
    return {"n": len(values), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}


def stage_stats(frames: list[dict]) -> dict:
    return {st: _stats([f["ms"][st] for f in frames if f["ms"].get(st) is not None]) for st in STAGES}


def _power_w(r: dict, unit: str, sign: int) -> float | None:
    if r.get("current_raw") is None or r.get("voltage_mv") is None:
        return None
    i = r["current_raw"] * UNIT_SCALE[unit]
    discharge = -i if sign < 0 else i
    return r["voltage_mv"] / 1000.0 * discharge


def _integrate(recs: list[dict], unit: str, sign: int) -> tuple[float, float]:
    """(에너지 J, 구간 s) — 연속 표본 사이 사다리꼴."""
    pts = [(r["t_ns"] / 1e9, p) for r in recs if (p := _power_w(r, unit, sign)) is not None]
    if len(pts) < 2:
        return 0.0, 0.0
    e = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in itertools.pairwise(pts))
    return e, pts[-1][0] - pts[0][0]


def energy(header: dict, resources: list[dict], measured_frames: int) -> dict:
    probe = header.get("battery_probe") or {}
    mode = probe.get("energy_mode", "unsupported")
    out = {"mode": mode, "j_per_frame": None, "reason": None, "source": "BatteryManager V·I"}
    if mode != "vi_integral":
        out["reason"] = f"energy_mode={mode}: J/frame not reported"
        return out
    unit, sign = probe.get("unit_guess"), probe.get("discharge_sign", 0)
    if unit not in UNIT_SCALE or sign == 0:
        out["reason"] = f"unit/sign unknown (unit={unit}, sign={sign})"
        return out
    meas = [r for r in resources if r["phase"] in ("measure", "flight")]
    if any(r["plugged"] for r in meas):
        out["reason"] = "plugged during measure — energy invalid"
        return out
    e_meas, t_meas = _integrate(meas, unit, sign)
    if t_meas <= 0:
        out["reason"] = "too few measure samples"
        return out
    out.update(measure_s=t_meas, energy_measure_j=e_meas, power_measure_w_mean=e_meas / t_meas,
               unit_guess=unit, discharge_sign=sign)
    idle = [r for r in resources if r["phase"] == "idle" and not r["plugged"]]
    e_idle, t_idle = _integrate(idle, unit, sign)
    if t_idle <= 0:
        out["reason"] = "no idle baseline — incremental J/frame not reported"
        return out
    p_idle = e_idle / t_idle
    out["power_idle_w_mean"] = p_idle
    inc = (e_meas / t_meas - p_idle) * t_meas
    out["incremental_j"] = inc
    out["j_per_frame"] = inc / measured_frames if measured_frames else None
    return out


def _windows(meas: list[dict], resources: list[dict], window_s: float) -> list[dict]:
    if not meas:
        return []
    t0 = meas[0]["t_ns"]
    end = meas[-1]["t_ns"]
    out = []
    k = 0
    # 창의 95 % 이상을 덮는 데이터가 있는 창만(마지막 부분 창은 버린다)
    while t0 + (k + 0.95) * window_s * 1e9 <= end:
        a, b = t0 + k * window_s * 1e9, t0 + (k + 1) * window_s * 1e9
        fr = [f for f in meas if a <= f["t_ns"] < b]
        rs = [r for r in resources if a <= r["t_ns"] < b]
        model = [f["ms"]["model"] for f in fr]
        e2e = [f["ms"]["e2e"] for f in fr]
        temps = [r["battery_temp_c"] for r in rs if r.get("battery_temp_c") is not None]
        pss = [r["pss_kb"] for r in rs if r.get("pss_kb") is not None]
        out.append({"t0_s": k * window_s, "frames": len(fr), "fps": len(fr) / window_s,
                    "model_p50": _stats(model)["p50"], "model_p95": _stats(model)["p95"],
                    "e2e_p95": _stats(e2e)["p95"],
                    "battery_temp_c": float(np.mean(temps)) if temps else None,
                    "thermal_status_max": max((r["thermal_status"] for r in rs), default=None),
                    "pss_kb_max": max(pss) if pss else None})
        k += 1
    return out


def headroom_summary(resources: list[dict]) -> dict:
    """thermal headroom(1111a): 값은 headroom_state == "ok" 인 실제 호출 샘플에서만 집계한다.

    nan · unsupported_api · not_sampled 와 상태 칸이 없는 예전 로그("unrecorded") 는 개수만 센다 — 0 이나 직전 값으로
    채워 정상 온도로 읽지 않는다. headroom 은 기기 열 여유 예측(1.0 = SEVERE 도달)이며 칩 · 배터리 온도가 아니다.
    """
    states: dict[str, int] = {}
    for r in resources:
        k = r.get("headroom_state") or "unrecorded"
        states[k] = states.get(k, 0) + 1
    ok = [r["headroom"] for r in resources if r.get("headroom_state") == "ok" and r.get("headroom") is not None]
    return {"states": dict(sorted(states.items())),
            "calls": sum(1 for r in resources if r.get("headroom_sampled")),
            "ok_n": len(ok), "ok_min": min(ok) if ok else None, "ok_max": max(ok) if ok else None,
            "ok_last": ok[-1] if ok else None}


def _edge(meas: list[dict], edge_s: float, last: bool) -> dict:
    if not meas:
        return {}
    if last:
        lim = meas[-1]["t_ns"] - edge_s * 1e9
        fr = [f for f in meas if f["t_ns"] >= lim]
    else:
        lim = meas[0]["t_ns"] + edge_s * 1e9
        fr = [f for f in meas if f["t_ns"] <= lim]
    span = (fr[-1]["t_ns"] - fr[0]["t_ns"]) / 1e9 if len(fr) > 1 else 0
    return {"fps": (len(fr) - 1) / span if span > 0 else None,
            "model_p95": _stats([f["ms"]["model"] for f in fr])["p95"]}


def summarize(d: str | Path, window_s: float = 10.0, edge_s: float = 120.0) -> dict:
    s = load_session(d)
    if s["header"].get("measurement_eligible") is False or s["header"].get("config", {}).get("s1_analysis") is True:
        raise SchemaError("synthetic replay / S1 analysis sessions are excluded from measurement summaries")
    validate(s)
    h, frames, res, foot = s["header"], s["frames"], s["resources"], s["footer"]
    meas = [f for f in frames if not f["warmup"]]
    span = (meas[-1]["t_ns"] - meas[0]["t_ns"]) / 1e9 if len(meas) > 1 else 0
    pss = [r["pss_kb"] for r in res if r.get("pss_kb") is not None]
    temps = [r["battery_temp_c"] for r in res if r.get("battery_temp_c") is not None]
    first, last = _edge(meas, edge_s, False), _edge(meas, edge_s, True)
    m = h["model"]
    return {
        "session_id": h["session_id"],
        "identity": [m["model_id"], m["model_version"], m["artifact_sha256"], m["class_map_version"]],
        "labels": {"emulator": bool(h["device"].get("is_emulator")),
                   "capture_source": h["input"]["capture_source"],
                   "data_origin": h["config"].get("data_origin"),
                   "note": "에뮬레이터 · 합성 입력 수치는 논리 확인용이며 폰 성능이 아니다"},
        "runtime": h["runtime"],
        "end_reason": foot["end_reason"],
        "frames": {"processed": foot["frames_processed"], "warmup": len(frames) - len(meas),
                   "measured": len(meas), "dropped_pacing": foot["frames_dropped_pacing"],
                   "dropped_camera": foot["frames_dropped_camera"], "events_queued": foot["events_queued"],
                   "hold_frames": sum(1 for f in meas if f["hold"])},
        "stages_ms": stage_stats(meas),
        "e2e_to": sorted({f["e2e_to"] for f in meas}),
        "fps_measured": (len(meas) - 1) / span if span > 0 else None,
        "memory": {"pss_kb_max": max(pss) if pss else None, "model_file_bytes": m["bytes"]},
        "thermal": {"battery_temp_c_first": temps[0] if temps else None,
                    "battery_temp_c_last": temps[-1] if temps else None,
                    "thermal_status_max": max((r["thermal_status"] for r in res), default=None),
                    "headroom": headroom_summary(res)},
        "cold_start": foot.get("cold_start"),
        "energy": energy(h, res, len(meas)),
        "windows": _windows(meas, res, window_s),
        "first_vs_last": {"edge_s": edge_s, "first": first, "last": last,
                          "fps_ratio": (last["fps"] / first["fps"]) if first.get("fps") and last.get("fps") else None},
    }


def write_summary(d: str | Path, **kw) -> Path:
    d = Path(d)
    doc = summarize(d, **kw)
    names = list(FILES)
    if (d / "delegation.json").exists():  # adb 도구가 logcat 에서 뽑은 실제 위임 근거
        doc["delegation"] = json.loads((d / "delegation.json").read_text(encoding="utf-8"))
        names.append("delegation.json")
    doc["provenance"] = {"files": {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in names},
                         "schema_sha256": hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest(),
                         "numpy": np.__version__}
    out = d / "summary.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.summarize")
    ap.add_argument("session_dir")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--edge", type=float, default=120.0)
    a = ap.parse_args()
    p = write_summary(a.session_dir, window_s=a.window, edge_s=a.edge)
    print(p, hashlib.sha256(p.read_bytes()).hexdigest())

"""측정 세션에서 정밀도·가속기별 결과와 배터리 추세를 표와 JSON으로 정리한다.

    python -m mobile.tools.results_table --dir <measure_matrix 출력> [--battery-dir <배터리 출력>] --out <results.md>

- 조건별로 반복 세션의 p50 · p95 를 따로 낸 뒤 반복 간 중앙값과 [최소–최대] 를 적는다(세션 안 프레임을 합치지 않는다).
- "실제 가속기" 는 delegation.json(logcat 위임 근거) 의 effective 만 쓴다. 요청 가속기와 다를 수 있다.
- 배터리 추세는 % · 온도 · thermal 을 분 단위로 적는다. J/frame 은 summary.energy 가 유효할 때만 적는다.
- 기존 표 제목의 M 모델은 중간발표 때 측정한 단일 클래스 YOLO11n을 가리킨다. 변환 설정은
  `export/configs/m507_yolo11n_640.yaml`이고 측정 도구에서 지정한 파일 접두어는 `m507_yolo11n640`였다.
  표에는 속도·메모리·배터리 정보를 담는다. 실제 산출물은 각 세션의 `header.json`에서 모델 식별값과 지문을 확인한다.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# 이전 측정 기록과 같은 제목을 Markdown과 JSON에 쓴다. 제목으로 입력 모델을 추정하지 않는다.
LABEL = "중간발표 예비 측정(M 모델, E01 아님)"


def _load(d: Path) -> dict | None:
    if not (d / "summary.json").exists() or not (d / "header.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    h = json.loads((d / "header.json").read_text(encoding="utf-8"))
    return {"dir": d, "summary": s, "header": h}


def sessions(root: Path) -> list[dict]:
    return [x for d in sorted(root.iterdir()) if d.is_dir() and (x := _load(d))]


def _agg(vals: list[float | None]) -> dict:
    v = [x for x in vals if x is not None]
    if not v:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)}


def condition_rows(ss: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for x in ss:
        h = x["header"]
        groups[(h["model"]["precision"], h["config"]["accel"])].append(x)
    rows = []
    for (prec, accel), xs in sorted(groups.items()):
        ok = [x for x in xs if x["summary"]["end_reason"] == "completed"]
        st = [x["summary"]["stages_ms"] for x in ok]
        eff = sorted({(x["summary"].get("delegation") or {}).get("effective") or "미기록" for x in ok})
        rows.append({
            "precision": prec, "accel_requested": accel, "accel_effective": eff,
            "sessions": len(xs), "completed": len(ok),
            "model_p50": _agg([s["model"]["p50"] for s in st]), "model_p95": _agg([s["model"]["p95"] for s in st]),
            "e2e_p50": _agg([s["e2e"]["p50"] for s in st]), "e2e_p95": _agg([s["e2e"]["p95"] for s in st]),
            "fps": _agg([x["summary"]["fps_measured"] for x in ok]),
            "pss_mb_max": _agg([None if (k := x["summary"]["memory"]["pss_kb_max"]) is None else k / 1024
                                for x in ok]),
            "frames_measured": sum(x["summary"]["frames"]["measured"] for x in ok),
            "model_bytes": ok[0]["summary"]["memory"]["model_file_bytes"] if ok else None,
            "end_reasons": sorted({x["summary"]["end_reason"] for x in xs}),
        })
    return rows


def battery_trend(d: Path, step_s: float = 60.0) -> dict:
    res = [json.loads(x) for x in (d / "resources.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    meas = [r for r in res if r.get("phase") in {"measure", "flight"}]
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    rows = []
    if meas:
        t0 = meas[0]["t_ns"]
        k = 0
        while True:
            w = [r for r in meas if t0 + k * step_s * 1e9 <= r["t_ns"] < t0 + (k + 1) * step_s * 1e9]
            if not w:
                break
            temps = [r["battery_temp_c"] for r in w if r.get("battery_temp_c") is not None]
            status = [r["thermal_status"] for r in w if r.get("thermal_status") is not None]
            hr = [r["headroom"] for r in w if r.get("headroom_state") == "ok" and r.get("headroom") is not None]
            rows.append({"min": k, "battery_pct": w[-1].get("battery_pct"),
                         "battery_temp_c": float(np.mean(temps)) if temps else None,
                         "thermal_status_max": max(status) if status else None,
                         "headroom_max": max(hr) if hr else None,
                         "headroom_states": sorted({r.get("headroom_state") or "unrecorded" for r in w}),
                         "plugged_any": any(r.get("plugged") for r in w)})
            k += 1
    e = s.get("energy") or {}
    return {"session_id": s["session_id"], "rows": rows, "end_reason": s["end_reason"],
            "first_vs_last": s.get("first_vs_last"),
            "energy_valid": e.get("j_per_frame") is not None, "j_per_frame": e.get("j_per_frame"),
            "energy_reason": e.get("reason")}


def _fmt(a: dict, digits: int = 1) -> str:
    if a["median"] is None:
        return "—"
    return f"{a['median']:.{digits}f} [{a['min']:.{digits}f}–{a['max']:.{digits}f}]"


def markdown(rows: list[dict], device: str, battery: dict | None, input_desc: str = "") -> str:
    out = [f"### {LABEL}", "", f"기기: {device}. 입력: {input_desc}. 값은 반복 세션별 값의 중앙값 [최소–최대], ms.", "",
           "| 정밀도 | 요청 가속기 | 실제(logcat) | 완료/세션 | model p50 | model p95 | e2e p50 | e2e p95 | fps | PSS 최대 MB |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['precision']} | {r['accel_requested']} | {', '.join(r['accel_effective'])} | "
                   f"{r['completed']}/{r['sessions']} | {_fmt(r['model_p50'])} | {_fmt(r['model_p95'])} | "
                   f"{_fmt(r['e2e_p50'])} | {_fmt(r['e2e_p95'])} | {_fmt(r['fps'])} | {_fmt(r['pss_mb_max'], 0)} |")
    if battery:
        out += ["", f"#### 배터리 추세(세션 {battery['session_id']}, 종료 {battery['end_reason']})", "",
                "| 분 | 배터리 % | 배터리 온도 °C | thermal 최대 | headroom 최대 | USB 연결 |",
                "|---|---|---|---|---|---|"]
        for b in battery["rows"]:
            t = "—" if b["battery_temp_c"] is None else f"{b['battery_temp_c']:.1f}"
            st = "—" if b["thermal_status_max"] is None else b["thermal_status_max"]
            why = ",".join(x for x in b["headroom_states"] if x not in {"ok", "not_sampled"})
            hr = (f"{b['headroom_max']:.2f}" if b["headroom_max"] is not None else f"—({why})" if why else "—")
            out.append(f"| {b['min']} | {b['battery_pct']} | {t} | {st} | {hr} | "
                       f"{'예' if b['plugged_any'] else '아니오'} |")
        out.append("")
        out.append(f"J/frame: {battery['j_per_frame']:.3f}" if battery["energy_valid"] else
                   f"J/frame: 내지 않음({battery['energy_reason'] or '에너지 계측 무효'}) — 배터리 % 로 에너지를 말하지 않는다.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.results_table")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--battery-dir", default=None, help="배터리 세션의 세션 디렉터리")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ss = sessions(Path(a.dir))
    if not ss:
        raise SystemExit("요약된 세션이 없다")
    h = ss[0]["header"]["device"]
    device = f"{h.get('manufacturer')} {h.get('model')} (SDK {h.get('sdk_int')})"
    rows = condition_rows(ss)
    battery = battery_trend(Path(a.battery_dir)) if a.battery_dir else None
    out = Path(a.out)
    rec_path = Path(a.dir) / "matrix_record.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    img = rec.get("images") or {}
    origin = sorted({str(x["header"]["config"].get("data_origin")) for x in ss})
    input_desc = (f"이미지 {img.get('n', '?')}장(후보 {img.get('candidates', '?')}장 중 seed {img.get('seed', '?')}, "
                  f"목록 sha256 {str(img.get('ids_sha256', '?'))[:12]}…) 반복 재생, data_origin={','.join(origin)}, "
                  f"{frame_desc(x['header'] for x in ss)}")
    out.write_text(markdown(rows, device, battery, input_desc), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"label": LABEL, "device": device, "rows": rows,
                                                    "battery": battery}, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    print(out)
    return 0


def frame_desc(headers) -> str:
    """앱 0.2.0부터 EXIF 적용 좌표계를 쓰고, 이전 버전은 저장된 프레임 좌표계를 쓴다."""
    def applied(h) -> bool | None:
        try:
            return tuple(int(p) for p in str(h["app"]["version"]).split(".")[:3]) >= (0, 2, 0)
        except (KeyError, TypeError, ValueError):
            return None
    kinds = {applied(h) for h in headers}
    if kinds == {True}:
        # D19는 기존 결과 표에서 EXIF 적용 좌표계를 가리키는 표지다.
        return "EXIF 적용 프레임(D19)"
    if kinds == {False}:
        return "저장 프레임(EXIF 미적용, 0.1.x 앱)"
    return "프레임 규약 혼합 또는 판본 미상 — 섞어 비교하지 않는다"


if __name__ == "__main__":
    raise SystemExit(main())

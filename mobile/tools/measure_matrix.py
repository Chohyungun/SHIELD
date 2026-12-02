"""중간발표 단일 클래스 YOLO11n의 휴대폰 측정 순서표를 실행한다.

    python -m mobile.tools.measure_matrix --serial <기기> --models <변환 디렉터리> --stem m507_yolo11n640 \
        --images <val 이미지 폴더> --out <출력 디렉터리> [--apk <app-release.apk>]

- 조건 = 정밀도(fp16 · int8) × 가속기(cpu · gpu · npu) × 반복 3. 순서는 seed 고정으로 섞는다.
  NNAPI 는 LiteRT 2.3.0 CompiledModel 에 없다 — npu 요청의 실제 가속기는 delegation.json 으로만 적는다.
- 입력: val 이미지 seed 고정 n 장을 앱 inputs/ 에 평면으로 넣고(input=file_images, input_path=.) 반복 재생.
  이미지는 폰에만 넣고 Mac 에 사본을 만들지 않는다. 끝나면 폰에서 지운다(cleanup 기록).
- 조건 사이 쉼: 배터리 온도 ≤ cool_c 가 될 때까지(상한 cool_max_s). 앱 중단 규칙(safety · budget) 은 앱이 건다.
  기본값은 폰 연결 뒤 30분 절차에 맞춘 예산이다. 18 세션 × (준비 ~3 s + 20 s + 회수) + 쉼 상한 20 s.
- --battery: 한 조건을 600 s 돌리는 배터리 추세 세션. 세션 ID 를 확인한 뒤에만 USB 분리를 안내하고, 다시 꽂으면
  같은 세션 ID의 로그를 내려받는다. USB가 연결돼 충전되는 구간은 배터리 방전 추세로 해석하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from mobile.tools import phone_session as phone
from mobile.tools.summarize import write_summary

PRECISIONS = ("fp16", "int8")
ACCELS = ("cpu", "gpu", "npu")


def plan(seed: int = 0, reps: int = 3, precisions=PRECISIONS, accels=ACCELS) -> list[dict]:
    """반복마다 조건 순서를 섞는다(반복 r 의 블록 안에서만 섞어 반복끼리 시간대를 고르게)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(reps):
        block = [{"precision": p, "accel": a, "rep": r} for p in precisions for a in accels]
        out += [block[i] for i in rng.permutation(len(block))]
    return out


def battery_temp_c(adb: phone.Adb) -> float | None:
    r = adb.run("shell", "dumpsys", "battery", check=False)
    m = re.search(r"temperature:\s*(\d+)", r.stdout)
    return int(m.group(1)) / 10 if m else None


def cool_down(adb: phone.Adb, cool_c: float, max_s: float, poll_s: float = 15) -> float | None:
    end = time.monotonic() + max_s
    t = battery_temp_c(adb)
    while t is not None and t > cool_c and time.monotonic() < end:
        time.sleep(poll_s)
        t = battery_temp_c(adb)
    return t


def battery_run(adb: phone.Adb, out: Path, extras: dict, timeout_s: float) -> Path:
    before = phone.latest_session(adb)
    adb.run("logcat", "-c", check=False)
    phone.start(adb, **extras)
    sid, end = before, time.monotonic() + 60
    while sid == before and time.monotonic() < end:
        time.sleep(1)
        sid = phone.latest_session(adb)
    if sid == before:
        raise TimeoutError("새 세션 ID 를 확인하지 못했다 — USB 를 뽑지 마세요")
    print(f"새 세션 ID: {sid}\nUSB 를 지금 분리하세요. 화면에 '끝:' 이 보이면 다시 연결하세요.", flush=True)
    if not phone.wait_footer(adb, sid, timeout_s=timeout_s, poll_s=5):
        raise TimeoutError(f"회수 대기 초과: {sid} — 새 세션을 시작하지 말고 이 ID 로 수동 회수")
    d = phone.pull_session(adb, sid, out)
    lc = phone.logcat(adb, d / "logcat_filtered.txt")  # 분리 동안 logcat 버퍼가 남아 있으면 위임 근거도 남는다
    (d / "delegation.json").write_text(json.dumps(phone.parse_delegation(lc.read_text(encoding="utf-8")),
                                                  ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.measure_matrix")
    ap.add_argument("--serial")
    ap.add_argument("--apk")
    ap.add_argument("--models", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--image-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--accels", default=",".join(ACCELS))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--duration-s", type=int, default=20)
    ap.add_argument("--warmup-frames", type=int, default=10)
    ap.add_argument("--cool-c", type=float, default=33.0)
    ap.add_argument("--cool-max-s", type=float, default=20)
    ap.add_argument("--battery", default=None, help="precision:accel — 600 s 배터리 추세 세션만(예 int8:cpu)")
    ap.add_argument("--battery-s", type=int, default=600)
    ap.add_argument("--tag", default="m507pre")
    ap.add_argument("--data-origin", default="aihub_71447", choices=["aihub_71447", "synthetic", "own_capture"])
    ap.add_argument("--keep-inputs", action="store_true")
    a = ap.parse_args(argv)

    from export import realdata

    appr = realdata.load_approval(realdata.LOCAL_CONFIG)
    sel = realdata.select_files(realdata.require_approved(a.images, appr), a.n_images, a.image_seed)
    adb = phone.Adb(a.serial, adb=phone.default_adb())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.apk:
        phone.install(adb, Path(a.apk))
    phone.ensure_app_dirs(adb)
    precisions = a.precisions.split(",")
    for p in precisions:
        phone.push_model(adb, Path(a.models) / f"{a.stem}_{p}.tflite")
    pushed = phone.push_images(adb, sel["files"])
    # 제목은 과거 중간발표 결과와 비교하기 위한 값이다. 실제 입력 파일은 --stem과 정밀도로 정한다.
    record = {"label": "중간발표 예비 측정(M 모델, E01 아님)",
              "images": {"n": len(pushed), "seed": a.image_seed, "candidates": sel["candidates"],
                         "ids_sha256": sel["ids_sha256"]},
              "plan_seed": a.seed, "sessions": []}
    if a.battery:
        try:
            prec, accel = a.battery.split(":")
            extras = {"mode": "measure", "input": "file_images", "input_path": ".",
                      "model": f"{a.stem}_{prec}.tflite", "accel": accel, "duration_s": a.battery_s,
                      "warmup_frames": a.warmup_frames, "warmup_min_s": 5, "probe_s": 60, "idle_s": 30,
                      "data_origin": a.data_origin, "tag": f"{a.tag}_battery_{prec}_{accel}"}
            d = battery_run(adb, out, extras, timeout_s=a.battery_s + 600)
            write_summary(d)
            record["battery"] = {"precision": prec, "accel": accel, "session_id": d.name}
        finally:
            if not a.keep_inputs:
                phone.cleanup(adb, [f"inputs/{n}" for n in pushed], out / "cleanup.jsonl")
            (out / "battery_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n",
                                                     encoding="utf-8")
        return 0
    try:
        for c in plan(a.seed, a.reps, precisions, a.accels.split(",")):
            t0 = cool_down(adb, a.cool_c, a.cool_max_s)
            extras = {"mode": "measure", "input": "file_images", "input_path": ".",
                      "model": f"{a.stem}_{c['precision']}.tflite", "accel": c["accel"],
                      "duration_s": a.duration_s, "warmup_frames": a.warmup_frames, "warmup_min_s": 5,
                      "data_origin": a.data_origin, "tag": f"{a.tag}_{c['precision']}_{c['accel']}_r{c['rep']}"}
            entry = {**c, "battery_temp_c_start": t0}
            try:
                d = phone.run_session(adb, out, extras, timeout_s=a.duration_s + 300)
                foot = json.loads((d / "footer.json").read_text(encoding="utf-8"))
                entry.update(session_id=d.name, end_reason=foot["end_reason"])
                if foot["end_reason"] != "error" and (d / "header.json").exists():
                    write_summary(d)
                if foot["end_reason"] in {"safety_stop", "budget_stop"}:
                    record["sessions"].append(entry)
                    print(f"stop: {foot['end_reason']}")
                    break
            except (TimeoutError, RuntimeError, OSError, ValueError, KeyError) as e:  # 기록하고 다음 조건
                entry["error"] = f"{type(e).__name__}: {e}"
            record["sessions"].append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
    finally:
        if not a.keep_inputs:
            phone.cleanup(adb, [f"inputs/{n}" for n in pushed], out / "cleanup.jsonl")
        (out / "matrix_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

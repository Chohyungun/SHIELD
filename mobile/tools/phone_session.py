"""adb로 폰이나 에뮬레이터에서 세션을 실행하고, footer가 생기면 로그를 가져와 요약한다.

    python -m mobile.tools.phone_session run --apk <apk> --model <x.tflite> --input <synth.mp4> \
        --extra mode=measure --extra input=file_video --extra input_path=synth.mp4 --extra accel=cpu --out <dir>

네트워크를 쓰지 않는다(adb 는 로컬 USB · 에뮬레이터). 실 모델 · test 이미지 반입은 승인 조건
(앱 전용 저장소만, 측정 뒤 삭제 · 삭제 기록) 을 따른다 — `cleanup` 이 지우고 기록한다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

PKG = "org.nova508.ondevice"
ALLOWED_EXTRAS = {"mode", "input", "input_path", "capture", "model", "accel", "warmup_frames", "warmup_min_s",
                  "measure_frames", "duration_s", "pacing", "probe_s", "idle_s", "site_id", "zone_id",
                  "data_origin", "tag", "save_event_frames", "overlay"}
SAFE = re.compile(r"^[A-Za-z0-9._:/-]+$")


def app_dir() -> str:
    return f"/sdcard/Android/data/{PKG}/files"


def default_adb() -> str:
    home = os.environ.get("ANDROID_HOME")
    if home and (Path(home) / "platform-tools" / "adb").exists():
        return str(Path(home) / "platform-tools" / "adb")
    return "adb"


class Adb:
    def __init__(self, serial: str | None = None, runner: Callable = subprocess.run, adb: str = "adb"):
        self.serial, self.runner, self.adb = serial, runner, adb

    def run(self, *args: str, check: bool = True, timeout: float = 300):
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + list(args)
        r = self.runner(cmd, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} -> {r.returncode}: {r.stderr[-500:]}")
        return r


def install(adb: Adb, apk: Path) -> None:
    adb.run("install", "-r", str(apk))


def grant_camera(adb: Adb) -> None:
    adb.run("shell", "pm", "grant", PKG, "android.permission.CAMERA")


def ensure_app_dirs(adb: Adb, timeout_s: float = 30, poll_s: float = 1) -> None:
    """앱을 한 번 띄워 앱 전용 디렉터리를 앱이 만들게 한다(adb 가 먼저 만들면 앱이 EACCES)."""
    adb.run("shell", "am", "start", "-n", f"{PKG}/.MainActivity")
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if adb.run("shell", "test", "-d", f"{app_dir()}/models", check=False).returncode == 0:
            return
        time.sleep(poll_s)
    raise TimeoutError("app did not create its files/ directories")


def push_model(adb: Adb, tflite: Path) -> None:
    sidecar = tflite.with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar missing for {tflite.name} (app refuses models without it)")
    for p in (tflite, sidecar):
        adb.run("push", str(p), f"{app_dir()}/models/{p.name}")


def push_input(adb: Adb, path: Path) -> None:
    adb.run("push", str(path), f"{app_dir()}/inputs/")


def push_images(adb: Adb, files: list[Path]) -> list[str]:
    """이미지들을 앱 inputs/ 에 평면으로 넣는다(재생은 input=file_images input_path=. ). 넣은 파일명을 돌려준다."""
    names = [Path(f).name for f in files]
    for n in names:
        if not SAFE.match(n) or "/" in n:
            raise ValueError(f"unsafe file name {n!r}")
    for f, n in zip(files, names):
        adb.run("push", str(f), f"{app_dir()}/inputs/{n}")
    return names


def start(adb: Adb, **extras) -> None:
    # 앱이 떠 있으면 extras가 onNewIntent로만 가서 세션을 시작하지 않는다.
    # 직전 세션의 footer를 받은 뒤 -S로 프로세스를 다시 띄운다.
    cmd = ["shell", "am", "start", "-S", "-n", f"{PKG}/.MainActivity", "--es", "autostart", "true"]
    for k, v in extras.items():
        if k not in ALLOWED_EXTRAS:
            raise ValueError(f"unknown extra {k!r}")
        v = str(v).lower() if isinstance(v, bool) else str(v)
        if not SAFE.match(v):
            raise ValueError(f"unsafe value for {k}: {v!r}")
        cmd += ["--es", k, v]
    adb.run(*cmd)


def latest_session(adb: Adb) -> str:
    r = adb.run("shell", "cat", f"{app_dir()}/sessions/last_session.txt", check=False)
    return r.stdout.strip()


def wait_footer(adb: Adb, session_id: str, timeout_s: float = 600, poll_s: float = 2) -> bool:
    path = f"{app_dir()}/sessions/{session_id}/footer.json"
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if adb.run("shell", "test", "-f", path, check=False).returncode == 0:
            return True
        time.sleep(poll_s)
    return False


def pull_session(adb: Adb, session_id: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    adb.run("pull", f"{app_dir()}/sessions/{session_id}", str(dest))
    return dest / session_id


def logcat(adb: Adb, dest: Path, *, since: str | None = None) -> Path:
    filters = []
    if since is not None:
        pid = adb.run("shell", "pidof", "-s", PKG).stdout.strip()
        if not pid.isdecimal():
            raise ValueError("cannot attribute logcat to the measurement process")
        filters = ["-T", since, "--pid", pid]
    r = adb.run("logcat", "-d", "-v", "threadtime", *filters, check=since is not None)
    keep = [x for x in r.stdout.splitlines() if re.search(r"litert|tflite|nova508|delegat|accelerat", x, re.IGNORECASE)]
    dest.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return dest


_REPLACE = re.compile(r"Replacing (\d+) out of (\d+) node\(s\) with delegate \(([^)]+)\) node, yielding (\d+) partitions")


def _delegate_kind(name: str) -> str:
    n = name.lower()
    if "xnnpack" in n:
        return "cpu_xnnpack"
    if "opengl" in n or "opencl" in n or "gpu" in n:
        return "gpu"
    if "npu" in n or "qnn" in n or "neuron" in n or "dispatch" in n:
        return "npu"
    return "other"


def parse_delegation(logcat_text: str) -> dict:
    """logcat 에서 실제 위임 근거를 뽑는다. CompiledModel 생성 성공은 실제 가속기를 말해 주지 않는다
    (에뮬레이터에서 NPU 요청이 예외 없이 생성되고 XNNPACK 으로 돌았다 — 구현 규약)."""
    reps = [{"delegate": m.group(3), "kind": _delegate_kind(m.group(3)), "nodes": int(m.group(1)),
             "total": int(m.group(2)), "partitions": int(m.group(4))}
            for m in _REPLACE.finditer(logcat_text)]
    npu = None
    if "NPU accelerator could not be loaded" in logcat_text:
        npu = False
    elif re.search(r"NPU accelerator.*registered", logcat_text, re.IGNORECASE):
        npu = True
    backend = "opengl" if "Using OpenGL" in logcat_text else ("opencl" if re.search(r"OpenCL.*(created|loaded)", logcat_text) else None)
    effective = max(reps, key=lambda r: r["nodes"])["kind"] if reps else None
    return {"npu_registered": npu, "gpu_backend": backend, "replacements": reps, "effective": effective,
            "source": "logcat (litert/tflite)"}


def cleanup(adb: Adb, names: list[str], record: Path) -> None:
    """반입한 모델 · 입력을 지우고 삭제 기록을 남긴다(승인 조건)."""
    for n in names:
        if not SAFE.match(n):
            raise ValueError(f"unsafe name {n!r}")
        adb.run("shell", "rm", "-rf", f"{app_dir()}/{n}", check=False)
    with record.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"deleted": names, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")


def run_session(adb: Adb, out: Path, extras: dict, timeout_s: float = 900, *, preserve_logcat=False) -> Path:
    before = latest_session(adb)
    since = None
    if preserve_logcat:
        seconds = adb.run("shell", "date", "+%s").stdout.strip()
        if not seconds.isdecimal():
            raise ValueError("cannot read device clock for logcat")
        since = seconds + ".000"
    else:
        adb.run("logcat", "-c", check=False)
    start(adb, **extras)
    sid = before
    end = time.monotonic() + 60
    while sid == before and time.monotonic() < end:
        time.sleep(1)
        sid = latest_session(adb)
    if sid == before:
        raise TimeoutError("session did not start (last_session.txt unchanged)")
    if not wait_footer(adb, sid, timeout_s=timeout_s):
        raise TimeoutError(f"session {sid} did not finish")
    d = pull_session(adb, sid, out)
    lc = logcat(adb, d / "logcat_filtered.txt", since=since)
    deleg = parse_delegation(lc.read_text(encoding="utf-8"))
    (d / "delegation.json").write_text(json.dumps(deleg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.phone_session")
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--serial")
    ap.add_argument("--apk")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--input", action="append", default=[])
    ap.add_argument("--extra", action="append", default=[], help="key=value (앱 extras)")
    ap.add_argument("--grant-camera", action="store_true")
    ap.add_argument("--preserve-logcat", action="store_true", help="read only this run's process and time window")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args(argv)
    adb = Adb(a.serial, adb=default_adb())
    if a.apk:
        install(adb, Path(a.apk))
    if a.grant_camera:
        grant_camera(adb)
    if a.model or a.input:
        ensure_app_dirs(adb)
    for m in a.model:
        push_model(adb, Path(m))
    for i in a.input:
        push_input(adb, Path(i))
    extras = dict(kv.split("=", 1) for kv in a.extra)
    d = run_session(adb, Path(a.out), extras, timeout_s=a.timeout, preserve_logcat=a.preserve_logcat)
    footer = json.loads((d / "footer.json").read_text(encoding="utf-8"))
    if footer["end_reason"] == "error" or not (d / "header.json").exists():
        print(json.dumps(footer, ensure_ascii=False))
        return 1
    from mobile.tools import summarize

    print(summarize.write_summary(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

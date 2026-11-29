"""데모 단계 E 호스트 도구 — 직접 촬영 운용의 실폰 준비 · 회수 · 정리.

하는 일: 데모 APK 갱신 설치(자료 유지) · 모델 한 벌 넣기 · 상태 확인 · 세션 회수 · 넣은 모델 정리,
그리고 직접 촬영 사건을 받는 서버 띄우기(serve) · 받은 결과 확인(check).
허용한 명령 모양만 폰에 보낸다. 설정 변경 · 자료 초기화 · 앱 제거 명령은 통로에 없다.
화면 조작(운용 시작 · 권한 창)은 이 도구의 일이 아니다.
서버는 깨끗한 사본에서 127.0.0.1 · dry-run 알림으로만 띄운다. 서버 코드와 알림의 출처 제한은 바꾸지 않는다.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from mobile.tools import demo_stage_c as stage_c
from mobile.tools.demo_stage_c import (
    DEMO_PKG,
    HOST,
    LIVE_ENV,
    MIN_TOKEN_LEN,
    PROPS,
    S1_PKG,
    SHA,
    TOKEN_ENV,
    port_number,
    sha256_file,
)

FILES = f"/sdcard/Android/data/{DEMO_PKG}/files"
MODELS = f"{FILES}/models"
FLIGHT = f"{MODELS}/flight"
SESSIONS = f"{FILES}/sessions"
LAST_SESSION = f"{SESSIONS}/last_session.txt"
SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.(tflite|json)")
SYNTH_CLASS_MAP = "synth-cmap-0"
# 직접 촬영분(사건 프레임 · 세션 기록)을 두는 곳. 저장소 밖이며 커밋하지 않는다.
OWN_CAPTURE_ROOT = Path.home() / "nova508_data" / "own_capture"
FOOTER_KEYS = ("end_reason", "frames_processed", "events_queued", "events_rejected",
               "event_reject_first_reason", "frames_dropped_pacing", "frames_dropped_camera", "error")
KNOWN = {"install", "uninstall", "reboot", "root", "logcat", "shell", "reverse", "push", "pull"}
STATE_MARK = "DEMO_STAGE_E_STATE.json"
EVENT_SCHEMA = "nova508.inspection_event.v0.2"


class StageEAdb:
    """허용된 명령 모양만 실행한다. 거부한 명령은 인수 없이 종류만 기록한다."""

    def __init__(self, serial, *, runner=None, adb="adb"):
        self.serial = serial
        self.runner, self.adb = runner or subprocess.run, adb
        self.apk_paths, self.install_apk = set(), None
        self.model_files: set[str] = set()    # sha256sum 을 허용하는 원격 모델 파일
        self.pushes: dict[str, str] = {}      # 원격 경로 → 넣을 로컬 파일
        self.owned: set[str] = set()          # 지워도 되는 원격 파일(이 작업이 넣었고 바이트가 확인된 것)
        self.sessions: set[str] = set()       # 목록을 볼 수 있는 세션 폴더
        self.pulls: set[tuple[str, str]] = set()
        self.sent, self.refused = collections.Counter(), []

    def allow_install(self, apk: Path, expected_sha256: str) -> None:
        """로컬 데모 APK 한 파일만 설치 대상으로 연다(강등 · 권한 부여 옵션 없음)."""
        apk = Path(apk)
        if not SHA.fullmatch(expected_sha256) or apk.suffix != ".apk" or not apk.is_file():
            raise ValueError("demo APK path and full sha256 required")
        if sha256_file(apk) != expected_sha256:
            raise ValueError("local demo APK differs from the expected sha256")
        self.install_apk = str(apk)

    def allow_model(self, names, local: dict | None = None) -> None:
        for name in names:
            if not MODEL_NAME.fullmatch(name):
                raise ValueError("model file name not allowed")
            self.model_files.add(f"{FLIGHT}/{name}")
            if local and name in local:
                self.pushes[f"{FLIGHT}/{name}"] = str(local[name])

    def allow_session(self, session: str) -> str:
        if not SESSION_ID.fullmatch(session):
            raise ValueError("session id not allowed")
        self.sessions.add(f"{SESSIONS}/{session}")
        return f"{SESSIONS}/{session}"

    def classify(self, a):
        if len(a) == 3 and a[:2] == ("shell", "getprop") and a[2] in PROPS:
            return "getprop"
        if len(a) == 3 and a[:2] == ("shell", "dumpsys") and a[2] in {"window", "power"}:
            return "dumpsys_" + a[2]
        if len(a) == 4 and a[:3] == ("shell", "pm", "path") and a[3] in {S1_PKG, DEMO_PKG}:
            return "apk_path"
        if len(a) == 3 and a[:2] == ("shell", "sha256sum"):
            if a[2] in self.apk_paths:
                return "apk_sha256"
            if a[2] in self.model_files:
                return "model_file_sha256"
        if self.install_apk and a == ("install", self.install_apk):
            return "install_demo_apk"
        if self.install_apk and a == ("install", "-r", self.install_apk):
            return "update_demo_apk_keep_data"
        if len(a) == 4 and a[:3] == ("shell", "ls", "-1A") and (a[3] in {MODELS, FLIGHT} or a[3] in self.sessions):
            return "list_folder"
        if a == ("shell", "mkdir", FLIGHT):
            return "make_flight_folder"
        if len(a) == 3 and a[0] == "push" and a[2] in self.pushes and self.pushes[a[2]] == a[1]:
            return "push_model_file"
        if len(a) == 4 and a[:3] == ("shell", "rm", "-f") and a[3] in self.owned and a[3] in self.model_files:
            return "remove_owned_model_file"
        if a == ("shell", "cat", LAST_SESSION):
            return "last_session"
        if len(a) == 3 and a[0] == "pull" and (a[1], a[2]) in self.pulls and a[1] in self.sessions:
            return "pull_session"
        return None

    def run(self, *args, check=True, timeout=300):
        if (not self.serial or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", self.serial)
                or self.serial.startswith("emulator-")):
            raise ValueError("physical device serial required; emulator refused")
        kind = self.classify(tuple(args))
        if kind is None:
            self.refused.append({"command": args[0] if args and args[0] in KNOWN else "unsupported",
                                 "reason": "not in stage E command allowlist"})
            raise ValueError("refused command outside stage E allowlist")
        self.sent[kind] += 1
        try:
            result = self.runner([self.adb, "-s", self.serial, *args], capture_output=True,
                                 text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"{kind} transport failure ({type(exc).__name__})") from None
        if check and result.returncode:
            raise RuntimeError(f"{kind} failed (exit {result.returncode})")
        return result


def remote_listing(adb, path) -> list[str] | None:
    """폴더의 항목 이름. 폴더가 없으면 None."""
    result = adb.run("shell", "ls", "-1A", path, check=False)
    if result.returncode:
        return None
    return sorted(line.strip() for line in result.stdout.splitlines() if line.strip())


def remote_sha(adb, path) -> str | None:
    result = adb.run("shell", "sha256sum", path, check=False)
    parts = result.stdout.split()
    return parts[0] if result.returncode == 0 and parts and SHA.fullmatch(parts[0]) else None


def install_update(adb, apk: Path, expected_sha256: str, s1_apk: Path, *, sleep=time.sleep,
                   polls=12, wait_s=5.0) -> dict:
    """데모 APK 를 새 판으로 바꾼다. 이미 깔려 있으면 자료를 유지하는 교체(-r)만 쓴다.

    앱 제거 · 자료 초기화 · 강등은 하지 않는다. 설치 명령이 실패를 보고해도 지우지 않고
    설치된 APK 의 해시를 다시 확인한다(이 폰은 실패 보고 뒤 늦게 설치가 끝난 적이 있다).
    """
    adb.allow_install(apk, expected_sha256)
    facts = stage_c.device_facts(adb, s1_apk)
    previous = facts["demo_apk_sha256"]
    result = {"previous_demo_apk_sha256": previous, "demo_apk_sha256": expected_sha256,
              "s1_apk_sha256": facts["s1_apk_sha256"]}
    if previous == expected_sha256:
        return {**result, "action": "already_installed"}
    command = ("install", adb.install_apk) if previous is None else ("install", "-r", adb.install_apk)
    done = adb.run(*command, check=False, timeout=600)
    installed, waited = stage_c.installed_apk(adb, DEMO_PKG), 0
    while installed != expected_sha256 and waited < polls:
        sleep(wait_s)
        waited += 1
        installed = stage_c.installed_apk(adb, DEMO_PKG)
    if installed != expected_sha256:
        raise RuntimeError("installed demo APK differs from the expected sha256")
    if stage_c.installed_apk(adb, S1_PKG) != facts["s1_apk_sha256"]:
        raise RuntimeError("S1 APK changed during demo install")
    return {**result, "action": "installed" if previous is None else "updated",
            "install_exit": done.returncode, "polls_after_install": waited}


def local_model(model: Path) -> dict:
    """넣을 모델 한 벌(.tflite + 같은 이름 .json)을 기기에 손대기 전에 확인한다."""
    model = Path(model)
    sidecar = model.with_suffix(".json")
    if model.suffix != ".tflite" or not model.is_file() or not sidecar.is_file():
        raise ValueError("a .tflite model and its same-name .json sidecar are required")
    if not MODEL_NAME.fullmatch(model.name) or not MODEL_NAME.fullmatch(sidecar.name):
        raise ValueError("model file name not allowed")
    try:
        doc = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("sidecar is not readable JSON") from None
    if not isinstance(doc, dict) or doc.get("sidecar_version") != 2:
        raise ValueError("sidecar version 2 required")
    if doc.get("artifact_file") != model.name:
        raise ValueError("sidecar names a different model file")
    if not isinstance(doc.get("class_map_version"), str) or doc["class_map_version"] == SYNTH_CLASS_MAP:
        raise ValueError("synthetic stand-in model is not used for own-capture runs")
    digest = sha256_file(model)
    if doc.get("artifact_sha256") != digest:
        raise ValueError("sidecar sha256 differs from the model file")
    return {"paths": {model.name: model, sidecar.name: sidecar},
            "sha256": {model.name: digest, sidecar.name: sha256_file(sidecar)},
            "facts": {key: doc.get(key) for key in ("model_id", "model_version", "precision", "class_map_version")}}


def push_model(adb, model: Path, s1_apk: Path) -> dict:
    """모델 한 벌을 데모 앱의 models/flight 에 넣는다. 반환값이 곧 정리 때 쓰는 장부다.

    폴더에 다른 항목이 있거나 같은 이름의 다른 바이트가 있으면 아무것도 바꾸지 않고 멈춘다.
    """
    local = local_model(model)
    facts = stage_c.device_facts(adb, s1_apk)
    if facts["demo_apk_sha256"] is None:
        raise ValueError("demo app is not installed")
    if remote_listing(adb, MODELS) is None:
        raise ValueError("models folder is missing; run the synthetic demo session once in the app first")
    names = sorted(local["paths"])
    adb.allow_model(names, local["paths"])
    present = remote_listing(adb, FLIGHT)
    if present is None:
        adb.run("shell", "mkdir", FLIGHT)
    else:
        if set(present) - set(names):
            raise ValueError("unexpected item in the flight model folder; nothing was changed")
        for name in present:
            if remote_sha(adb, f"{FLIGHT}/{name}") != local["sha256"][name]:
                raise ValueError("a different file with the same name is already on the phone; not overwritten")
    reused, pushed = sorted(present or []), []
    for name in names:
        if name in reused:
            continue
        remote = f"{FLIGHT}/{name}"
        adb.owned.add(remote)
        adb.run("push", str(local["paths"][name]), remote, timeout=600)
        if remote_sha(adb, remote) != local["sha256"][name]:
            adb.run("shell", "rm", "-f", remote, check=False)
            raise RuntimeError("pushed file sha256 differs from the local file; the pushed file was removed")
        pushed.append(name)
    return {"remote_dir": "models/flight", "pushed": pushed, "reused": reused, "files": local["sha256"],
            "model": local["facts"], "demo_apk_sha256": facts["demo_apk_sha256"]}


def journal_files(journal) -> dict:
    files = journal.get("files") if isinstance(journal, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError("journal has no files")
    for name, digest in files.items():
        if (not isinstance(name, str) or not MODEL_NAME.fullmatch(name)
                or not isinstance(digest, str) or not SHA.fullmatch(digest)):
            raise ValueError("journal entry is malformed")
    return files


def cleanup_model(adb, journal: dict) -> dict:
    """장부에 있고 바이트가 장부와 같은 파일만 지운다. 폴더에 남은 것이 0 인지 보고한다."""
    files = journal_files(journal)
    adb.allow_model(files)
    present = remote_listing(adb, FLIGHT) or []
    removed = []
    for name in sorted(files):
        remote = f"{FLIGHT}/{name}"
        if name in present and remote_sha(adb, remote) == files[name]:
            adb.owned.add(remote)
            adb.run("shell", "rm", "-f", remote)
            removed.append(name)
    left = remote_listing(adb, FLIGHT) or []
    return {"removed": removed, "left": left, "verified_zero": not left}


def session_summary(folder: Path) -> dict:
    frames = sorted((folder / "frames").glob("*.jpg")) if (folder / "frames").is_dir() else []
    lines = {}
    for path in sorted(folder.glob("*.jsonl")):
        with path.open("rb") as f:
            lines[path.name] = sum(1 for _ in f)
    try:
        doc = json.loads((folder / "footer.json").read_text(encoding="utf-8"))
        footer = {key: doc[key] for key in FOOTER_KEYS if key in doc}
    except (OSError, ValueError, TypeError):
        footer = None
    return {"frames_jpg": len(frames),
            "frame_name_mismatch": sum(sha256_file(path) != path.stem for path in frames),
            "jsonl_lines": lines, "footer": footer,
            "bytes": sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())}


def pull_session(adb, session: str, dest: Path, approved_root: Path) -> dict:
    """세션 폴더 하나를 승인된 자료 폴더 아래의 새 폴더로 복사한다. 폰의 기록은 지우지 않는다."""
    dest = Path(dest)
    if session != "last" and not SESSION_ID.fullmatch(session):
        raise ValueError("session id not allowed")
    if dest.exists() or dest.is_symlink():
        raise ValueError("destination must be a new folder")
    root = Path(approved_root).resolve(strict=True)
    if root not in dest.resolve().parents:
        raise ValueError("destination is outside the approved data root")
    if session == "last":
        session = adb.run("shell", "cat", LAST_SESSION, check=False).stdout.strip()
        if not SESSION_ID.fullmatch(session):
            raise ValueError("last session id is unreadable")
    remote = adb.allow_session(session)
    if remote_listing(adb, remote) is None:
        raise ValueError("session not found on the phone")
    dest.parent.mkdir(parents=True, exist_ok=True)
    adb.pulls.add((remote, str(dest)))
    adb.run("pull", remote, str(dest), timeout=1800)
    if not dest.is_dir():
        raise RuntimeError("pull finished without creating the destination folder")
    return {"session": session, "dest": str(dest), **session_summary(dest)}


def status(adb) -> dict:
    """읽기만 한다: 데모 APK 해시 · models/flight 의 항목과 해시 · 마지막 세션 이름."""
    entries = remote_listing(adb, FLIGHT)
    safe = [name for name in entries or [] if MODEL_NAME.fullmatch(name)]
    adb.allow_model(safe)
    last = adb.run("shell", "cat", LAST_SESSION, check=False).stdout.strip()
    return {"demo_apk_sha256": stage_c.installed_apk(adb, DEMO_PKG),
            "flight_folder": None if entries is None else {
                name: remote_sha(adb, f"{FLIGHT}/{name}") if name in safe else None for name in entries},
            "last_session": last if SESSION_ID.fullmatch(last) else None}


def serve_settings(server_root: Path, state_dir: Path, approved_root: Path, env: dict) -> tuple[Path, Path, Path, str]:
    """서버를 띄우기 전 검사. 토큰 값은 반환만 하고 어디에도 쓰지 않는다."""
    root, state = stage_c.clean_server_root(server_root), Path(state_dir).resolve()
    if not Path(approved_root).is_dir():
        raise ValueError("own-capture data root does not exist")
    approved = Path(approved_root).resolve()
    token = env.get(TOKEN_ENV) or ""
    if len(token) < MIN_TOKEN_LEN:
        raise ValueError(f"{TOKEN_ENV} must be set to at least {MIN_TOKEN_LEN} characters")
    if any(env.get(name) for name in LIVE_ENV):
        raise ValueError("live-notification settings are present in the environment; refused")
    if state == root or state.is_relative_to(root) or root.is_relative_to(state):
        raise ValueError("state dir must be outside the server code")
    if approved not in state.parents:
        raise ValueError("state dir must be inside the own-capture data root")
    if state.exists() and any(state.iterdir()) and not (state / STATE_MARK).is_file():
        raise ValueError("state dir must be new or one created by this launcher")
    return root, state, approved, token


def serve(server_root: Path, state_dir: Path, port: int, env: dict, *, run=None) -> None:
    """직접 촬영 사건을 받는 서버. 서버의 기존 승인 폴더 설정만 쓰고 알림은 dry-run · 기본 출처 제한 그대로다."""
    root, state, approved, token = serve_settings(server_root, state_dir, OWN_CAPTURE_ROOT, env)
    sys.path.insert(0, str(root))
    from server.app import create_app
    from server.config import load_config, validate_config

    cfg = replace(load_config(env={TOKEN_ENV: token}), state_dir=state, real_data_approved_root=approved)
    if (cfg.notify_mode != "dry_run" or cfg.effective_notify_mode != "dry_run"
            or cfg.discord_webhook_url or cfg.discord_bot_token
            or tuple(cfg.notify_allowed_origins) != ("synthetic",)):
        raise ValueError("server configuration is not dry-run with the default notification origins; refused")
    validate_config(cfg)
    state.mkdir(parents=True, exist_ok=True)
    if not (state / STATE_MARK).is_file():
        (state / STATE_MARK).write_text(json.dumps(
            {"schema": "nova508.demo.stage_e_state/v1", "notify_mode": cfg.effective_notify_mode,
             "host": HOST, "accepts": "own_capture events (approved root = own-capture data folder)"}) + "\n",
            encoding="utf-8")
    app = create_app(cfg)
    if run is None:
        import uvicorn
        run = uvicorn.run
    run(app, host=HOST, port=port_number(port), log_level="info")


def state_facts(state_dir: Path) -> dict:
    """서버 상태 폴더의 표식과 dry-run 알림 기록 줄 수(내용은 옮기지 않는다)."""
    mark = Path(state_dir) / STATE_MARK
    if not mark.is_file():
        raise ValueError("state dir was not created by the stage E launcher")
    log = Path(state_dir) / "notify" / "dryrun.jsonl"
    lines = sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip()) if log.is_file() else 0
    return {"checked": True, "notify_mode": json.loads(mark.read_text(encoding="utf-8"))["notify_mode"],
            "dryrun_log_lines": lines}


def expectations(result: dict, *, events=None, reports=None) -> list[str]:
    """이 서버 상태에는 직접 촬영 사건(v0.2)만 있어야 한다. 다른 출처가 섞이면 문제로 적는다."""
    problems = []
    if events is not None and result["events"] != events:
        problems.append(f"events {result['events']} != expected {events}")
    if reports is not None and result["reports"] != reports:
        problems.append(f"reports {result['reports']} != expected {reports}")
    for item in result["items"]:
        if item.get("data_origin") != "own_capture":
            problems.append("an event with an origin other than own_capture is present")
        if item.get("schema_version") != EVENT_SCHEMA:
            problems.append("an event with an unexpected schema version is present")
    return sorted(set(problems))


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name, *, s1=False):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True, help="증거 JSON(새 파일)")
        p.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
        p.add_argument("--adb", default="adb")
        if s1:
            p.add_argument("--s1-apk", type=Path, required=True)
        return p

    p = add("install", s1=True)
    p.add_argument("--apk", type=Path, required=True)
    p.add_argument("--apk-sha256", required=True)
    add("push-model", s1=True).add_argument("--model", type=Path, required=True)
    add("status")
    p = add("pull-session")
    p.add_argument("--session", default="last")
    p.add_argument("--dest", type=Path, required=True)
    add("cleanup-model").add_argument("--journal", type=Path, required=True)
    p = sub.add_parser("serve")
    p.add_argument("--server-root", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--port", type=port_number, required=True)
    p = sub.add_parser("check")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=port_number, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--expect-events", type=int)
    p.add_argument("--expect-reports", type=int)
    return ap


def main(argv=None, *, runner=None, connect=None, env=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "serve":
        serve(args.server_root, args.state_dir, args.port, os.environ if env is None else env)
        return 0
    if args.out.exists():
        raise FileExistsError(f"evidence file already exists: {args.out.name}")
    payload = {"command": args.command, "ok": False}
    if args.command == "check":
        try:
            result = stage_c.collect(stage_c.Loopback(args.port, connect=connect))
            result.update(schema="nova508.demo.stage_e_check/v1", state=state_facts(args.state_dir))
            result["problems"] = expectations(result, events=args.expect_events, reports=args.expect_reports)
            payload.update(ok=not result["problems"], result=result)
        except (ValueError, RuntimeError, OSError) as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
        digest = stage_c.write_evidence(args.out, payload)
        shown = {k: v for k, v in payload.get("result", {}).items() if k != "items"}
        print(json.dumps({"ok": payload["ok"], "error": payload.get("error"), "evidence_sha256": digest, **shown},
                         ensure_ascii=False))
        return 0 if payload["ok"] else 1
    adb = StageEAdb(args.serial, runner=runner, adb=args.adb)
    try:
        if args.command == "install":
            result = install_update(adb, args.apk, args.apk_sha256, args.s1_apk)
        elif args.command == "push-model":
            result = push_model(adb, args.model, args.s1_apk)
        elif args.command == "status":
            result = status(adb)
        elif args.command == "pull-session":
            result = pull_session(adb, args.session, args.dest, OWN_CAPTURE_ROOT)
        else:
            journal = json.loads(args.journal.read_text(encoding="utf-8"))
            result = cleanup_model(adb, journal.get("result", journal) if isinstance(journal, dict) else journal)
        payload.update(ok=True, result=result)
    except (ValueError, RuntimeError, OSError) as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
    payload.update(refused_commands=adb.refused, commands_sent=dict(adb.sent))
    digest = stage_c.write_evidence(args.out, payload, serial=args.serial)
    print(json.dumps({"ok": payload["ok"], "error": payload.get("error"), "evidence_sha256": digest},
                     ensure_ascii=False))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

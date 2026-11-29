"""데모 단계 C(실폰 → Mac 로컬 서버, dry-run) 호스트 보조 도구. 절차는 mobile/DEMO-stage-c.md.

import · 시험에서는 기기 · 네트워크를 부르지 않는다. 폰으로 나가는 명령은 허용 목록의 모양만 실행하고
(삭제 · 설정 변경 · S1 앱 쓰기 없음), HTTP 는 127.0.0.1 로만 나간다. 토큰은 환경변수에서만 읽고
출력 · 증거 파일에 남기지 않는다. 서버는 로컬 설정이 없는 깨끗한 사본에서 dry-run 으로만 띄운다.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

S1_PKG = "org.nova508.ondevice"
DEMO_PKG = "org.nova508.ondevice.demo"
DEMO_ACTIVITY = f"{DEMO_PKG}/org.nova508.ondevice.demo.DemoActivity"
S1_APK_SHA16 = "0f4cac9d7ec84a41"
HOST = "127.0.0.1"
TOKEN_ENV = "NOVA508_INGEST_TOKEN"
MIN_TOKEN_LEN = 16
LIVE_ENV = ("NOVA508_DISCORD_WEBHOOK_URL", "NOVA508_DISCORD_BOT_TOKEN", "NOVA508_NOTIFY_MODE",
            "NOVA508_PUBLIC_BASE_URL")
LOCAL_SETTINGS = (".env.local", "configs/local/server.yaml")
MARK = "DEMO_STAGE_C_STATE.json"
CONSUMER_TOKEN = "stage-c-consumer-check-token-0001"
MAX_RESPONSE = 4 * 1024 * 1024
SNAPSHOT = ("shell", "run-as", S1_PKG, "sh", "-c",
            ("'find . -type f -not -path \"./cache/*\" -not -path \"./code_cache/*\" "
             "-exec sha256sum {} +'"))
PROPS = {"ro.kernel.qemu", "ro.product.model", "ro.build.version.release", "ro.build.version.sdk",
         "ro.soc.model"}
SHA = re.compile(r"[0-9a-f]{64}")
EVENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def port_number(value) -> int:
    port = int(value)
    if not 1024 <= port <= 65535:
        raise ValueError("port must be 1024-65535")
    return port


class StageCAdb:
    """허용된 명령 모양만 실행한다. 거부한 명령은 인수 없이 종류만 기록한다."""

    def __init__(self, serial, *, port=None, runner=None, adb="adb"):
        self.serial, self.port = serial, port
        self.runner, self.adb = runner or subprocess.run, adb
        self.apk_paths, self.install_apk = set(), None
        self.sent, self.refused = collections.Counter(), []

    def allow_install(self, apk: Path, expected_sha256: str) -> None:
        """로컬 데모 APK 한 파일만 설치 대상으로 연다(교체 · 강등 · 권한 부여 옵션 없음)."""
        apk = Path(apk)
        if not SHA.fullmatch(expected_sha256) or apk.suffix != ".apk" or not apk.is_file():
            raise ValueError("demo APK path and full sha256 required")
        if sha256_file(apk) != expected_sha256:
            raise ValueError("local demo APK differs from the expected sha256")
        self.install_apk = str(apk)

    def classify(self, a):
        if a == SNAPSHOT:
            return "s1_private_snapshot"
        if len(a) == 3 and a[:2] == ("shell", "getprop") and a[2] in PROPS:
            return "getprop"
        if len(a) == 3 and a[:2] == ("shell", "dumpsys") and a[2] in {"window", "power"}:
            return "dumpsys_" + a[2]
        if len(a) == 4 and a[:3] == ("shell", "pm", "path") and a[3] in {S1_PKG, DEMO_PKG}:
            return "apk_path"
        if len(a) == 3 and a[:2] == ("shell", "sha256sum") and a[2] in self.apk_paths:
            return "apk_sha256"
        if len(a) == 2 and a[0] == "install" and self.install_apk and a[1] == self.install_apk:
            return "install_demo_apk"
        if a == ("reverse", "--list"):
            return "reverse_list"
        if self.port and a == ("reverse", f"tcp:{self.port}", f"tcp:{self.port}"):
            return "reverse_add"
        if self.port and a == ("reverse", "--remove", f"tcp:{self.port}"):
            return "reverse_remove"
        if a == ("shell", "am", "start", "-n", DEMO_ACTIVITY):
            return "open_demo_app"
        return None

    def run(self, *args, check=True, timeout=300):
        if (not self.serial or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", self.serial)
                or self.serial.startswith("emulator-")):
            raise ValueError("physical device serial required; emulator refused")
        kind = self.classify(tuple(args))
        if kind is None:
            known = {"install", "uninstall", "reboot", "root", "logcat", "shell", "reverse", "push"}
            self.refused.append({"command": args[0] if args and args[0] in known else "unsupported",
                                 "reason": "not in stage C command allowlist"})
            raise ValueError("refused command outside stage C allowlist")
        self.sent[kind] += 1
        try:
            result = self.runner([self.adb, "-s", self.serial, *args], capture_output=True,
                                 text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"{kind} transport failure ({type(exc).__name__})") from None
        if check and result.returncode:
            raise RuntimeError(f"{kind} failed (exit {result.returncode})")
        return result


def check_unlocked(adb) -> None:
    window = adb.run("shell", "dumpsys", "window").stdout
    power = adb.run("shell", "dumpsys", "power").stdout
    if (set(re.findall(r"isKeyguardShowing=(true|false)", window)) != {"false"}
            or set(re.findall(r"mWakefulness=([A-Za-z]+)", power)) != {"Awake"}):
        raise ValueError("phone locked, asleep, or lock state unknown")


def installed_apk(adb, package) -> str | None:
    """설치된 APK 의 sha256. 미설치면 None. 여러 APK · 이상한 경로는 중단."""
    result = adb.run("shell", "pm", "path", package, check=False)
    lines = result.stdout.strip().splitlines()
    if not lines and result.returncode == 1 and not result.stderr.strip():
        return None
    if (result.returncode != 0 or len(lines) != 1
            or not re.fullmatch(r"package:/[A-Za-z0-9_./=+~-]+\.apk", lines[0])):
        raise ValueError("single installed APK path required")
    path = lines[0][8:]
    adb.apk_paths.add(path)
    out = adb.run("shell", "sha256sum", path).stdout.split()
    if not out or not SHA.fullmatch(out[0]):
        raise ValueError("installed APK hash unavailable")
    return out[0]


def device_facts(adb, s1_apk: Path) -> dict:
    """실기기 · 잠금 해제 · S1 APK 불변을 확인한다. 여기까지 기기 쓰기는 없다."""
    local = sha256_file(s1_apk)
    if not local.startswith(S1_APK_SHA16):
        raise ValueError("local APK does not match the frozen S1 APK")
    if adb.run("shell", "getprop", "ro.kernel.qemu").stdout.strip() == "1":
        raise ValueError("emulator refused")
    check_unlocked(adb)
    if installed_apk(adb, S1_PKG) != local:
        raise ValueError("installed S1 APK differs from the frozen S1 APK")
    facts = {name: adb.run("shell", "getprop", prop).stdout.strip() for name, prop in (
        ("model", "ro.product.model"), ("android", "ro.build.version.release"),
        ("sdk", "ro.build.version.sdk"), ("soc", "ro.soc.model"))}
    return {**facts, "s1_apk_sha256": local, "demo_apk_sha256": installed_apk(adb, DEMO_PKG)}


def private_snapshot(adb) -> dict:
    snapshot = {}
    for line in adb.run(*SNAPSHOT, timeout=120).stdout.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+(\./.+)", line.strip())
        if not match or match[2] in snapshot:
            raise ValueError("private snapshot malformed; comparison unavailable")
        snapshot[match[2]] = match[1]
    return snapshot


def compare_snapshots(before: dict, after: dict) -> dict:
    return {"files_before": len(before), "files_after": len(after),
            "changed": sum(before[n] != after[n] for n in before.keys() & after.keys()),
            "added": len(after.keys() - before.keys()),
            "removed": len(before.keys() - after.keys())}


def install_demo(adb, apk: Path, expected_sha256: str, s1_apk: Path) -> dict:
    """데모 APK 가 없을 때만 설치한다. 다른 판이 깔려 있으면 지우지 않고 멈춘다."""
    facts = device_facts(adb, s1_apk)
    adb.allow_install(apk, expected_sha256)
    if facts["demo_apk_sha256"] == expected_sha256:
        action = "already_installed"
    elif facts["demo_apk_sha256"] is not None:
        raise ValueError("a different demo APK is installed; not replaced or removed")
    else:
        adb.run("install", adb.install_apk, timeout=600)
        action = "installed"
    if installed_apk(adb, DEMO_PKG) != expected_sha256:
        raise RuntimeError("installed demo APK differs from the expected sha256")
    if installed_apk(adb, S1_PKG) != facts["s1_apk_sha256"]:
        raise RuntimeError("S1 APK changed during demo install")
    return {"action": action, "demo_apk_sha256": expected_sha256,
            "s1_apk_sha256": facts["s1_apk_sha256"]}


def reverse_mapped(adb) -> bool:
    wanted = (f"tcp:{adb.port}", f"tcp:{adb.port}")
    return any(tuple(line.split()[-2:]) == wanted
               for line in adb.run("reverse", "--list").stdout.splitlines() if line.strip())


def reverse(adb, *, remove=False) -> dict:
    if remove:
        adb.run("reverse", "--remove", f"tcp:{adb.port}", check=False)
    else:
        adb.run("reverse", f"tcp:{adb.port}", f"tcp:{adb.port}")
    mapped = reverse_mapped(adb)
    if mapped == remove:
        raise RuntimeError("reverse mapping state differs from the request")
    return {"port": adb.port, "mapped": mapped}


class Loopback:
    """127.0.0.1 로만 나간다 — 호스트를 받는 인자가 없다. 리다이렉트 · 프록시를 따르지 않는다."""

    def __init__(self, port, *, connect=None):
        self.port = port_number(port)
        self._connect = connect or (
            lambda: http.client.HTTPConnection(HOST, self.port, timeout=15))

    def request(self, method, path, body=None, token=None):
        if method not in {"GET", "POST"} or not re.fullmatch(r"/[A-Za-z0-9/_.:?=&-]*", path) \
                or path.startswith("//"):
            raise ValueError("request refused: loopback API path required")
        headers = {"Accept": "application/json", "Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        conn = self._connect()
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read(MAX_RESPONSE + 1)
        finally:
            conn.close()
        if len(raw) > MAX_RESPONSE:
            raise ValueError("response too large")
        try:
            return response.status, json.loads(raw)
        except ValueError:
            raise RuntimeError(f"non-JSON response (HTTP {response.status})") from None


def fetch_event(client, event_id) -> dict:
    if not EVENT_ID.fullmatch(event_id or ""):
        raise ValueError("invalid event id")
    status, found = client.request("GET", f"/api/v1/events/{event_id}")
    if status != 200 or found.get("event", {}).get("event_id") != event_id:
        raise RuntimeError(f"event not found on the stage C server (HTTP {status})")
    return found


def state_facts(state_dir: Path | None) -> dict:
    """서버 상태 폴더의 표식과 dry-run 알림 기록 줄 수(내용은 옮기지 않는다)."""
    if state_dir is None:
        return {"checked": False}
    mark = Path(state_dir) / MARK
    if not mark.is_file():
        raise ValueError("state dir was not created by the stage C launcher")
    log = Path(state_dir) / "notify" / "dryrun.jsonl"
    lines = sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip()) \
        if log.is_file() else 0
    return {"checked": True, "notify_mode": json.loads(mark.read_text(encoding="utf-8"))["notify_mode"],
            "dryrun_log_lines": lines}


def collect(client, state_dir: Path | None = None) -> dict:
    status, health = client.request("GET", "/healthz")
    if status != 200 or health.get("status") != "ok":
        raise RuntimeError(f"server not ready (HTTP {status})")
    ids, cursor = [], None
    while True:
        status, page = client.request(
            "GET", "/api/v1/events?limit=200" + (f"&cursor={cursor}" if cursor else ""))
        if status != 200 or not isinstance(page.get("items"), list):
            raise RuntimeError(f"event list unavailable (HTTP {status})")
        ids += [item["event_id"] for item in page["items"]]
        cursor = page.get("next_cursor")
        if cursor is None or len(ids) > 1000:
            break
    items = []
    for event_id in ids:
        found = fetch_event(client, event_id)
        event, server = found["event"], found["server"]
        status, report = client.request("GET", f"/api/v1/events/{event_id}/report")
        if status not in {200, 404}:
            raise RuntimeError(f"report lookup failed (HTTP {status})")
        model = event.get("model") or {}
        items.append({
            "event_id": event_id, "server_seq": server["server_seq"],
            "body_sha256": server["body_sha256"], "attempt_count": server["attempt_count"],
            "received_at": server["received_at"], "last_received_at": server["last_received_at"],
            "conflict_count": server.get("conflict_count"),
            "schema_version": event.get("schema_version"), "data_origin": event.get("data_origin"),
            "model_id": model.get("model_id"), "model_version": model.get("model_version"),
            "detections": len(event.get("detections") or []),
            "delivery_mode": (server.get("first_delivery") or {}).get("mode"),
            "report": None if status == 404 else {
                "report_id": report["report_id"], "status": report["status"],
                "head_revision": report["head_revision"], "last_error": report["last_error"]}})
    return {"schema": "nova508.demo.stage_c_check/v1",
            "server_health_schema": health.get("schema_version"),
            "events": len(items), "reports": sum(i["report"] is not None for i in items),
            "non_synthetic_events": sum(i["data_origin"] != "synthetic" for i in items),
            "items": items, "state": state_facts(state_dir)}


def expectations(result: dict, *, events=None, reports=None) -> list[str]:
    problems = []
    if events is not None and result["events"] != events:
        problems.append(f"events {result['events']} != {events}")
    if reports is not None and result["reports"] != reports:
        problems.append(f"reports {result['reports']} != {reports}")
    if result["non_synthetic_events"]:
        problems.append("non-synthetic event present")
    if result["state"].get("checked") and result["state"]["notify_mode"] != "dry_run":
        problems.append("server state is not dry-run")
    return problems


def wire_body(found: dict) -> bytes:
    """서버가 저장한 정규 본문 + 첫 전달 정보로 요청 본문을 다시 만든다(폰 원문 바이트가 아니다)."""
    return json.dumps({**found["event"], "delivery": found["server"]["first_delivery"]},
                      ensure_ascii=False, separators=(",", ":")).encode()


def replay(client, event_id, token) -> dict:
    """같은 사건을 Mac 에서 한 번 더 보내 duplicate 처리를 본다. 사건 · 보고서 수는 그대로여야 한다."""
    if not token or len(token) < MIN_TOKEN_LEN:
        raise ValueError(f"{TOKEN_ENV} is required for the replay")
    before, found = collect(client), fetch_event(client, event_id)
    status, receipt = client.request("POST", "/api/v1/events", body=wire_body(found), token=token)
    after = collect(client)
    was = next(i for i in before["items"] if i["event_id"] == event_id)
    now = next(i for i in after["items"] if i["event_id"] == event_id)
    ok = (status == 200 and receipt.get("status") == "duplicate"
          and receipt.get("body_sha256") == was["body_sha256"]
          and (after["events"], after["reports"]) == (before["events"], before["reports"])
          and now["attempt_count"] == was["attempt_count"] + 1 and now["report"] == was["report"])
    return {"schema": "nova508.demo.stage_c_replay/v1", "ok": ok, "event_id": event_id,
            "http_status": status, "receipt_status": receipt.get("status"),
            "body_sha256": was["body_sha256"],
            "events": [before["events"], after["events"]],
            "reports": [before["reports"], after["reports"]],
            "attempt_count": [was["attempt_count"], now["attempt_count"]],
            "source": "server-normalized body replayed from the Mac; not the phone's raw bytes"}


def clean_server_root(root: Path) -> Path:
    root = Path(root).resolve()
    if not (root / "server" / "app.py").is_file():
        raise ValueError("server root must contain server/app.py")
    if any((root / name).exists() for name in LOCAL_SETTINGS):
        raise ValueError("server root has local settings; use a clean copy without them")
    return root


def consumer_check(server_root: Path, found: dict) -> dict:
    """폰이 만든 사건을 E 의 새 임시 서버(TestClient)에 처음부터 다시 넣어 본다. 네트워크 0."""
    root = clean_server_root(server_root)
    sys.path.insert(0, str(root))
    from fastapi.testclient import TestClient
    from server.app import create_app
    from server.config import default_config

    body, event_id = wire_body(found), found["event"]["event_id"]
    headers = {"Authorization": "Bearer " + CONSUMER_TOKEN, "Content-Type": "application/json"}
    with tempfile.TemporaryDirectory(prefix="stage-c-consumer-") as tmp:
        app = create_app(default_config(state_dir=Path(tmp) / "state", ingest_token=CONSUMER_TOKEN))
        with TestClient(app) as client:
            first = client.post("/api/v1/events", content=body, headers=headers)
            second = client.post("/api/v1/events", content=body, headers=headers)
            listed = client.get("/api/v1/events?limit=200").json()["items"]
            report = client.get(f"/api/v1/events/{event_id}/report")
    ok = (first.status_code == 201 and first.json().get("status") == "created"
          and first.json().get("body_sha256") == found["server"]["body_sha256"]
          and second.status_code == 200 and second.json().get("status") == "duplicate"
          and len(listed) == 1 and report.status_code == 200)
    return {"schema": "nova508.demo.stage_c_consumer/v1", "ok": ok, "event_id": event_id,
            "first": [first.status_code, first.json().get("status")],
            "second": [second.status_code, second.json().get("status")],
            "body_sha256_matches_stage_c_server": first.json().get("body_sha256")
            == found["server"]["body_sha256"],
            "events": len(listed), "report_http": report.status_code,
            "source": "server-normalized body + first delivery; not the phone's raw bytes"}


def serve_settings(server_root: Path, state_dir: Path, env: dict) -> tuple[Path, Path, str]:
    """서버를 띄우기 전 검사. 토큰 값은 반환만 하고 어디에도 쓰지 않는다."""
    root, state = clean_server_root(server_root), Path(state_dir).resolve()
    token = env.get(TOKEN_ENV) or ""
    if len(token) < MIN_TOKEN_LEN:
        raise ValueError(f"{TOKEN_ENV} must be set to at least {MIN_TOKEN_LEN} characters")
    if any(env.get(name) for name in LIVE_ENV):
        raise ValueError("live-notification settings are present in the environment; refused")
    if state == root or state.is_relative_to(root) or root.is_relative_to(state):
        raise ValueError("state dir must be outside the server code")
    if state.exists() and any(state.iterdir()) and not (state / MARK).is_file():
        raise ValueError("state dir must be new or one created by this launcher")
    return root, state, token


def serve(server_root: Path, state_dir: Path, port: int, env: dict, *, run=None) -> None:
    root, state, token = serve_settings(server_root, state_dir, env)
    sys.path.insert(0, str(root))
    from server.app import create_app
    from server.config import load_config, validate_config

    cfg = replace(load_config(env={TOKEN_ENV: token}), state_dir=state)
    if (cfg.notify_mode != "dry_run" or cfg.effective_notify_mode != "dry_run"
            or cfg.discord_webhook_url or cfg.discord_bot_token
            or cfg.real_data_approved_root is not None):
        raise ValueError("server configuration is not synthetic dry-run; refused")
    validate_config(cfg)
    state.mkdir(parents=True, exist_ok=True)
    if not (state / MARK).is_file():
        (state / MARK).write_text(json.dumps(
            {"schema": "nova508.demo.stage_c_state/v1", "notify_mode": cfg.effective_notify_mode,
             "host": HOST}) + "\n", encoding="utf-8")
    app = create_app(cfg)
    if run is None:
        import uvicorn
        run = uvicorn.run
    run(app, host=HOST, port=port_number(port), log_level="info")


def redact(value, secrets: dict):
    if isinstance(value, dict):
        return {k: redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret, label in secrets.items():
            if secret:
                value = value.replace(secret, label)
    return value


def write_evidence(path: Path, payload: dict, *, serial=None, token=None) -> str:
    """새 파일로만 쓴다. serial · 홈 경로 · 토큰은 가린다."""
    secrets = {token or "": "<token>", serial or "": "<serial>", str(Path.home()): "~"}
    data = (json.dumps(redact(payload, secrets), ensure_ascii=False, indent=1, sort_keys=True)
            + "\n").encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name, *, phone=False, port=False):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=name != "serve")
        if phone:
            p.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
            p.add_argument("--adb", default="adb")
            p.add_argument("--s1-apk", type=Path, required=True)
        if port:
            p.add_argument("--port", type=port_number, required=True)
        return p

    add("preflight", phone=True)
    p = add("install", phone=True)
    p.add_argument("--apk", type=Path, required=True)
    p.add_argument("--apk-sha256", required=True)
    p = add("reverse", phone=True, port=True)
    p.add_argument("--remove", action="store_true")
    add("open", phone=True)
    p = add("teardown", phone=True, port=True)
    p.add_argument("--before", type=Path, required=True)
    p = add("serve", port=True)
    p.add_argument("--server-root", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p = add("check", port=True)
    p.add_argument("--state-dir", type=Path)
    p.add_argument("--expect-events", type=int)
    p.add_argument("--expect-reports", type=int)
    p = add("replay", port=True)
    p.add_argument("--event-id", required=True)
    p = add("consumer", port=True)
    p.add_argument("--event-id", required=True)
    p.add_argument("--server-root", type=Path, required=True)
    return ap


def main(argv=None, *, runner=None, connect=None, env=None) -> int:
    a = parser().parse_args(argv)
    env = os.environ if env is None else env
    if a.command == "serve":
        serve(a.server_root, a.state_dir, a.port, env)
        return 0
    token, serial, ok = None, getattr(a, "serial", None), True
    if a.command in {"preflight", "install", "reverse", "open", "teardown"}:
        adb = StageCAdb(serial, port=getattr(a, "port", None), runner=runner, adb=a.adb)
        try:
            if a.command == "preflight":
                payload = {"device": device_facts(adb, a.s1_apk),
                           "s1_private_snapshot": private_snapshot(adb)}
            elif a.command == "install":
                payload = install_demo(adb, a.apk, a.apk_sha256, a.s1_apk)
            elif a.command == "reverse":
                device_facts(adb, a.s1_apk)
                payload = reverse(adb, remove=a.remove)
            elif a.command == "open":
                facts = device_facts(adb, a.s1_apk)
                if facts["demo_apk_sha256"] is None:
                    raise ValueError("demo app is not installed")
                adb.run("shell", "am", "start", "-n", DEMO_ACTIVITY)
                payload = {"opened": DEMO_ACTIVITY, "demo_apk_sha256": facts["demo_apk_sha256"]}
            else:
                before = json.loads(a.before.read_text(encoding="utf-8"))
                mapping = reverse(adb, remove=True)
                facts = device_facts(adb, a.s1_apk)
                change = compare_snapshots(before["s1_private_snapshot"], private_snapshot(adb))
                ok = (facts["s1_apk_sha256"] == before["device"]["s1_apk_sha256"]
                      and not (change["changed"] or change["added"] or change["removed"]))
                payload = {"reverse": mapping, "device": facts, "s1_private_store": change,
                           "left_on_phone": "demo app and its own data (removal is the owner's decision)"}
        except (ValueError, RuntimeError) as exc:
            payload, ok = {"error": str(exc)}, False
        payload = {"schema": f"nova508.demo.stage_c_{a.command}/v1", "ok": ok, **payload,
                   "adb_commands": dict(sorted(adb.sent.items())), "refused": adb.refused}
    else:
        client = Loopback(a.port, connect=connect)
        try:
            if a.command == "check":
                payload = collect(client, a.state_dir)
                payload["problems"] = expectations(payload, events=a.expect_events,
                                                   reports=a.expect_reports)
                ok = not payload["problems"]
            elif a.command == "replay":
                token = env.get(TOKEN_ENV)
                payload = replay(client, a.event_id, token)
                ok = payload["ok"]
            else:
                payload = consumer_check(a.server_root, fetch_event(client, a.event_id))
                ok = payload["ok"]
        except (ValueError, RuntimeError, OSError) as exc:
            payload, ok = {"schema": f"nova508.demo.stage_c_{a.command}/v1",
                           "error": f"{type(exc).__name__}: {exc}"}, False
        payload["ok"] = ok
    digest = write_evidence(a.out, payload, serial=serial, token=token)
    summary = {k: v for k, v in payload.items() if k not in {"s1_private_snapshot", "items"}}
    print(json.dumps(redact({"evidence_sha256": digest, **summary},
                            {token or "": "<token>", serial or "": "<serial>"}),
                     ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

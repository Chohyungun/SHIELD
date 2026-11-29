"""데모 단계 C 호스트 도구 — 가짜 adb · 가짜 HTTP 로만 시험한다(실제 기기 · 네트워크 0)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from mobile.tools import demo_stage_c as stage

SERIAL = "R5STAGEC0001"
S1_PATH = "/data/app/~~aa==/org.nova508.ondevice-bb==/base.apk"
DEMO_PATH = "/data/app/~~cc==/org.nova508.ondevice.demo-dd==/base.apk"
TOKEN = "stage-c-test-token-0123456789"
EVENT = "9e79b128-7faa-5416-bcfb-17c764cd979e"


@pytest.fixture(autouse=True)
def no_real_processes(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("real subprocess call in a stage C test")
    monkeypatch.setattr(subprocess, "run", refuse)


@pytest.fixture
def apks(tmp_path, monkeypatch):
    s1, demo = tmp_path / "s1.apk", tmp_path / "app-demo.apk"
    s1.write_bytes(b"frozen-s1-apk")
    demo.write_bytes(b"demo-apk-bytes")
    monkeypatch.setattr(stage, "S1_APK_SHA16", stage.sha256_file(s1)[:16])
    return SimpleNamespace(s1=s1, demo=demo, s1_sha=stage.sha256_file(s1),
                           demo_sha=stage.sha256_file(demo))


class FakePhone:
    """명령을 기록하고 실기기처럼 답한다. 설치는 데모 APK 의 해시만 바꾼다."""

    def __init__(self, apks, *, demo=None, locked=False, qemu="0"):
        self.calls, self.reverse = [], set()
        self.hashes = {S1_PATH: apks.s1_sha}
        if demo:
            self.hashes[DEMO_PATH] = demo
        self.apks, self.locked, self.qemu = apks, locked, qemu
        self.private = {"./files/a.json": "1" * 64, "./databases/event_queue.db": "2" * 64}
        self.install_changes_s1 = False

    def __call__(self, cmd, **kwargs):
        assert cmd[:3] == ["adb", "-s", SERIAL] and kwargs["capture_output"] and kwargs["text"]
        a = tuple(cmd[3:])
        self.calls.append(a)
        out, code = "", 0
        if a[:2] == ("shell", "getprop"):
            out = {"ro.kernel.qemu": self.qemu, "ro.product.model": "SM-TEST"}.get(a[2], "x")
        elif a == ("shell", "dumpsys", "window"):
            out = f"isKeyguardShowing={'true' if self.locked else 'false'}"
        elif a == ("shell", "dumpsys", "power"):
            out = "mWakefulness=Awake"
        elif a[:3] == ("shell", "pm", "path"):
            path = S1_PATH if a[3] == stage.S1_PKG else DEMO_PATH
            out, code = (f"package:{path}", 0) if path in self.hashes else ("", 1)
        elif a[:2] == ("shell", "sha256sum"):
            out = f"{self.hashes[a[2]]}  {a[2]}"
        elif a[0] == "install":
            self.hashes[DEMO_PATH] = stage.sha256_file(Path(a[1]))
            if self.install_changes_s1:
                self.hashes[S1_PATH] = "f" * 64
        elif a == ("reverse", "--list"):
            out = "".join(f"UsbFfs tcp:{p} tcp:{p}\n" for p in sorted(self.reverse))
        elif a[0] == "reverse" and a[1] == "--remove":
            self.reverse.discard(int(a[2][4:]))
        elif a[0] == "reverse":
            self.reverse.add(int(a[1][4:]))
        elif a == stage.SNAPSHOT:
            out = "".join(f"{h}  {n}\n" for n, h in self.private.items())
        elif a[:3] == ("shell", "am", "start"):
            out = "Starting"
        else:
            raise AssertionError(f"unexpected device command {a[:3]}")
        return SimpleNamespace(returncode=code, stdout=out, stderr="")

    def writes(self):
        return [c for c in self.calls if c[0] in {"install", "push"} or c[:2] == ("shell", "am")
                or (c[0] == "reverse" and c[1] != "--list")]


def run(argv, phone=None, connect=None, env=None):
    return stage.main(argv, runner=phone, connect=connect, env=env or {})


def phone_args(apks, out):
    return ["--serial", SERIAL, "--s1-apk", str(apks.s1), "--out", str(out)]


@pytest.mark.parametrize("command", [
    ("uninstall", stage.DEMO_PKG), ("uninstall", stage.S1_PKG),
    ("shell", "pm", "clear", stage.S1_PKG), ("shell", "pm", "clear", stage.DEMO_PKG),
    ("shell", "settings", "put", "global", "x", "1"), ("shell", "rm", "-rf", "/sdcard/x"),
    ("install", "-r", "x.apk"), ("install", "other.apk"), ("push", "x", "/sdcard/x"),
    ("shell", "pm", "path", "com.android.settings"), ("shell", "sha256sum", "/sdcard/x"),
    ("reverse", "tcp:9999", "tcp:9999"), ("reverse", "--remove-all"),
    ("reverse", "tcp:18080", "tcp:80"), ("forward", "tcp:18080", "tcp:18080"),
    ("shell", "am", "start", "-n", f"{stage.S1_PKG}/.MainActivity"),
    ("shell", "am", "force-stop", stage.S1_PKG), ("shell", "input", "text", "secret"),
    ("shell", "run-as", stage.S1_PKG, "sh", "-c", "'rm -rf files'"),
    ("shell", "run-as", stage.DEMO_PKG, "sh", "-c", "'cat databases/demo_delivery.db'"),
    ("logcat", "-d"), ("reboot",), ("root",),
])
def test_commands_outside_the_allowlist_are_refused_without_reaching_the_phone(apks, command):
    phone = FakePhone(apks)
    adb = stage.StageCAdb(SERIAL, port=18080, runner=phone)
    with pytest.raises(ValueError, match="allowlist"):
        adb.run(*command)
    assert phone.calls == [] and not adb.sent
    assert adb.refused[0]["reason"] == "not in stage C command allowlist"
    assert all(str(part) not in json.dumps(adb.refused) for part in command[1:] if len(part) > 4)


@pytest.mark.parametrize("serial", ["emulator-5554", "", None, "bad serial"])
def test_emulator_or_missing_serial_is_refused(apks, serial):
    phone = FakePhone(apks)
    with pytest.raises(ValueError, match="physical device"):
        stage.StageCAdb(serial, runner=phone).run("shell", "getprop", "ro.kernel.qemu")
    assert phone.calls == []


def test_install_needs_the_exact_local_apk(apks, tmp_path):
    adb = stage.StageCAdb(SERIAL, runner=FakePhone(apks))
    with pytest.raises(ValueError, match="differs"):
        adb.allow_install(apks.demo, "0" * 64)
    with pytest.raises(ValueError, match="required"):
        adb.allow_install(apks.demo, apks.demo_sha[:16])
    adb.allow_install(apks.demo, apks.demo_sha)
    assert adb.classify(("install", str(apks.demo))) == "install_demo_apk"
    assert adb.classify(("install", "-r", str(apks.demo))) is None
    assert adb.classify(("install", str(apks.s1))) is None


def test_preflight_records_device_and_snapshot_without_device_writes(apks, tmp_path, capsys):
    phone, out = FakePhone(apks), tmp_path / "preflight.json"
    assert run(["preflight", *phone_args(apks, out)], phone) == 0
    doc = json.loads(out.read_text())
    assert doc["ok"] and doc["device"]["s1_apk_sha256"] == apks.s1_sha
    assert doc["device"]["demo_apk_sha256"] is None and len(doc["s1_private_snapshot"]) == 2
    assert phone.writes() == [] and doc["refused"] == []
    assert SERIAL not in out.read_text() and SERIAL not in capsys.readouterr().out


@pytest.mark.parametrize("kw,reason", [({"locked": True}, "locked"), ({"qemu": "1"}, "emulator")])
def test_failed_precondition_stops_before_any_device_write(apks, tmp_path, kw, reason):
    for i, command in enumerate((["install", "--apk", str(apks.demo), "--apk-sha256", apks.demo_sha],
                                 ["reverse", "--port", "18080"], ["open"])):
        phone, out = FakePhone(apks, **kw), tmp_path / f"{i}.json"
        assert run([*command, *phone_args(apks, out)], phone) == 1
        assert reason in json.loads(out.read_text())["error"] and phone.writes() == []


def test_changed_s1_apk_stops_before_any_device_write(apks, tmp_path):
    phone = FakePhone(apks)
    phone.hashes[S1_PATH] = "e" * 64
    out = tmp_path / "install.json"
    assert run(["install", "--apk", str(apks.demo), "--apk-sha256", apks.demo_sha,
                *phone_args(apks, out)], phone) == 1
    assert "S1 APK differs" in json.loads(out.read_text())["error"] and phone.writes() == []


def test_install_only_when_absent_and_never_replaces(apks, tmp_path):
    argv = ["install", "--apk", str(apks.demo), "--apk-sha256", apks.demo_sha]
    phone = FakePhone(apks)
    assert run([*argv, *phone_args(apks, tmp_path / "a.json")], phone) == 0
    assert phone.writes() == [("install", str(apks.demo))]
    assert json.loads((tmp_path / "a.json").read_text())["action"] == "installed"

    same = FakePhone(apks, demo=apks.demo_sha)
    assert run([*argv, *phone_args(apks, tmp_path / "b.json")], same) == 0
    assert same.writes() == []
    assert json.loads((tmp_path / "b.json").read_text())["action"] == "already_installed"

    other = FakePhone(apks, demo="a" * 64)
    assert run([*argv, *phone_args(apks, tmp_path / "c.json")], other) == 1
    assert other.writes() == [] and "not replaced" in (tmp_path / "c.json").read_text()

    wrong = FakePhone(apks)
    assert run(["install", "--apk", str(apks.demo), "--apk-sha256", "0" * 64,
                *phone_args(apks, tmp_path / "d.json")], wrong) == 1
    assert wrong.writes() == []


def test_install_reports_a_changed_s1_apk(apks, tmp_path):
    phone = FakePhone(apks)
    phone.install_changes_s1 = True
    out = tmp_path / "install.json"
    assert run(["install", "--apk", str(apks.demo), "--apk-sha256", apks.demo_sha,
                *phone_args(apks, out)], phone) == 1
    assert "S1 APK changed" in json.loads(out.read_text())["error"]


def test_reverse_is_added_checked_and_removed_for_one_port(apks, tmp_path):
    phone = FakePhone(apks)
    assert run(["reverse", "--port", "18080", *phone_args(apks, tmp_path / "a.json")], phone) == 0
    assert phone.reverse == {18080} and json.loads((tmp_path / "a.json").read_text())["mapped"]
    assert run(["reverse", "--port", "18080", "--remove",
                *phone_args(apks, tmp_path / "b.json")], phone) == 0
    assert phone.reverse == set()
    with pytest.raises(SystemExit):
        run(["reverse", "--port", "80", *phone_args(apks, tmp_path / "c.json")], phone)


def test_open_starts_only_the_demo_activity(apks, tmp_path):
    missing = FakePhone(apks)
    assert run(["open", *phone_args(apks, tmp_path / "a.json")], missing) == 1
    assert missing.writes() == []
    phone = FakePhone(apks, demo=apks.demo_sha)
    assert run(["open", *phone_args(apks, tmp_path / "b.json")], phone) == 0
    assert phone.writes() == [("shell", "am", "start", "-n", stage.DEMO_ACTIVITY)]


def test_teardown_removes_mapping_and_compares_s1_private_store(apks, tmp_path):
    phone = FakePhone(apks, demo=apks.demo_sha)
    before = tmp_path / "preflight.json"
    assert run(["preflight", *phone_args(apks, before)], phone) == 0
    phone.reverse.add(18080)
    out = tmp_path / "teardown.json"
    argv = ["teardown", "--port", "18080", "--before", str(before)]
    assert run([*argv, *phone_args(apks, out)], phone) == 0
    doc = json.loads(out.read_text())
    assert phone.reverse == set() and doc["s1_private_store"]["changed"] == 0
    assert doc["device"]["demo_apk_sha256"] == apks.demo_sha and "owner" in doc["left_on_phone"]
    assert not any(c[0] == "uninstall" or "clear" in c for c in phone.calls)

    phone.private["./files/a.json"] = "9" * 64
    phone.private["./files/new.json"] = "8" * 64
    changed = tmp_path / "teardown2.json"
    assert run([*argv, *phone_args(apks, changed)], phone) == 1
    assert json.loads(changed.read_text())["s1_private_store"] == {
        "files_before": 2, "files_after": 3, "changed": 1, "added": 1, "removed": 0}


class FakeServer:
    """수집 API 의 응답 모양만 흉내 낸다. 요청은 전부 기록한다."""

    def __init__(self, events=1, reports=True, origin="synthetic"):
        self.requests, self.reports, self.origin = [], reports, origin
        self.attempts = dict.fromkeys([EVENT, "second-event"][:events], 1)
        self.duplicate_status = (200, "duplicate")

    def connect(self):
        server = self

        class Connection:
            def request(self, method, path, body=None, headers=None):
                server.requests.append((method, path, body, dict(headers or {})))
                self.answer = server.answer(method, path, body)

            def getresponse(self):
                status, payload = self.answer
                raw = json.dumps(payload).encode()
                return SimpleNamespace(status=status, read=lambda n: raw[:n])

            def close(self):
                pass
        return Connection()

    def found(self, event_id):
        return {"event": {"event_id": event_id, "schema_version": "nova508.inspection_event.v0.2",
                          "data_origin": self.origin, "detections": [{}, {}],
                          "model": {"model_id": "demo-tiny-standin", "model_version": "random-init"}},
                "server": {"server_seq": 1, "body_sha256": "ab" * 32, "attempt_count": self.attempts[event_id],
                           "received_at": "t0", "last_received_at": "t1", "conflict_count": 0,
                           "first_delivery": {"attempt": 1, "mode": "post_landing_sync", "sent_at": "t"}}}

    def answer(self, method, path, body):
        if path == "/healthz":
            return 200, {"status": "ok", "schema_version": "nova508.inspection_event.v0.2"}
        if path.startswith("/api/v1/events?"):
            return 200, {"items": [{"event_id": e} for e in self.attempts], "next_cursor": None}
        if method == "POST" and path == "/api/v1/events":
            event_id = json.loads(body)["event_id"]
            if self.duplicate_status[1] == "duplicate":
                self.attempts[event_id] += 1
            return self.duplicate_status[0], {"status": self.duplicate_status[1], "event_id": event_id,
                                              "body_sha256": "ab" * 32}
        event_id = path.split("/")[4]
        if event_id not in self.attempts:
            return 404, {"status": "not_found"}
        if path.endswith("/report"):
            return (200, {"report_id": 1, "status": "draft", "head_revision": 1,
                          "last_error": None}) if self.reports else (404, {"status": "not_found"})
        return 200, self.found(event_id)


def state_dir(tmp_path, mode="dry_run", lines=1):
    state = tmp_path / "state"
    (state / "notify").mkdir(parents=True)
    (state / stage.MARK).write_text(json.dumps({"notify_mode": mode}))
    (state / "notify" / "dryrun.jsonl").write_text("{}\n" * lines)
    return state


def test_check_counts_events_reports_and_dry_run_state(tmp_path):
    server, out = FakeServer(), tmp_path / "check.json"
    argv = ["check", "--port", "18080", "--state-dir", str(state_dir(tmp_path)),
            "--expect-events", "1", "--expect-reports", "1", "--out", str(out)]
    assert run(argv, connect=server.connect) == 0
    doc = json.loads(out.read_text())
    assert (doc["events"], doc["reports"], doc["problems"]) == (1, 1, [])
    assert doc["items"][0]["event_id"] == EVENT and doc["items"][0]["detections"] == 2
    assert doc["items"][0]["delivery_mode"] == "post_landing_sync"
    assert doc["state"] == {"checked": True, "notify_mode": "dry_run", "dryrun_log_lines": 1}
    assert all(m == "GET" and "Authorization" not in h for m, _, _, h in server.requests)


@pytest.mark.parametrize("server,extra,problem", [
    (FakeServer(events=2), [], "events 2 != 1"),
    (FakeServer(reports=False), [], "reports 0 != 1"),
    (FakeServer(origin="real"), [], "non-synthetic"),
])
def test_check_fails_on_unexpected_counts_or_origin(tmp_path, server, extra, problem):
    out = tmp_path / "check.json"
    assert run(["check", "--port", "18080", "--expect-events", "1", "--expect-reports", "1",
                "--out", str(out), *extra], connect=server.connect) == 1
    assert any(problem in p for p in json.loads(out.read_text())["problems"])


def test_check_refuses_a_state_dir_that_is_not_dry_run_or_not_ours(tmp_path):
    out = tmp_path / "a.json"
    live = state_dir(tmp_path, mode="live")
    assert run(["check", "--port", "18080", "--state-dir", str(live), "--out", str(out)],
               connect=FakeServer().connect) == 1
    assert "not dry-run" in out.read_text()
    (live / stage.MARK).unlink()
    assert run(["check", "--port", "18080", "--state-dir", str(live),
                "--out", str(tmp_path / "b.json")], connect=FakeServer().connect) == 1


def test_replay_expects_duplicate_and_keeps_the_token_out_of_evidence(tmp_path, capsys):
    server, out = FakeServer(), tmp_path / "replay.json"
    argv = ["replay", "--port", "18080", "--event-id", EVENT, "--out", str(out)]
    assert run(argv, connect=server.connect, env={stage.TOKEN_ENV: TOKEN}) == 0
    doc = json.loads(out.read_text())
    assert doc["ok"] and doc["attempt_count"] == [1, 2] and doc["events"] == [1, 1]
    posts = [r for r in server.requests if r[0] == "POST"]
    assert len(posts) == 1 and posts[0][3]["Authorization"] == "Bearer " + TOKEN
    assert json.loads(posts[0][2])["delivery"]["mode"] == "post_landing_sync"
    assert TOKEN not in out.read_text() and TOKEN not in capsys.readouterr().out

    created = FakeServer()
    created.duplicate_status = (201, "created")
    assert run(["replay", "--port", "18080", "--event-id", EVENT, "--out", str(tmp_path / "b.json")],
               connect=created.connect, env={stage.TOKEN_ENV: TOKEN}) == 1


@pytest.mark.parametrize("env", [{}, {stage.TOKEN_ENV: "short"}])
def test_replay_without_a_token_sends_nothing(tmp_path, env):
    server = FakeServer()
    assert run(["replay", "--port", "18080", "--event-id", EVENT, "--out", str(tmp_path / "r.json")],
               connect=server.connect, env=env) == 1
    assert server.requests == []


@pytest.mark.parametrize("path", ["http://example.com/api", "//example.com/api", "api/v1/events",
                                  "/api/v1/events/../x y", "/a\r\nHost: example.com"])
def test_loopback_client_has_no_host_parameter_and_refuses_odd_paths(path):
    server = FakeServer()
    client = stage.Loopback(18080, connect=server.connect)
    with pytest.raises(ValueError, match="refused"):
        client.request("GET", path)
    with pytest.raises(ValueError, match="refused"):
        client.request("DELETE", "/api/v1/events")
    assert server.requests == [] and stage.HOST == "127.0.0.1"
    with pytest.raises(TypeError):
        stage.Loopback(18080, host="example.com")


def test_default_connection_targets_only_loopback(monkeypatch):
    seen = []
    monkeypatch.setattr(stage.http.client, "HTTPConnection",
                        lambda host, port, timeout: seen.append((host, port)) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        stage.Loopback(18080).request("GET", "/healthz")
    assert seen == [("127.0.0.1", 18080)]


def test_evidence_is_new_file_only_and_redacted(tmp_path):
    out = tmp_path / "e.json"
    payload = {"note": f"{SERIAL} at {Path.home()}/x with {TOKEN}", "list": [TOKEN]}
    digest = stage.write_evidence(out, payload, serial=SERIAL, token=TOKEN)
    text = out.read_text()
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest()
    assert SERIAL not in text and TOKEN not in text and str(Path.home()) not in text
    assert "<serial> at ~/x with <token>" in text
    with pytest.raises(FileExistsError):
        stage.write_evidence(out, payload)


def server_root(tmp_path, *extra):
    root = tmp_path / "server_copy"
    (root / "server").mkdir(parents=True, exist_ok=True)
    (root / "server" / "app.py").write_text("")
    for name in extra:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    return root


def test_serve_settings_accept_a_clean_copy_and_a_new_or_own_state_dir(tmp_path):
    root, state = server_root(tmp_path), tmp_path / "state"
    assert stage.serve_settings(root, state, {stage.TOKEN_ENV: TOKEN}) == (
        root.resolve(), state.resolve(), TOKEN)
    state.mkdir()
    (state / stage.MARK).write_text("{}")
    (state / "nova508.sqlite3").write_text("")
    assert stage.serve_settings(root, state, {stage.TOKEN_ENV: TOKEN})[1] == state.resolve()


@pytest.mark.parametrize("case", ["short_token", "no_token", "webhook", "live_mode", "env_local",
                                  "local_yaml", "foreign_state", "state_in_code", "not_server"])
def test_serve_settings_refuse_anything_but_a_clean_dry_run_setup(tmp_path, case):
    env = {stage.TOKEN_ENV: TOKEN}
    root, state = server_root(tmp_path), tmp_path / "state"
    if case == "short_token":
        env[stage.TOKEN_ENV] = "0123456789abcde"
    elif case == "no_token":
        env = {}
    elif case == "webhook":
        env["NOVA508_DISCORD_WEBHOOK_URL"] = "https://example.invalid/hook"
    elif case == "live_mode":
        env["NOVA508_NOTIFY_MODE"] = "live"
    elif case == "env_local":
        root = server_root(tmp_path, ".env.local")
    elif case == "local_yaml":
        root = server_root(tmp_path, "configs/local/server.yaml")
    elif case == "foreign_state":
        state.mkdir()
        (state / "other.sqlite3").write_text("")
    elif case == "state_in_code":
        state = root / ".scratch" / "server"
    else:
        (root / "server" / "app.py").unlink()
    with pytest.raises(ValueError):
        stage.serve_settings(root, state, env)


def test_tool_source_has_no_destructive_device_commands():
    source = Path(stage.__file__).read_text(encoding="utf-8")
    code = source.split('"""', 2)[2]
    for word in ("uninstall", '"clear"', '"rm"', '"settings"', '"-r"', '"push"', "force-stop",
                 '"input"', "0.0.0.0"):
        assert word not in code.replace('known = {"install", "uninstall", "reboot", "root", '
                                        '"logcat", "shell", "reverse", "push"}', "")

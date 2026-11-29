"""데모 단계 E 호스트 도구 — 가짜 adb 로만 시험한다(실제 기기 · 네트워크 0)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from mobile.tools import demo_stage_c as stage_c
from mobile.tools import demo_stage_e as stage

SERIAL = "R5STAGEE0001"
S1_PATH = "/data/app/~~aa==/org.nova508.ondevice-bb==/base.apk"
DEMO_PATH = "/data/app/~~cc==/org.nova508.ondevice.demo-dd==/base.apk"
SESSION = "20261128-101500-0a1b2c3d"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(autouse=True)
def no_real_processes(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("real subprocess call in a stage E test")
    monkeypatch.setattr(subprocess, "run", refuse)


@pytest.fixture
def apks(tmp_path, monkeypatch):
    s1, old, new = tmp_path / "s1.apk", tmp_path / "old-demo.apk", tmp_path / "app-demo.apk"
    s1.write_bytes(b"frozen-s1-apk")
    old.write_bytes(b"old-demo-apk")
    new.write_bytes(b"new-demo-apk")
    monkeypatch.setattr(stage_c, "S1_APK_SHA16", stage_c.sha256_file(s1)[:16])
    return SimpleNamespace(s1=s1, new=new, s1_sha=stage_c.sha256_file(s1),
                           old_sha=stage_c.sha256_file(old), new_sha=stage_c.sha256_file(new))


@pytest.fixture
def model(tmp_path):
    """시험용 더미 바이트. 실제 가중치를 쓰지 않는다."""
    folder = tmp_path / "publication"
    folder.mkdir()
    weights = folder / "m_fp16.tflite"
    weights.write_bytes(b"dummy-weights")
    sidecar = folder / "m_fp16.json"
    sidecar.write_text(json.dumps({
        "sidecar_version": 2, "artifact_file": weights.name, "artifact_sha256": sha(b"dummy-weights"),
        "class_map_version": "e01-scratch-nc1-v1", "model_id": "unit-test-fp16",
        "model_version": "0.0.0-unit-test", "precision": "fp16"}))
    return SimpleNamespace(weights=weights, sidecar=sidecar,
                           remote_weights=f"{stage.FLIGHT}/m_fp16.tflite", remote_sidecar=f"{stage.FLIGHT}/m_fp16.json")


class FakePhone:
    """명령을 기록하고 실기기처럼 답한다. files 는 원격 경로 → 바이트, dirs 는 원격 폴더 집합."""

    def __init__(self, apks, *, demo=None, locked=False, qemu="0"):
        self.calls = []
        self.hashes = {S1_PATH: apks.s1_sha}
        if demo:
            self.hashes[DEMO_PATH] = demo
        self.locked, self.qemu = locked, qemu
        self.dirs = {stage.FILES, stage.MODELS, stage.SESSIONS}
        self.files: dict[str, bytes] = {}
        self.install_exit, self.install_lands_after = 0, 0
        self.install_changes_s1 = False
        self.pending_install = None
        self.push_corrupts = False

    def listing(self, path):
        names = {p[len(path) + 1:].split("/")[0] for p in list(self.files) + list(self.dirs)
                 if p.startswith(path + "/")}
        return sorted(names)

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
            if self.pending_install and a[3] == stage_c.DEMO_PKG:
                self.pending_install[0] -= 1
                if self.pending_install[0] <= 0:
                    self.hashes[DEMO_PATH], self.pending_install = self.pending_install[1], None
            path = S1_PATH if a[3] == stage_c.S1_PKG else DEMO_PATH
            out, code = (f"package:{path}", 0) if path in self.hashes else ("", 1)
        elif a[:2] == ("shell", "sha256sum"):
            if a[2] in self.hashes:
                out = f"{self.hashes[a[2]]}  {a[2]}"
            elif a[2] in self.files:
                out = f"{sha(self.files[a[2]])}  {a[2]}"
            else:
                code = 1
        elif a[0] == "install":
            new = stage_c.sha256_file(Path(a[-1]))
            if self.install_lands_after:
                self.pending_install = [self.install_lands_after, new]
            elif self.install_exit == 0:
                self.hashes[DEMO_PATH] = new
            if self.install_changes_s1:
                self.hashes[S1_PATH] = "f" * 64
            code = self.install_exit
        elif a[:3] == ("shell", "ls", "-1A"):
            if a[3] in self.dirs:
                out = "".join(n + "\n" for n in self.listing(a[3]))
            else:
                code = 1
        elif a[:2] == ("shell", "mkdir"):
            self.dirs.add(a[2])
        elif a[0] == "push":
            data = Path(a[1]).read_bytes()
            self.files[a[2]] = data + b"!" if self.push_corrupts else data
        elif a[:3] == ("shell", "rm", "-f"):
            self.files.pop(a[3], None)
        elif a[:2] == ("shell", "cat"):
            out, code = (self.files[a[2]].decode(), 0) if a[2] in self.files else ("", 1)
        elif a[0] == "pull":
            for remote, data in self.files.items():
                if remote.startswith(a[1] + "/"):
                    target = Path(a[2]) / remote[len(a[1]) + 1:]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
        else:
            raise AssertionError(f"unexpected command reached the fake phone: {a}")
        return SimpleNamespace(returncode=code, stdout=out, stderr="")

    def writes(self):
        return [c for c in self.calls if c[0] in {"install", "push", "pull"}
                or c[:2] in {("shell", "mkdir"), ("shell", "rm")}]


def adb_for(phone):
    return stage.StageEAdb(SERIAL, runner=phone)


# ---- 명령 통로 -----------------------------------------------------------------

@pytest.mark.parametrize("command", [
    ("uninstall", stage_c.DEMO_PKG),
    ("shell", "pm", "clear", stage_c.DEMO_PKG),
    ("shell", "pm", "grant", stage_c.DEMO_PKG, "android.permission.CAMERA"),
    ("shell", "settings", "put", "system", "screen_off_timeout", "600000"),
    ("shell", "rm", "-rf", stage.FLIGHT),
    ("shell", "rm", "-f", f"{stage.FLIGHT}/m_fp16.tflite"),
    ("shell", "rm", "-f", f"{stage.SESSIONS}/{SESSION}/frames.jsonl"),
    ("shell", "sh", "-c", "ls"),
    ("shell", "mkdir", "-p", stage.FLIGHT),
    ("shell", "mkdir", f"{stage.MODELS}/other"),
    ("shell", "ls", "-1A", "/sdcard/DCIM"),
    ("shell", "cat", f"{stage.SESSIONS}/{SESSION}/frames.jsonl"),
    ("push", "/etc/hosts", f"{stage.FLIGHT}/m_fp16.tflite"),
    ("pull", "/sdcard/DCIM", "/tmp/x"),
    ("install", "-r", "/tmp/other.apk"),
    ("install", "-r", "-d", "/tmp/other.apk"),
    ("reboot",),
])
def test_commands_outside_the_allowlist_never_reach_the_phone(apks, command):
    phone = FakePhone(apks)
    adb = adb_for(phone)
    with pytest.raises(ValueError, match="stage E"):
        adb.run(*command)
    assert phone.calls == []
    # 거부 기록에는 명령 종류만 남긴다(인수 · 경로 0).
    assert adb.refused == [{"command": command[0], "reason": "not in stage E command allowlist"}]


def test_emulator_serial_is_refused(apks):
    phone = FakePhone(apks)
    with pytest.raises(ValueError, match="emulator"):
        stage.StageEAdb("emulator-5554", runner=phone).run("shell", "ls", "-1A", stage.FLIGHT)
    assert phone.calls == []


# ---- 갱신 설치 ------------------------------------------------------------------

def test_fresh_install_same_version_and_update_keep_data_and_s1(apks):
    fresh = FakePhone(apks)
    assert stage.install_update(adb_for(fresh), apks.new, apks.new_sha, apks.s1)["action"] == "installed"
    assert ("install", str(apks.new)) in fresh.calls

    same = FakePhone(apks, demo=apks.new_sha)
    assert stage.install_update(adb_for(same), apks.new, apks.new_sha, apks.s1)["action"] == "already_installed"
    assert same.writes() == []

    old = FakePhone(apks, demo=apks.old_sha)
    result = stage.install_update(adb_for(old), apks.new, apks.new_sha, apks.s1)
    assert result["action"] == "updated" and result["previous_demo_apk_sha256"] == apks.old_sha
    assert result["demo_apk_sha256"] == apks.new_sha and result["s1_apk_sha256"] == apks.s1_sha
    # 자료를 유지하는 교체만 쓴다. 지우고 다시 깔지 않는다.
    assert old.writes() == [("install", "-r", str(apks.new))]


def test_install_refuses_wrong_local_apk_locked_phone_and_s1_change(apks):
    phone = FakePhone(apks, demo=apks.old_sha)
    with pytest.raises(ValueError):
        stage.install_update(adb_for(phone), apks.new, "0" * 64, apks.s1)
    locked = FakePhone(apks, demo=apks.old_sha, locked=True)
    with pytest.raises(ValueError, match="locked"):
        stage.install_update(adb_for(locked), apks.new, apks.new_sha, apks.s1)
    assert phone.writes() == [] and locked.writes() == []
    changed = FakePhone(apks, demo=apks.old_sha)
    changed.install_changes_s1 = True
    with pytest.raises(RuntimeError, match="S1"):
        stage.install_update(adb_for(changed), apks.new, apks.new_sha, apks.s1)


def test_install_that_reports_failure_but_lands_late_is_checked_again(apks):
    """이 폰은 설치 실패를 보고한 뒤 몇 초 뒤에 설치가 끝나 있던 적이 있다 — 지우지 않고 다시 확인한다."""
    phone = FakePhone(apks, demo=apks.old_sha)
    phone.install_exit, phone.install_lands_after = 1, 3
    waits = []
    result = stage.install_update(adb_for(phone), apks.new, apks.new_sha, apks.s1, sleep=waits.append)
    assert result["action"] == "updated" and result["install_exit"] == 1 and waits
    never = FakePhone(apks, demo=apks.old_sha)
    never.install_exit = 1
    with pytest.raises(RuntimeError, match="expected sha256"):
        stage.install_update(adb_for(never), apks.new, apks.new_sha, apks.s1, sleep=lambda _: None)
    assert [c for c in never.calls if c[0] == "uninstall"] == []


# ---- 모델 넣기 ------------------------------------------------------------------

def test_local_model_pair_is_validated_before_any_device_command(apks, model):
    phone = FakePhone(apks, demo=apks.new_sha)
    doc = json.loads(model.sidecar.read_text())
    for edit in ({"artifact_sha256": "0" * 64}, {"artifact_file": "other.tflite"},
                 {"class_map_version": "synth-cmap-0"}, {"sidecar_version": 1}):
        model.sidecar.write_text(json.dumps({**doc, **edit}))
        with pytest.raises(ValueError):
            stage.push_model(adb_for(phone), model.weights, apks.s1)
    model.sidecar.unlink()
    with pytest.raises(ValueError):
        stage.push_model(adb_for(phone), model.weights, apks.s1)
    assert phone.calls == []


def test_push_creates_the_folder_verifies_bytes_and_is_idempotent(apks, model):
    phone = FakePhone(apks, demo=apks.new_sha)
    first = stage.push_model(adb_for(phone), model.weights, apks.s1)
    assert first["pushed"] == ["m_fp16.json", "m_fp16.tflite"] and first["reused"] == []
    assert first["files"]["m_fp16.tflite"] == sha(b"dummy-weights")
    assert phone.files[model.remote_weights] == b"dummy-weights"
    assert ("shell", "mkdir", stage.FLIGHT) in phone.calls
    before = len(phone.writes())
    again = stage.push_model(adb_for(phone), model.weights, apks.s1)
    assert again["pushed"] == [] and again["reused"] == ["m_fp16.json", "m_fp16.tflite"]
    assert len(phone.writes()) == before


def test_push_refuses_foreign_content_and_missing_app_state(apks, model):
    stranger = FakePhone(apks, demo=apks.new_sha)
    stranger.dirs.add(stage.FLIGHT)
    stranger.files[f"{stage.FLIGHT}/someone_else.tflite"] = b"x"
    with pytest.raises(ValueError, match="unexpected"):
        stage.push_model(adb_for(stranger), model.weights, apks.s1)
    different = FakePhone(apks, demo=apks.new_sha)
    different.dirs.add(stage.FLIGHT)
    different.files[model.remote_weights] = b"other-bytes"
    with pytest.raises(ValueError, match="different"):
        stage.push_model(adb_for(different), model.weights, apks.s1)
    assert different.files[model.remote_weights] == b"other-bytes"
    no_app = FakePhone(apks)
    with pytest.raises(ValueError, match="demo app"):
        stage.push_model(adb_for(no_app), model.weights, apks.s1)
    no_folder = FakePhone(apks, demo=apks.new_sha)
    no_folder.dirs.discard(stage.MODELS)
    with pytest.raises(ValueError, match="models folder"):
        stage.push_model(adb_for(no_folder), model.weights, apks.s1)
    for phone in (stranger, different, no_app, no_folder):
        assert phone.writes() == []


def test_push_that_lands_with_wrong_bytes_is_an_error(apks, model):
    phone = FakePhone(apks, demo=apks.new_sha)
    phone.push_corrupts = True
    with pytest.raises(RuntimeError, match="sha256"):
        stage.push_model(adb_for(phone), model.weights, apks.s1)
    # 방금 넣은 깨진 파일은 도구가 거둔다(다음 실행이 "다른 파일"로 막히지 않게).
    assert phone.files == {}


# ---- 정리 ----------------------------------------------------------------------

def test_cleanup_removes_only_what_the_journal_owns_and_verifies_zero(apks, model):
    phone = FakePhone(apks, demo=apks.new_sha)
    journal = stage.push_model(adb_for(phone), model.weights, apks.s1)
    result = stage.cleanup_model(adb_for(phone), journal)
    assert result == {"removed": ["m_fp16.json", "m_fp16.tflite"], "left": [], "verified_zero": True}
    assert stage.FLIGHT in phone.dirs  # 빈 폴더는 남긴다

    # 장부와 바이트가 다른 파일 · 장부에 없는 파일은 지우지 않고, 0 이 아니라고 보고한다.
    phone = FakePhone(apks, demo=apks.new_sha)
    journal = stage.push_model(adb_for(phone), model.weights, apks.s1)
    phone.files[model.remote_weights] = b"replaced-by-someone"
    phone.files[f"{stage.FLIGHT}/notes.txt"] = b"x"
    result = stage.cleanup_model(adb_for(phone), journal)
    assert result["removed"] == ["m_fp16.json"] and result["verified_zero"] is False
    assert result["left"] == ["m_fp16.tflite", "notes.txt"]
    assert phone.files[model.remote_weights] == b"replaced-by-someone"


def test_cleanup_rejects_a_malformed_journal(apks):
    phone = FakePhone(apks, demo=apks.new_sha)
    for journal in ({}, {"files": {"../x.tflite": "0" * 64}}, {"files": {"m.tflite": "nothex"}},
                    {"files": {"m.sh": "0" * 64}}):
        with pytest.raises(ValueError):
            stage.cleanup_model(adb_for(phone), journal)
    assert phone.calls == []


# ---- 세션 회수 ------------------------------------------------------------------

def session_on(phone, jpeg=b"\xff\xd8own-capture-frame"):
    base = f"{stage.SESSIONS}/{SESSION}"
    phone.dirs.update({base, base + "/frames"})
    phone.files[f"{stage.SESSIONS}/last_session.txt"] = SESSION.encode()
    phone.files[base + "/frames.jsonl"] = b'{"i":0,"n_det":1}\n{"i":1,"n_det":0}\n'
    phone.files[base + "/footer.json"] = json.dumps({"end_reason": "user_stop", "frames_processed": 2,
                                                     "events_queued": 1}).encode()
    phone.files[f"{base}/frames/{sha(jpeg)}.jpg"] = jpeg


def test_pull_copies_one_session_into_a_new_folder_under_the_approved_root(apks, tmp_path):
    phone = FakePhone(apks, demo=apks.new_sha)
    session_on(phone)
    root = tmp_path / "approved"
    root.mkdir()
    result = stage.pull_session(adb_for(phone), "last", root / "own" / SESSION, root)
    assert result["session"] == SESSION and result["frames_jpg"] == 1 and result["frame_name_mismatch"] == 0
    assert result["jsonl_lines"] == {"frames.jsonl": 2}
    assert result["footer"] == {"end_reason": "user_stop", "frames_processed": 2, "events_queued": 1}
    assert (root / "own" / SESSION / "frames.jsonl").is_file()
    # 폰의 세션 기록은 지우지 않는다.
    assert [c for c in phone.calls if c[:2] == ("shell", "rm")] == []


def test_pull_refuses_bad_names_existing_targets_and_unapproved_places(apks, tmp_path):
    phone = FakePhone(apks, demo=apks.new_sha)
    session_on(phone)
    root = tmp_path / "approved"
    root.mkdir()
    with pytest.raises(ValueError, match="session"):
        stage.pull_session(adb_for(phone), "../../DCIM", root / "a", root)
    (root / "exists").mkdir()
    with pytest.raises(ValueError, match="new folder"):
        stage.pull_session(adb_for(phone), SESSION, root / "exists", root)
    with pytest.raises(ValueError, match="approved"):
        stage.pull_session(adb_for(phone), SESSION, tmp_path / "elsewhere" / SESSION, root)
    with pytest.raises(ValueError, match="not found"):
        stage.pull_session(adb_for(phone), "20200101-000000-ffffffff", root / "b", root)
    assert [c for c in phone.calls if c[0] == "pull"] == []


def test_a_frame_whose_name_is_not_its_hash_is_counted(apks, tmp_path):
    phone = FakePhone(apks, demo=apks.new_sha)
    session_on(phone)
    phone.files[f"{stage.SESSIONS}/{SESSION}/frames/{'0' * 64}.jpg"] = b"not-matching"
    root = tmp_path / "approved"
    root.mkdir()
    result = stage.pull_session(adb_for(phone), SESSION, root / SESSION, root)
    assert result["frames_jpg"] == 2 and result["frame_name_mismatch"] == 1


# ---- 명령줄 · 증거 --------------------------------------------------------------

def test_cli_writes_evidence_without_serial_or_home_path(apks, model, tmp_path):
    phone = FakePhone(apks, demo=apks.new_sha)
    out = tmp_path / "evidence" / "01_push.json"
    code = stage.main(["push-model", "--serial", SERIAL, "--s1-apk", str(apks.s1),
                       "--model", str(model.weights), "--out", str(out)], runner=phone)
    assert code == 0
    text = out.read_text()
    doc = json.loads(text)
    assert doc["ok"] is True and doc["result"]["pushed"] == ["m_fp16.json", "m_fp16.tflite"]
    assert SERIAL not in text and str(Path.home()) not in text
    assert doc["refused_commands"] == []
    # 같은 증거 파일을 덮어쓰지 않는다.
    with pytest.raises(FileExistsError):
        stage.main(["status", "--serial", SERIAL, "--out", str(out)], runner=phone)
    # 장부(= 넣을 때의 증거)로 정리한다.
    done = tmp_path / "evidence" / "02_cleanup.json"
    assert stage.main(["cleanup-model", "--serial", SERIAL, "--journal", str(out), "--out", str(done)],
                      runner=phone) == 0
    assert json.loads(done.read_text())["result"]["verified_zero"] is True


def test_cli_pull_uses_the_fixed_own_capture_root(apks, tmp_path, monkeypatch):
    phone = FakePhone(apks, demo=apks.new_sha)
    session_on(phone)
    root = tmp_path / "own_capture"
    root.mkdir()
    monkeypatch.setattr(stage, "OWN_CAPTURE_ROOT", root)
    out = tmp_path / "evidence"
    assert stage.main(["pull-session", "--serial", SERIAL, "--dest", str(root / "a"),
                       "--out", str(out / "01.json")], runner=phone) == 0
    assert json.loads((out / "01.json").read_text())["result"]["frames_jpg"] == 1
    assert stage.main(["pull-session", "--serial", SERIAL, "--dest", str(tmp_path / "b"),
                       "--out", str(out / "02.json")], runner=phone) == 1
    assert "approved" in json.loads((out / "02.json").read_text())["error"]
    assert not (tmp_path / "b").exists()


def test_cli_failure_is_recorded_and_returns_nonzero(apks, model, tmp_path):
    phone = FakePhone(apks, demo=apks.new_sha, locked=True)
    out = tmp_path / "evidence" / "01_push.json"
    code = stage.main(["push-model", "--serial", SERIAL, "--s1-apk", str(apks.s1),
                       "--model", str(model.weights), "--out", str(out)], runner=phone)
    doc = json.loads(out.read_text())
    assert code == 1 and doc["ok"] is False and "locked" in doc["error"]
    assert phone.writes() == []


# ---- 서버(직접 촬영 사건 수신) — 설정 검사와 결과 기대만 시험한다. 서버 코드는 이 브랜치에 없다. ----

TOKEN = "stage-e-test-token-0123456789"


def server_copy(tmp_path, *extra):
    root = tmp_path / "server_copy"
    (root / "server").mkdir(parents=True, exist_ok=True)
    (root / "server" / "app.py").write_text("")
    for name in extra:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    return root


def test_serve_settings_need_a_clean_copy_and_a_state_dir_inside_the_own_capture_root(tmp_path):
    root, approved = server_copy(tmp_path), tmp_path / "own_capture"
    approved.mkdir()
    state = approved / "server_state" / "a"
    env = {stage_c.TOKEN_ENV: TOKEN}
    assert stage.serve_settings(root, state, approved, env) == (
        root.resolve(), state.resolve(), approved.resolve(), TOKEN)
    state.mkdir(parents=True)
    (state / stage.STATE_MARK).write_text("{}")
    (state / "nova508.sqlite3").write_text("")
    assert stage.serve_settings(root, state, approved, env)[1] == state.resolve()


@pytest.mark.parametrize("case", ["short_token", "no_token", "webhook", "live_mode", "env_local", "local_yaml",
                                  "foreign_state", "stage_c_state", "state_in_code", "state_outside_root",
                                  "state_is_root", "no_root", "not_server"])
def test_serve_settings_refuse_everything_else(tmp_path, case):
    env = {stage_c.TOKEN_ENV: TOKEN}
    root, approved = server_copy(tmp_path), tmp_path / "own_capture"
    approved.mkdir()
    state = approved / "server_state"
    if case == "short_token":
        env[stage_c.TOKEN_ENV] = "0123456789abcde"
    elif case == "no_token":
        env = {}
    elif case == "webhook":
        env["NOVA508_DISCORD_WEBHOOK_URL"] = "https://example.invalid/hook"
    elif case == "live_mode":
        env["NOVA508_NOTIFY_MODE"] = "live"
    elif case == "env_local":
        root = server_copy(tmp_path, ".env.local")
    elif case == "local_yaml":
        root = server_copy(tmp_path, "configs/local/server.yaml")
    elif case == "foreign_state":
        state.mkdir()
        (state / "other.sqlite3").write_text("")
    elif case == "stage_c_state":
        state.mkdir()
        (state / stage_c.MARK).write_text("{}")
    elif case == "state_in_code":
        approved, state = tmp_path, root / ".scratch" / "server"
    elif case == "state_outside_root":
        state = tmp_path / "elsewhere"
    elif case == "state_is_root":
        state = approved
    elif case == "no_root":
        approved = tmp_path / "missing"
        state = approved / "server_state"
    else:
        (root / "server" / "app.py").unlink()
    with pytest.raises(ValueError):
        stage.serve_settings(root, state, approved, env)


def checked(*items, reports=None):
    return {"events": len(items), "items": list(items),
            "reports": sum(i["report"] is not None for i in items) if reports is None else reports}


def event_item(origin="own_capture", report=True, schema="nova508.inspection_event.v0.2"):
    return {"event_id": "e-1", "data_origin": origin, "schema_version": schema,
            "report": {"status": "ready"} if report else None}


def test_check_expects_only_own_capture_v02_events_and_their_reports():
    assert stage.expectations(checked(event_item()), events=1, reports=1) == []
    assert stage.expectations(checked(event_item()), events=2, reports=1)
    assert stage.expectations(checked(event_item(report=False)), events=1, reports=1)
    for bad in (event_item(origin="aihub_71447"), event_item(origin="synthetic"),
                event_item(schema="nova508.inspection_event.v0")):
        assert stage.expectations(checked(bad), events=1, reports=1)
    # 기대 수를 주지 않아도 출처 · 판 검사는 한다.
    assert stage.expectations(checked(event_item(origin="aihub_71447"))) != []


def test_state_facts_need_the_stage_e_mark_and_count_dry_run_lines(tmp_path):
    with pytest.raises(ValueError, match="stage E"):
        stage.state_facts(tmp_path)
    (tmp_path / stage.STATE_MARK).write_text(json.dumps({"notify_mode": "dry_run"}))
    (tmp_path / "notify").mkdir()
    (tmp_path / "notify" / "dryrun.jsonl").write_text('{"a":1}\n\n{"a":2}\n')
    assert stage.state_facts(tmp_path) == {"checked": True, "notify_mode": "dry_run", "dryrun_log_lines": 2}


def test_tool_source_has_no_destructive_or_wide_open_commands():
    source = Path(stage.__file__).read_text(encoding="utf-8")
    code = source.split('"""', 2)[2]
    for word in ('"uninstall",', '"clear"', '"settings"', "force-stop", '"input"', "0.0.0.0", '"-d"', '"-g"',
                 "rm -rf", '"-rf"', "notify_allowed_origins="):
        assert word not in code.replace('KNOWN = {"install", "uninstall",', "KNOWN = {")

"""Discord 알림 도구의 승인과 건수 제한을 가짜 전송기, 서버 묶음, 시험용 DB로 확인한다."""
from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import json
import socket
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from mobile.tools import demo_stage_d as stage

TODAY = dt.date(2026, 11, 27)
TOKEN = "stage-d-test-token-0123456789"
HOOK = "https://discord.com/api/webhooks/123456/SECRET-webhook-token-value"
BASE = "http://100.64.0.9:18473"
EVENT = "9e79b128-7faa-5416-bcfb-17c764cd979e"


@pytest.fixture(autouse=True)
def no_real_io(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("real process or network call in a stage D test")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(http.client, "HTTPSConnection", refuse)


def approval_file(tmp_path, **change):
    doc = {"schema": stage.APPROVAL_SCHEMA, "scope": stage.SCOPE, "approved_by": "user",
           "approved_at": "2026-11-27T14:00:00+09:00", "valid_date": TODAY.isoformat(),
           "event_messages": 1, "report_messages": 0, "note": "synthetic event, one message"}
    doc.update(change)
    for key in [k for k, v in doc.items() if v is ...]:
        del doc[key]
    path = tmp_path / f"approval-{len(list(tmp_path.glob('approval-*')))}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def settings_file(tmp_path, text=None, mode=0o600):
    path = tmp_path / "live.env"
    path.write_text(text if text is not None else
                    f"# local\n{stage.WEBHOOK}={HOOK}\n{stage.BASE_URL}='{BASE}'\n{stage.MODE}=live\n"
                    f"{stage.TOKEN_ENV}=ignored-by-this-reader\nUNRELATED=1\n", encoding="utf-8")
    path.chmod(mode)
    return path


# 승인 파일

def test_approval_gives_the_approved_counts(tmp_path):
    path, sha = approval_file(tmp_path, event_messages=1, report_messages=2)
    assert stage.load_approval(path, sha, today=TODAY) == {"event": 1, "report": 2}


@pytest.mark.parametrize("change, message", [
    ({"scope": "phone_import_val50"}, "not a live-send approval"),
    ({"schema": "nova508.other/v1"}, "not a live-send approval"),
    ({"approved_by": "agent"}, "not a live-send approval"),
    ({"extra": 1}, "not a live-send approval"),
    ({"note": ...}, "not a live-send approval"),
    ({"event_messages": 0, "report_messages": 0}, "out of range"),
    ({"event_messages": -1}, "out of range"),
    ({"event_messages": stage.MAX_MESSAGES + 1}, "out of range"),
    ({"event_messages": True}, "out of range"),
    ({"report_messages": "1"}, "out of range"),
    ({"valid_date": "2026-11-26"}, "not valid today"),
])
def test_approval_refusals(tmp_path, change, message):
    path, sha = approval_file(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        stage.load_approval(path, sha, today=TODAY)


def test_approval_must_match_the_given_hash(tmp_path):
    path, sha = approval_file(tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        stage.load_approval(path, "0" * 64, today=TODAY)
    with pytest.raises(ValueError, match="64 lowercase hex"):
        stage.load_approval(path, sha.upper(), today=TODAY)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON"):
        stage.load_approval(path, hashlib.sha256(b"not json").hexdigest(), today=TODAY)


# live 설정 파일

def test_live_settings_reads_only_the_three_names(tmp_path):
    assert stage.read_live_settings(settings_file(tmp_path)) == {
        stage.WEBHOOK: HOOK, stage.BASE_URL: BASE, stage.MODE: "live"}


def test_live_settings_refuses_open_permissions_links_and_bot_credentials(tmp_path):
    with pytest.raises(ValueError, match="only by its owner"):
        stage.read_live_settings(settings_file(tmp_path, mode=0o644))
    target = settings_file(tmp_path)
    link = tmp_path / "link.env"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        stage.read_live_settings(link)
    bot = settings_file(tmp_path, f"{stage.WEBHOOK}={HOOK}\n{stage.BOT_KEY}=bot-secret-value\n")
    with pytest.raises(ValueError) as caught:
        stage.read_live_settings(bot)
    assert "bot-secret-value" not in str(caught.value) and HOOK not in str(caught.value)


def test_output_guard_refuses_a_leaked_value():
    values = {stage.WEBHOOK: HOOK, stage.BASE_URL: BASE, stage.MODE: "live"}
    stage.assert_no_secret('names only, "effective_mode": "live"', values)
    for leaked in (HOOK, BASE):
        with pytest.raises(RuntimeError, match="refusing to write"):
            stage.assert_no_secret(f"oops {leaked}", values)


# 건수 상한 전송기

class Inner:
    def __init__(self, status=204, error=None):
        self.seen, self.status, self.error = [], status, error

    def send(self, payload):
        self.seen.append(payload["content"])
        return SimpleNamespace(status_code=self.status, retry_after=None, error=self.error)


def message(kind="event", notif_id=1):
    return {"content": f"[{kind}:{notif_id}] [NOVA508 · 합성] 결함 1건", "allowed_mentions": {"parse": []},
            "embeds": [{"title": "t", "url": f"{BASE}/events/{EVENT}/report"}]}


def test_budget_forwards_only_the_approved_number_per_kind(tmp_path):
    inner, log = Inner(), tmp_path / "state" / stage.SENDS
    sender = stage.BudgetSender(inner, {"event": 1, "report": 1}, log)
    first = sender.send(message("event", 1))
    second = sender.send(message("event", 2))
    report = sender.send(message("report", 7))
    again = sender.send(message("report", 8))
    assert first.status_code == 204 and report.status_code == 204
    assert second == stage.Blocked() and again.error == "budget_exhausted"
    assert second.status_code is None and second.retry_after is None
    assert inner.seen == [message("event", 1)["content"], message("report", 7)["content"]]
    rows = stage.read_sends(log)
    assert [(r["kind"], r["notif_id"], r["decision"]) for r in rows] == [
        ("event", 1, "forwarded"), ("event", 1, "result"), ("event", 2, "blocked"),
        ("report", 7, "forwarded"), ("report", 7, "result"), ("report", 8, "blocked")]
    assert rows[2]["reason"] == "over_budget" and rows[1]["status_code"] == 204


def test_a_retry_of_the_same_notification_uses_the_budget_too(tmp_path):
    inner = Inner(status=None, error="timeout")
    sender = stage.BudgetSender(inner, {"event": 1, "report": 0}, tmp_path / stage.SENDS)
    assert sender.send(message("event", 3)).error == "timeout"
    assert sender.send(message("event", 3)) == stage.Blocked()
    assert len(inner.seen) == 1


@pytest.mark.parametrize("payload", [
    {"content": "[NOVA508] no identity"}, {"content": "[bot:1] x"}, {"content": None}, {}, "text",
    {"content": " [event:1] leading space"}, {"content": "[event:x] not a number"}])
def test_unknown_kinds_are_never_forwarded(tmp_path, payload):
    inner = Inner()
    sender = stage.BudgetSender(inner, {"event": 5, "report": 5}, tmp_path / stage.SENDS)
    assert sender.send(payload) == stage.Blocked() and inner.seen == []
    assert stage.read_sends(tmp_path / stage.SENDS)[0]["reason"] == "unknown_kind"


def test_budget_survives_a_restart_and_the_record_holds_no_content(tmp_path):
    log = tmp_path / stage.SENDS
    stage.BudgetSender(Inner(), {"event": 1, "report": 0}, log).send(message("event", 1))
    inner = Inner()
    restarted = stage.BudgetSender(inner, {"event": 1, "report": 0}, log)
    assert restarted.used == {"event": 1, "report": 0}
    assert restarted.send(message("event", 2)) == stage.Blocked() and inner.seen == []
    text = log.read_text(encoding="utf-8")
    assert "NOVA508" not in text and "100.64" not in text and "http" not in text
    assert all(set(json.loads(line)) <= {"at", "kind", "notif_id", "decision", "reason",
                                         "status_code", "error"} for line in text.splitlines())
    assert log.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("text", ["{not json\n", '{"decision": "other"}\n', "[1]\n"])
def test_a_damaged_send_record_stops_the_launcher(tmp_path, text):
    log = tmp_path / stage.SENDS
    log.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        stage.BudgetSender(Inner(), {"event": 1, "report": 0}, log)


# 서버 기동 검사(가짜 서버 묶음)

FAKE_CONFIG = '''
from dataclasses import dataclass, field
TOKEN_ENV = "NOVA508_INGEST_TOKEN"
@dataclass(frozen=True)
class Config:
    ingest_token: str
    notify_mode: str = "dry_run"
    discord_webhook_url: str | None = None
    discord_bot_token: str | None = None
    public_base_url: str = "http://127.0.0.1:8000"
    notify_allowed_origins: tuple = ("synthetic",)
    notify_allow_attachments: bool = False
    real_data_approved_root: object = None
    class_map_paths: tuple = ()
    state_dir: object = None
    @property
    def notify_warnings(self):
        if self.notify_mode == "dry_run":
            return ()
        out = []
        if not (self.discord_webhook_url or "").startswith("https://discord.com/api/webhooks/"):
            out.append("webhook 자격증명이 없거나 형식이 올바르지 않다")
        if not self.public_base_url.startswith("http://100."):
            out.append("내부 접근 주소가 설정되지 않았다")
        return tuple(out)
    @property
    def effective_notify_mode(self):
        return "live" if self.notify_mode == "live" and not self.notify_warnings else "dry_run"
VALIDATED = []
def load_config(path=None, env=None):
    names = {"NOVA508_DISCORD_WEBHOOK_URL": "discord_webhook_url",
             "NOVA508_PUBLIC_BASE_URL": "public_base_url", "NOVA508_NOTIFY_MODE": "notify_mode"}
    return Config(ingest_token=env[TOKEN_ENV], **{v: env[k] for k, v in names.items() if k in env})
def validate_config(cfg):
    VALIDATED.append(cfg)
'''
FAKE_APP = '''
from types import SimpleNamespace
class LiveDiscordSender:
    def __init__(self, config=None, *, connection_factory=None):
        self.config, self.connection_factory = config, connection_factory
class OutboxWorker:
    def __init__(self, cfg):
        self.sender = LiveDiscordSender(cfg)
class DryRunSink:
    pass
SINK = OutboxWorker
CREATED = []
def create_app(cfg):
    app = SimpleNamespace(state=SimpleNamespace(services=SimpleNamespace(notify_sink=SINK(cfg))))
    CREATED.append(app)
    return app
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "server_copy"
    (root / "server").mkdir(parents=True)
    (root / "server" / "__init__.py").write_text("", encoding="utf-8")
    (root / "server" / "config.py").write_text(textwrap.dedent(FAKE_CONFIG), encoding="utf-8")
    (root / "server" / "app.py").write_text(textwrap.dedent(FAKE_APP), encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [n for n in sys.modules if n == "server" or n.startswith("server.")]:
        monkeypatch.delitem(sys.modules, name)
    approval, sha = approval_file(tmp_path)
    yield SimpleNamespace(root=root, state=tmp_path / "state", live=settings_file(tmp_path),
                          approval=approval, sha=sha, tmp=tmp_path, env={stage.TOKEN_ENV: TOKEN})
    for name in [n for n in sys.modules if n == "server" or n.startswith("server.")]:
        del sys.modules[name]


def start(world, **change):
    runs = []
    kwargs = {"live_settings": world.live, "approval": world.approval, "approval_sha256": world.sha,
              "today": TODAY, "run": lambda app, **kw: runs.append((app, kw))}
    kwargs.update(change)
    stage.serve(world.root, world.state, 18473, kwargs.pop("env", world.env), **kwargs)
    return runs


def test_serve_wraps_the_live_sender_before_the_server_runs(world):
    runs = start(world)
    (app, kw), = runs
    assert kw == {"host": "127.0.0.1", "port": 18473, "log_level": "info"}
    sender = app.state.services.notify_sink.sender
    assert isinstance(sender, stage.BudgetSender) and sender.budget == {"event": 1, "report": 0}
    assert type(sender.inner).__name__ == "LiveDiscordSender"
    assert sender.inner.config.discord_webhook_url == HOOK and sender.inner.connection_factory is None
    assert sender.log == world.state.resolve() / stage.SENDS
    mark = json.loads((world.state / stage.MARK).read_text(encoding="utf-8"))
    assert mark == {"schema": "nova508.demo.stage_d_state/v1", "notify_mode": "live",
                    "host": "127.0.0.1", "budget": {"event": 1, "report": 0},
                    "approval_sha256": world.sha}
    assert HOOK not in (world.state / stage.MARK).read_text(encoding="utf-8")
    assert sys.modules["server.config"].VALIDATED[0].state_dir == world.state.resolve()


def test_serve_can_restart_under_the_same_approval_but_not_another(world):
    start(world)
    start(world)
    other, other_sha = approval_file(world.tmp, report_messages=1)
    with pytest.raises(ValueError, match="different approval"):
        start(world, approval=other, approval_sha256=other_sha)


def test_rehearsal_connection_factory_reaches_the_server_sender(world):
    factory = object()
    (app, _), = start(world, connection_factory=factory)
    assert app.state.services.notify_sink.sender.inner.connection_factory is factory


@pytest.mark.parametrize("mode_line", ["", f"{stage.MODE}=dry_run\n", f"{stage.MODE}=live\n"])
def test_the_approval_not_the_files_mode_switches_live_on(world, mode_line):
    world.live.write_text(f"{stage.WEBHOOK}={HOOK}\n{stage.BASE_URL}={BASE}\n{mode_line}", encoding="utf-8")
    before = world.live.read_bytes()
    (app, _), = start(world)
    assert app.state.services.notify_sink.sender.inner.config.effective_notify_mode == "live"
    assert world.live.read_bytes() == before  # 사용자 파일은 그대로


@pytest.mark.parametrize("text", [
    f"{stage.BASE_URL}={BASE}\n{stage.MODE}=live\n",                            # webhook 없음
    f"{stage.WEBHOOK}=https://example.invalid/hook\n{stage.BASE_URL}={BASE}\n",  # webhook 형식 아님
    f"{stage.WEBHOOK}={HOOK}\n{stage.BASE_URL}=http://127.0.0.1:8000\n{stage.MODE}=live\n",
    f"{stage.WEBHOOK}={HOOK}\n",                                                # 내부 주소 없음
])
def test_serve_refuses_when_the_live_gate_is_closed(world, text):
    world.live.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        start(world)
    assert "live gate is closed" in str(caught.value) and HOOK not in str(caught.value)
    assert not world.state.exists() and "server.app" not in sys.modules  # 앱을 만들기 전에 멈춘다


def test_serve_refuses_when_the_server_made_no_live_worker(world, monkeypatch):
    import importlib
    sys.path.insert(0, str(world.root))
    app_module = importlib.import_module("server.app")
    monkeypatch.setattr(app_module, "SINK", lambda cfg: app_module.DryRunSink())
    with pytest.raises(ValueError, match="live outbox worker"):
        start(world)


def test_serve_precondition_refusals(world):
    with pytest.raises(ValueError, match="at least 16"):
        start(world, env={stage.TOKEN_ENV: "short"})
    with pytest.raises(ValueError, match="not the environment"):
        start(world, env={**world.env, stage.WEBHOOK: HOOK})
    with pytest.raises(ValueError, match="not the environment"):
        start(world, env={**world.env, stage.MODE: "live"})
    with pytest.raises(ValueError, match="hash mismatch"):
        start(world, approval_sha256="1" * 64)
    with pytest.raises(ValueError, match="not valid today"):
        start(world, today=TODAY + dt.timedelta(days=1))
    world.state.mkdir()
    (world.state / "DEMO_STAGE_C_STATE.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="new or one created by the stage D launcher"):
        start(world)
    inside = world.root / "state"
    with pytest.raises(ValueError, match="outside the server code"):
        stage.serve(world.root, inside, 18473, world.env, live_settings=world.live,
                    approval=world.approval, approval_sha256=world.sha, today=TODAY, run=lambda *a, **k: 1)
    (world.root / ".env.local").write_text("X=1", encoding="utf-8")
    with pytest.raises(ValueError, match="clean copy"):
        start(world)


def test_settings_report_gives_names_and_verdicts_only(world, capsys):
    out = world.tmp / "evidence" / "settings.json"
    code = stage.main(["settings", "--server-root", str(world.root), "--live-settings",
                       str(world.live), "--out", str(out)])
    written, printed = out.read_text(encoding="utf-8"), capsys.readouterr().out
    assert code == 0 and json.loads(written)["ok"] is True
    assert json.loads(written)["names_present"] == sorted(stage.LIVE_KEYS)
    assert json.loads(written)["effective_mode_under_approval"] == "live"
    assert json.loads(written)["warnings"] == [] and json.loads(written)["file_mode_is_live"] is True
    for text in (written, printed):
        assert HOOK not in text and "100.64" not in text and "SECRET" not in text


def test_settings_report_fails_closed_with_the_servers_fixed_warnings(world, capsys):
    world.live.write_text(f"{stage.MODE}=dry_run\n{stage.BASE_URL}=http://192.168.0.2:1\n", encoding="utf-8")
    out = world.tmp / "settings.json"
    assert stage.main(["settings", "--server-root", str(world.root), "--live-settings",
                       str(world.live), "--out", str(out)]) == 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["effective_mode_under_approval"] == "dry_run" and len(doc["warnings"]) == 2
    assert doc["ok"] is False and doc["file_mode_is_live"] is False
    assert "192.168" not in out.read_text(encoding="utf-8") + capsys.readouterr().out
    world.live.chmod(0o640)
    again = world.tmp / "settings2.json"
    assert stage.main(["settings", "--server-root", str(world.root), "--live-settings",
                       str(world.live), "--out", str(again)]) == 1
    assert "only by its owner" in json.loads(again.read_text(encoding="utf-8"))["error"]


# 상태 확인

COLUMNS = ("notif_id INTEGER PRIMARY KEY, event_id TEXT, {label} TEXT, status TEXT, delivery_mode TEXT, "
           "attempt_count INTEGER, last_status_code INTEGER, sent_at TEXT, last_error TEXT, "
           "payload_json TEXT")


def make_state(tmp_path, events=(), reports=(), sends=(), mode="live", budget=None):
    state = tmp_path / "state"
    state.mkdir()
    (state / stage.MARK).write_text(json.dumps(
        {"schema": "nova508.demo.stage_d_state/v1", "notify_mode": mode, "host": "127.0.0.1",
         "budget": budget or {"event": 1, "report": 1}, "approval_sha256": "a" * 64}), encoding="utf-8")
    conn = sqlite3.connect(state / "nova508.sqlite3")
    for table, label, rows in (("notifications", "rule_id", events),
                               ("report_notifications", "report_status", reports)):
        conn.execute(f"CREATE TABLE {table} ({COLUMNS.format(label=label)})")
        for row in rows:
            conn.execute(f"INSERT INTO {table} VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (*row, json.dumps({"url": f"{BASE}/events/x/report"})))
    conn.commit()
    conn.close()
    if sends:
        (state / stage.SENDS).write_text("".join(json.dumps(s) + "\n" for s in sends), encoding="utf-8")
    return state


SENT = (1, EVENT, "defect", "sent", "live", 1, 204, "2026-11-27T05:00:00.000000Z", None)
REPORT_SENT = (1, EVENT, "approved", "sent", "live", 1, 200, "2026-11-27T05:01:00.000000Z", None)
OK_SENDS = [{"kind": "event", "notif_id": 1, "decision": "forwarded", "reason": None},
            {"kind": "event", "notif_id": 1, "decision": "result", "status_code": 204, "error": None}]
SERVER = {"events": 1, "reports": 1, "non_synthetic_events": 0, "items": []}


def test_live_facts_summarise_tables_and_send_record(tmp_path):
    state = make_state(tmp_path, events=[SENT, (2, "e2", "defect", "failed", "live", 1, None, None,
                                                "unsafe_payload"),
                                         (3, "e3", "hold", "logged", "dry_run", 0, None, None, None)],
                       reports=[REPORT_SENT],
                       sends=[*OK_SENDS,
                              {"kind": "event", "notif_id": 2, "decision": "blocked", "reason": "over_budget"},
                              {"kind": "report", "notif_id": 1, "decision": "forwarded", "reason": None},
                              {"kind": "report", "notif_id": 1, "decision": "result", "status_code": 200,
                               "error": None}])
    facts = stage.live_facts(state)
    assert facts["sent"] == {"event": 1, "report": 1} and facts["live_waiting"] == 0
    assert facts["live_failed"] == 1 and facts["not_live"] == 1 and facts["blocked_by_budget"] == 1
    assert facts["adapter_calls"] == {"event": 1, "report": 1}
    assert facts["adapter_results"] == {"200": 1, "204": 1}
    assert "100.64" not in json.dumps(facts) and "payload_json" not in json.dumps(facts)
    assert stage.expectations(facts, SERVER, event_sent=1, report_sent=1) == []


@pytest.mark.parametrize("events, sends, server, problem", [
    ([], [], SERVER, "event messages sent 0 != 1"),
    ([SENT, (2, "e2", "defect", "pending", "live", 0, None, None, None)], OK_SENDS, SERVER, "still waiting"),
    ([SENT, (2, "e2", "defect", "retry", "live", 1, 500, None, "temporary_failure")], OK_SENDS, SERVER,
     "still waiting"),
    ([(1, EVENT, "defect", "sent", "live", 2, 204, "t", None)], OK_SENDS, SERVER, "without one successful"),
    ([(1, EVENT, "defect", "sent", "live", 1, 500, "t", None)], OK_SENDS, SERVER, "without one successful"),
    ([(1, EVENT, "defect", "sent", "live", 1, 204, None, None)], OK_SENDS, SERVER, "without one successful"),
    ([SENT], OK_SENDS, {**SERVER, "non_synthetic_events": 1}, "non-synthetic"),
    ([SENT], [*OK_SENDS, {"kind": "event", "notif_id": 9, "decision": "forwarded", "reason": None}],
     SERVER, "exceed the approved count"),
])
def test_check_problems(tmp_path, events, sends, server, problem):
    facts = stage.live_facts(make_state(tmp_path, events=events, sends=sends))
    assert any(problem in p for p in stage.expectations(facts, server, event_sent=1, report_sent=0))


def test_check_requires_a_live_stage_d_state(tmp_path):
    state = make_state(tmp_path, events=[SENT], sends=OK_SENDS, mode="dry_run")
    assert "server state is not live" in stage.expectations(stage.live_facts(state), SERVER)
    (state / stage.MARK).unlink()
    with pytest.raises(ValueError, match="stage D launcher"):
        stage.live_facts(state)


def test_check_command_writes_evidence_without_addresses(tmp_path, monkeypatch, capsys):
    state = make_state(tmp_path, events=[SENT], sends=OK_SENDS)
    monkeypatch.setattr(stage, "collect", lambda client: {**SERVER, "items": [{"event_id": EVENT}]})
    out = tmp_path / "evidence" / "check.json"
    argv = ["check", "--port", "18473", "--state-dir", str(state), "--expect-event-sent", "1",
            "--expect-report-sent", "0", "--out", str(out)]
    assert stage.main(argv) == 0
    doc, printed = json.loads(out.read_text(encoding="utf-8")), capsys.readouterr().out
    assert doc["ok"] is True and doc["sent"] == {"event": 1, "report": 0} and doc["problems"] == []
    assert "100.64" not in out.read_text(encoding="utf-8") + printed and "notifications" not in printed
    with pytest.raises(FileExistsError):
        stage.main(argv)
    bad = tmp_path / "evidence" / "check2.json"
    assert stage.main([*argv[:6], "2", *argv[7:-1], str(bad)]) == 1
    assert json.loads(bad.read_text(encoding="utf-8"))["problems"] == ["event messages sent 1 != 2"]


def test_tool_opens_no_outside_connection_of_its_own():
    source = Path(stage.__file__).read_text(encoding="utf-8")
    for word in ("HTTPSConnection", "urlopen", "requests", "socket.", "subprocess"):
        assert word not in source


@pytest.mark.parametrize("counts", [(0, 1), (1, 0), (1, 1), (5, 5)])
def test_own_approval_counts_and_date(tmp_path, counts):
    path, sha = approval_file(tmp_path, scope=stage.OWN_SCOPE, event_messages=counts[0], report_messages=counts[1])
    assert stage.load_approval(path, sha, today=TODAY) == dict(zip(stage.KINDS, counts, strict=True))


@pytest.mark.parametrize("change", [{"approved_at": "yesterday"}, {"approved_at": "2026-11-26T12:30:00+09:00"},
                                    {"approved_at": "2026-11-27"}, {"note": ...}, {"valid_date": "2026-11-26"},
                                    {"report_messages": 6}, {"event_messages": -1}, {"event_messages": False}])
def test_own_approval_denied(tmp_path, change):
    path, sha = approval_file(tmp_path, scope=stage.OWN_SCOPE, **change)
    with pytest.raises(ValueError):
        stage.load_approval(path, sha, today=TODAY)


def test_own_requires_specific_state_directory_and_patched_map(world, monkeypatch):
    approved = world.tmp / "own_capture"
    approved.mkdir()
    monkeypatch.setattr(stage, "OWN_CAPTURE_ROOT", approved)
    world.approval, world.sha = approval_file(world.tmp, scope=stage.OWN_SCOPE, report_messages=1)
    with pytest.raises(ValueError, match="inside"):
        start(world)
    world.state = approved / "run" / "state"
    with pytest.raises(ValueError, match="class map"):
        start(world)
    maps = world.root / "server/class_maps"
    maps.mkdir()
    (maps / stage.OWN_CLASS_MAP).write_text("fixture")
    report = stage.settings_report(world.root, world.live, approval=world.approval,
                                   approval_sha256=world.sha, state_dir=world.state, today=TODAY)
    assert report["scope"] == stage.OWN_SCOPE and report["ok"] and not report["synthetic_webhook_only"]
    app = start(world)[0][0]
    sender = app.state.services.notify_sink.sender
    cfg = sender.inner.config
    assert cfg.notify_allowed_origins == ("own_capture",) and cfg.real_data_approved_root == approved
    assert cfg.class_map_paths == (maps / stage.OWN_CLASS_MAP,) and not cfg.notify_allow_attachments
    assert sender.own_approval_date == TODAY and sender.budget == {"event": 1, "report": 1}
    assert json.loads((world.state / stage.MARK).read_text())["scope"] == stage.OWN_SCOPE
    start(world)
    world.state = approved / "another-state"
    with pytest.raises(ValueError, match="bound to a different state"):
        start(world)


def test_own_approval_lock_exclusive_and_released(tmp_path):
    with (stage.own_approval_lock(tmp_path, "d" * 64, tmp_path / "state"),
          pytest.raises(ValueError, match="already using"),
          stage.own_approval_lock(tmp_path, "d" * 64, tmp_path / "state")):
        pytest.fail()
    with stage.own_approval_lock(tmp_path, "d" * 64, tmp_path / "state"):
        pass


def test_own_no_repeat_even_with_spare_budget_or_next_day(tmp_path):
    inner, log = Inner(), tmp_path / stage.SENDS
    now = dt.datetime.now().astimezone()
    def sender(when):
        return stage.BudgetSender(inner, {"event": 5, "report": 5}, log, own_approval_date=now.date(), clock=lambda: when)
    assert sender(now).send(message("event", 1)).status_code == 204
    assert sender(now).send(message("event", 1)) == stage.Blocked()
    assert sender(now + dt.timedelta(days=1)).send(message("report", 1)) == stage.Blocked()
    assert len(inner.seen) == 1


def test_own_check_requires_approved_origin_same_event_and_review(tmp_path):
    state = make_state(tmp_path, events=[SENT], sends=OK_SENDS)
    facts = {**stage.live_facts(state), "scope": stage.OWN_SCOPE}
    item = {"data_origin": "own_capture", "event_id": EVENT, "attempt_count": 1, "conflict_count": 0,
            "report": {"status": "draft"}}
    def check(**overrides):
        server = {**SERVER, "non_synthetic_events": 1, "items": [{**item, **overrides}]}
        return stage.expectations(facts, server, event_sent=1, report_sent=0, events=1)
    assert check() == []
    for bad in ({"data_origin": "synthetic"}, {"data_origin": "aihub_71447"}, {"event_id": "different"},
                {"attempt_count": 2}, {"report": {"status": "approved"}}):
        assert check(**bad)

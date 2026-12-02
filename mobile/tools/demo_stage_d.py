"""합성 사건의 Discord 알림을 승인된 건수만큼 전송하고 결과를 확인한다.

서버의 전송기 앞에서 알림 종류별 요청 건수를 제한한다. 결과는 서버 상태 DB를 읽어
전송 기록과 대조한다. webhook은 설정 파일에서 메모리로만 읽는다.
합성 사건 실행 예시는 mobile/DEMO-stage-d.md에 있다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

from mobile.tools.demo_stage_c import (
    HOST,
    MIN_TOKEN_LEN,
    TOKEN_ENV,
    Loopback,
    clean_server_root,
    collect,
    port_number,
    write_evidence,
)

MARK = "DEMO_STAGE_D_STATE.json"
SENDS = "DEMO_STAGE_D_SENDS.jsonl"
SCOPE = "discord_live_send_synthetic"
OWN_SCOPE = "discord_live_send_own_capture"
OWN_CAPTURE_ROOT = Path.home() / "nova508_data" / "own_capture"
OWN_CLASS_MAP = "e02-scratch-flaking-nc2-v1.yaml"
APPROVAL_SCHEMA = "nova508.demo.live_send_approval/v1"
APPROVAL_KEYS = {"schema", "scope", "approved_by", "approved_at", "valid_date", "event_messages",
                 "report_messages", "note"}
WEBHOOK, BASE_URL, MODE = ("NOVA508_DISCORD_WEBHOOK_URL", "NOVA508_PUBLIC_BASE_URL",
                           "NOVA508_NOTIFY_MODE")
LIVE_KEYS = (WEBHOOK, BASE_URL, MODE)
BOT_KEY = "NOVA508_DISCORD_BOT_TOKEN"
KINDS = ("event", "report")
MAX_MESSAGES = 5
IDENTITY = re.compile(r"\[(event|report):([0-9]+)\] ")
TABLES = (("event", "notifications", "rule_id"), ("report", "report_notifications", "report_status"))
SHA = re.compile(r"[0-9a-f]{64}")


def _approval(path: Path, expected_sha256: str, *, today: dt.date | None = None) -> tuple[str, dict]:
    """사용자가 허용한 전송 범위와 알림 종류별 건수를 승인 파일에서 읽는다."""
    if not SHA.fullmatch(expected_sha256 or ""):
        raise ValueError("approval sha256 must be 64 lowercase hex characters")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("approval file hash mismatch")
    try:
        doc = json.loads(data)
    except ValueError:
        raise ValueError("approval file is not JSON") from None
    if (not isinstance(doc, dict) or set(doc) != APPROVAL_KEYS or doc["schema"] != APPROVAL_SCHEMA
            or doc["scope"] not in (SCOPE, OWN_SCOPE) or doc["approved_by"] != "user"):
        raise ValueError("not a live-send approval for this scope")
    budget = {kind: doc[f"{kind}_messages"] for kind in KINDS}
    if (any(type(n) is not int or not 0 <= n <= MAX_MESSAGES for n in budget.values())
            or sum(budget.values()) == 0):
        raise ValueError("approved message counts out of range")
    if doc["valid_date"] != (today or dt.date.today()).isoformat():
        raise ValueError("approval is not valid today")
    if doc["scope"] == OWN_SCOPE:
        try:
            approved_at = dt.datetime.fromisoformat(doc["approved_at"])
        except (TypeError, ValueError):
            raise ValueError("own_capture needs a dated approval timestamp") from None
        if approved_at.tzinfo is None or approved_at.astimezone().date().isoformat() != doc["valid_date"]:
            raise ValueError("own_capture approval timestamp and local day differ")
    return doc["scope"], budget


def load_approval(path: Path, expected_sha256: str, *, today: dt.date | None = None) -> dict:
    _, budget = _approval(path, expected_sha256, today=today)
    return budget


def read_live_settings(path: Path) -> dict[str, str]:
    """사용자의 미추적 설정 파일에서 webhook · 내부 주소 · 모드만 읽는다. 오류 문구에 값을 싣지 않는다.

    파일의 모드 값은 보고용이다. live 는 승인 파일이 있을 때 이 실행기 안에서만 켠다(`live_config`).
    """
    path = Path(path)
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("live settings must be a regular file readable only by its owner")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key == BOT_KEY and value:
            raise ValueError("a bot credential is present; this stage sends by webhook only")
        if key in LIVE_KEYS and value:
            values[key] = value
    return values


def assert_no_secret(text: str, values: dict[str, str]) -> None:
    """webhook · 내부 주소 값이 출력에 섞였으면 쓰지 않는다(모드 값은 비밀이 아니다)."""
    if any(values.get(name) and values[name] in text for name in (WEBHOOK, BASE_URL)):
        raise RuntimeError("refusing to write: a settings value appeared in the output")


def read_sends(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError("send record is damaged; refusing to continue") from None
        if not isinstance(row, dict) or row.get("decision") not in {"forwarded", "blocked", "result"}:
            raise ValueError("send record is damaged; refusing to continue")
        rows.append(row)
    return rows


@dataclass(frozen=True)
class Blocked:
    """서버 worker 가 읽는 전송 결과 꼴. 재시도 대상이 아닌 오류라서 그 행은 영구 실패로 끝난다."""
    status_code: int | None = None
    retry_after: float | None = None
    error: str | None = "budget_exhausted"


class BudgetSender:
    """승인된 건수만 실제 전송기로 넘긴다.

    어댑터 호출 1회가 1건이다. 직접 촬영 승인은 이미 넘긴 알림의 재시도도 막는다. 초과 · 종류 불명은 넘기지 않는다. 사용 건수는 기록 파일에서 다시 세므로 재기동해도
    늘지 않는다. 기록에는 종류 · 번호 · 판정 · HTTP 코드만 쓴다(본문 · 주소 없음).
    """

    def __init__(self, inner, budget: dict, log: Path, *, clock=None, own_approval_date=None):
        self.inner, self.budget, self.log = inner, {kind: int(budget[kind]) for kind in KINDS}, Path(log)
        self.clock = clock or (lambda: dt.datetime.now(dt.UTC))
        self.own_approval_date = own_approval_date
        self.forwarded = set()
        self.used = {kind: 0 for kind in KINDS}
        for row in read_sends(self.log):
            if row["decision"] == "forwarded":
                self.used[row["kind"]] += 1
                self.forwarded.add((row["kind"], row["notif_id"]))
        self._lock = threading.Lock()

    def _append(self, row: dict) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"at": self.clock().strftime("%Y-%m-%dT%H:%M:%S.%fZ"), **row},
                          ensure_ascii=False, sort_keys=True) + "\n"
        fd = os.open(self.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def send(self, payload: dict):
        content = payload.get("content") if isinstance(payload, dict) else None
        found = IDENTITY.match(content) if isinstance(content, str) else None
        kind, notif_id = (found.group(1), int(found.group(2))) if found else (None, None)
        with self._lock:
            reason = None
            if kind is None:
                reason = "unknown_kind"
            elif self.own_approval_date and self.clock().astimezone().date() != self.own_approval_date:
                reason = "approval_expired"
            elif self.own_approval_date and (kind, notif_id) in self.forwarded:
                reason = "already_forwarded"
            elif self.used[kind] >= self.budget[kind]:
                reason = "over_budget"
            allowed = reason is None
            if allowed:
                self.forwarded.add((kind, notif_id))
                self.used[kind] += 1
            # 넘기기 전에 기록한다. 전송 도중 프로세스가 죽어도 그 건은 쓴 것으로 남는다.
            self._append({"kind": kind, "notif_id": notif_id,
                          "decision": "forwarded" if allowed else "blocked",
                          "reason": reason})
        if not allowed:
            return Blocked()
        result = self.inner.send(payload)
        self._append({"kind": kind, "notif_id": notif_id, "decision": "result",
                      "status_code": getattr(result, "status_code", None),
                      "error": getattr(result, "error", None)})
        return result


def serve_settings(server_root: Path, state_dir: Path, env: dict, live_settings: Path,
                   approval: Path, approval_sha256: str, *, today: dt.date | None = None):
    """서버를 띄우기 전 검사. 토큰 · 설정값은 반환만 하고 어디에도 쓰지 않는다."""
    root, state = clean_server_root(server_root), Path(state_dir).resolve()
    token = env.get(TOKEN_ENV) or ""
    if len(token) < MIN_TOKEN_LEN:
        raise ValueError(f"{TOKEN_ENV} must be set to at least {MIN_TOKEN_LEN} characters")
    if any(env.get(name) for name in (*LIVE_KEYS, BOT_KEY)):
        raise ValueError("live settings must come from the settings file, not the environment")
    if state == root or state.is_relative_to(root) or root.is_relative_to(state):
        raise ValueError("state dir must be outside the server code")
    if state.exists() and any(state.iterdir()) and not (state / MARK).is_file():
        raise ValueError("state dir must be new or one created by the stage D launcher")
    scope, budget = _approval(approval, approval_sha256, today=today)
    return root, state, token, scope, budget, read_live_settings(live_settings)


def live_config(root: Path, token: str, values: dict[str, str], state: Path | None = None,
                *, scope: str = SCOPE):
    """webhook · 내부 주소는 사용자 파일의 값, 모드는 live 로 두고 서버 자신의 검사로 유효 모드를 정한다.

    형식 · 주소 범위 판단을 복제하지 않는다. 사용자 파일의 모드는 바꾸지 않으므로, 이 실행기 밖에서
    뜨는 서버는 계속 그 파일의 모드(dry-run)를 따른다.
    """
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from server.config import load_config

    cfg = load_config(env={TOKEN_ENV: token, **{k: v for k, v in values.items() if k != MODE},
                           MODE: "live"})
    if scope == OWN_SCOPE:
        approved = OWN_CAPTURE_ROOT.resolve(strict=True)
        if not approved.is_dir() or state is None or approved not in state.resolve().parents:
            raise ValueError("state dir must be inside the approved own-capture data root")
        mapping = root / "server" / "class_maps" / OWN_CLASS_MAP
        if not mapping.is_file():
            raise ValueError("patched server copy with the phone class map is required")
        cfg = replace(cfg, real_data_approved_root=approved, notify_allowed_origins=("own_capture",),
                      class_map_paths=(*cfg.class_map_paths, mapping))
    elif scope != SCOPE:
        raise ValueError("unknown live-send scope")
    return replace(cfg, state_dir=state) if state is not None else cfg


def scoped_webhook_only(cfg, scope) -> bool:
    return (cfg.notify_mode == "live" and cfg.effective_notify_mode == "live"
            and not cfg.notify_warnings and not cfg.discord_bot_token
            and ((scope == SCOPE and cfg.real_data_approved_root is None
                  and tuple(cfg.notify_allowed_origins) == ("synthetic",))
                 or (scope == OWN_SCOPE and cfg.real_data_approved_root == OWN_CAPTURE_ROOT.resolve()
                     and tuple(cfg.notify_allowed_origins) == ("own_capture",)))
            and cfg.notify_allow_attachments is False)


def synthetic_webhook_only(cfg) -> bool:
    return scoped_webhook_only(cfg, SCOPE)


def settings_report(server_root: Path, live_settings: Path, *, approval=None, approval_sha256=None,
                    state_dir=None, today=None) -> dict:
    """승인 아래에서 live 가 열릴 설정인지 참/거짓과 서버의 고정 경고 문구만 낸다(값 없음)."""
    if (approval is None) != (approval_sha256 is None):
        raise ValueError("settings needs both the approval file and its SHA-256")
    scope = SCOPE if approval is None else _approval(approval, approval_sha256, today=today)[0]
    values = read_live_settings(live_settings)
    cfg = live_config(clean_server_root(server_root), "x" * MIN_TOKEN_LEN, values, state_dir, scope=scope)
    payload = {"schema": "nova508.demo.stage_d_settings/v1",
               "names_present": sorted(values), "file_mode_is_live": values.get(MODE) == "live",
               "effective_mode_under_approval": cfg.effective_notify_mode,
               "warnings": list(cfg.notify_warnings),
               "synthetic_webhook_only": synthetic_webhook_only(cfg)}
    if scope == OWN_SCOPE:
        from server.config import validate_config
        validate_config(cfg)
        payload["scope"] = scope
    payload["ok"] = scoped_webhook_only(cfg, scope)
    assert_no_secret(json.dumps(payload, ensure_ascii=False), values)
    return payload


@contextmanager
def own_approval_lock(root: Path, digest: str, state: Path):
    """동일 승인은 한 상태 폴더와 한 서버 프로세스에서만 사용한다."""
    import fcntl

    path = root / (".stage-d-" + digest + ".lock")
    fingerprint = hashlib.sha256(os.fsencode(state.resolve())).hexdigest()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as ledger:
        try:
            fcntl.flock(ledger.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another server is already using this approval") from None
        prior = ledger.read()
        if prior and prior != fingerprint:
            raise ValueError("this approval is already bound to a different state directory")
        if not prior:
            ledger.write(fingerprint)
            ledger.flush()
            os.fsync(ledger.fileno())
        yield


def serve(server_root: Path, state_dir: Path, port: int, env: dict, *, live_settings: Path,
          approval: Path, approval_sha256: str, run=None, connection_factory=None,
          today: dt.date | None = None) -> None:
    approval_date = today or dt.date.today()
    root, state, token, scope, budget, values = serve_settings(
        server_root, state_dir, env, live_settings, approval, approval_sha256, today=approval_date)
    cfg = live_config(root, token, values, state, scope=scope)
    del values
    if not scoped_webhook_only(cfg, scope):
        raise ValueError("live gate is closed or webhook configuration exceeds the approval "
                         f"({len(cfg.notify_warnings)} server warnings); refused")
    from server.app import create_app
    from server.config import validate_config

    validate_config(cfg)
    lock = own_approval_lock(cfg.real_data_approved_root, approval_sha256, state) if scope == OWN_SCOPE else nullcontext()
    with lock:
        state.mkdir(parents=True, exist_ok=True)
        mark = {"schema": "nova508.demo.stage_d_state/v1", "notify_mode": cfg.effective_notify_mode,
                "host": HOST, "budget": budget, "approval_sha256": approval_sha256}
        if scope == OWN_SCOPE:
            mark["scope"] = scope
        if (state / MARK).is_file():
            if json.loads((state / MARK).read_text(encoding="utf-8")) != mark:
                raise ValueError("state dir was created under a different approval")
        else:
            (state / MARK).write_text(json.dumps(mark, sort_keys=True) + "\n", encoding="utf-8")
        app = create_app(cfg)
        sink = app.state.services.notify_sink
        if type(sink).__name__ != "OutboxWorker" or not hasattr(sink, "sender"):
            raise ValueError("server did not create the live outbox worker; refused")
        if connection_factory is not None:  # 예행 전용: 실제 연결 대신 가짜 연결을 쓴다.
            sink.sender = type(sink.sender)(cfg, connection_factory=connection_factory)
        sink.sender = BudgetSender(sink.sender, budget, state / SENDS,
                                 own_approval_date=approval_date if scope == OWN_SCOPE else None)
        if run is None:
            import uvicorn
            run = uvicorn.run
        run(app, host=HOST, port=port_number(port), log_level="info")


def live_facts(state_dir: Path) -> dict:
    """상태 폴더의 표식 · 알림 표(읽기 전용) · 전송 기록을 요약한다. 본문 · 주소는 읽지 않는다."""
    state = Path(state_dir)
    if not (state / MARK).is_file():
        raise ValueError("state dir was not created by the stage D launcher")
    mark = json.loads((state / MARK).read_text(encoding="utf-8"))
    rows, db = [], state / "nova508.sqlite3"
    if db.is_file():
        conn = sqlite3.connect(f"file:{quote(str(db.resolve()))}?mode=ro", uri=True)
        try:
            for kind, table, label in TABLES:
                query = (f"SELECT notif_id, event_id, {label}, status, delivery_mode, attempt_count, "
                         f"last_status_code, sent_at, last_error FROM {table} ORDER BY notif_id")
                for r in conn.execute(query):
                    rows.append({"kind": kind, "notif_id": r[0], "event_id": r[1], "rule": r[2],
                                 "status": r[3], "delivery_mode": r[4], "attempt_count": r[5],
                                 "last_status_code": r[6], "has_sent_at": r[7] is not None,
                                 "last_error": r[8]})
        finally:
            conn.close()
    sends = read_sends(state / SENDS)
    live = [r for r in rows if r["delivery_mode"] == "live"]
    results: dict[str, int] = {}
    for s in sends:
        if s["decision"] == "result":
            code = s.get("status_code")
            key = str(code if code is not None else s.get("error"))
            results[key] = results.get(key, 0) + 1
    return {
        **({"scope": mark["scope"]} if "scope" in mark else {}),
        "notify_mode": mark["notify_mode"], "budget": mark["budget"], "notifications": rows,
        "sent": {kind: sum(r["kind"] == kind and r["status"] == "sent" for r in live)
                 for kind in KINDS},
        "live_waiting": sum(r["status"] in {"pending", "retry"} for r in live),
        "live_failed": sum(r["status"] == "failed" for r in live),
        "live_blocked": sum(r["status"] == "blocked" for r in live),
        "not_live": len(rows) - len(live),
        "adapter_calls": {kind: sum(s["decision"] == "forwarded" and s["kind"] == kind
                                    for s in sends) for kind in KINDS},
        "blocked_by_budget": sum(s["decision"] == "blocked" for s in sends),
        "adapter_results": dict(sorted(results.items())),
    }


def expectations(facts: dict, server: dict, *, event_sent=None, report_sent=None, events=None) -> list[str]:
    problems = []
    for kind, want in (("event", event_sent), ("report", report_sent)):
        if want is not None and facts["sent"][kind] != want:
            problems.append(f"{kind} messages sent {facts['sent'][kind]} != {want}")
        if facts["adapter_calls"][kind] > facts["budget"][kind]:
            problems.append(f"{kind} adapter calls exceed the approved count")
    if facts["notify_mode"] != "live":
        problems.append("server state is not live")
    if facts["live_waiting"]:
        problems.append(f"{facts['live_waiting']} live notifications still waiting")
    for row in facts["notifications"]:
        if row["delivery_mode"] == "live" and row["status"] == "sent" and not (
                row["attempt_count"] == 1 and row["has_sent_at"]
                and isinstance(row["last_status_code"], int)
                and 200 <= row["last_status_code"] < 300):
            problems.append(f"{row['kind']} notification {row['notif_id']} is marked sent "
                            "without one successful attempt")
    if events is not None and (server["events"] != events or server["reports"] != events):
        problems.append("received event or report count differs from the selected count")
    if facts.get("scope") == OWN_SCOPE:
        items = server["items"]
        if any(i.get("data_origin") != "own_capture" for i in items):
            problems.append("event outside approved own_capture scope")
        if any(i.get("attempt_count") != 1 or i.get("conflict_count") for i in items):
            problems.append("unexpected ingest retry or conflict")
        if any(r["event_id"] not in {i["event_id"] for i in items} for r in facts["notifications"]):
            problems.append("notification does not belong to selected event")
        if (facts["live_failed"] or facts["live_blocked"] or facts["not_live"] or facts["blocked_by_budget"]
                or facts["sent"] != facts["adapter_calls"]):
            problems.append("unexpected blocked, failed or unconfirmed send")
        if events == 1 and report_sent in (0, 1):
            status = "approved" if report_sent else "draft"
            if len(items) != 1 or (items[0].get("report") or {}).get("status") != status:
                problems.append("unexpected human review status")
    elif facts.get("scope", SCOPE) != SCOPE:
        problems.append("unknown approval scope")
    elif server["non_synthetic_events"]:
        problems.append("non-synthetic event present")
    return problems


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("settings")
    p.add_argument("--approval", type=Path)
    p.add_argument("--approval-sha256")
    p.add_argument("--state-dir", type=Path)
    p.add_argument("--server-root", type=Path, required=True)
    p.add_argument("--live-settings", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("serve")
    p.add_argument("--server-root", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--port", type=port_number, required=True)
    p.add_argument("--live-settings", type=Path, required=True)
    p.add_argument("--approval", type=Path, required=True)
    p.add_argument("--approval-sha256", required=True)
    p = sub.add_parser("check")
    p.add_argument("--port", type=port_number, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--expect-events", type=int, help="expected number of stored events and generated reports")
    p.add_argument("--expect-event-id", help="selected phone event UUID, checked against every received event")
    p.add_argument("--expect-event-sent", type=int)
    p.add_argument("--expect-report-sent", type=int)
    p.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None, *, connect=None, env=None) -> int:
    a = parser().parse_args(argv)
    env = os.environ if env is None else env
    if a.command == "serve":
        serve(a.server_root, a.state_dir, a.port, env, live_settings=a.live_settings,
              approval=a.approval, approval_sha256=a.approval_sha256)
        return 0
    try:
        if a.command == "settings":
            payload = settings_report(a.server_root, a.live_settings, approval=a.approval,
                                      approval_sha256=a.approval_sha256, state_dir=a.state_dir)
        else:
            server = collect(Loopback(a.port, connect=connect))
            facts = live_facts(a.state_dir)
            payload = {"schema": "nova508.demo.stage_d_check/v1", "events": server["events"],
                       "reports": server["reports"],
                       "non_synthetic_events": server["non_synthetic_events"],
                       "items": server["items"], **facts}
            payload["problems"] = expectations(facts, server, event_sent=a.expect_event_sent,
                                               report_sent=a.expect_report_sent, events=a.expect_events)
            if a.expect_event_id is not None and [i["event_id"] for i in server["items"]] != [a.expect_event_id]:
                payload["problems"].append("received event differs from the selected phone event")
            payload["ok"] = not payload["problems"]
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        payload = {"schema": f"nova508.demo.stage_d_{a.command}/v1", "ok": False,
                   "error": f"{type(exc).__name__}: {exc}"}
    digest = write_evidence(a.out, payload)
    summary = {k: v for k, v in payload.items() if k not in {"items", "notifications"}}
    print(json.dumps({"evidence_sha256": digest, **summary}, ensure_ascii=False))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

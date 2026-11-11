"""C4: read-only diagnostic run of the legacy restorer (Colab CPU, no key, no Drive writes).

Goal: confirm the 072b first-stop cause (H1 wrapper / H3 rate limit / other) and recount
the legacy baseline. The only files written are Colab-local ``/content/V_c4_*`` (events
and report) so the evidence survives a lost front-end connection, which is what hid the
072b exception (C1: "previous execution ended unexpectedly").
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import time
import uuid
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from vlm.errors import error_details, full_traceback
from vlm.ledger import check
from vlm.scope import build_scope_dry, ledger_dedup_summary
from vlm.session import ReadOnlySession, RequestLog

API = "https://www.googleapis.com/drive/v3/files"
BASELINE = {"total_judged": 4372, "campaign_accounted_upper_usd": "12.0885831", "pending": 0,
            "reserved_count": 4508, "legacy_unknown_reserved": 48}
INFO_EXPECT = {"journal_files_reported_by_collector": 1421, "journal_bytes_reported_by_collector": 8050626}
EXPECTED_072B = {
    "072b_prepared_20261107.json": "20877c6bf78faa05cb98af13885f67a269380834712a9ecb07d97e6d405683ac",
    "072b-writer-claim.json": "74d77c062f0842a777c284b1d53655bcf5eda8a0180e977ab1328480f1a93c8d",
    "progress-20261108T084513-ccb4c7da.json": "14569d5680c94ce258ddb859234d846ae5ff8c6f2b7bbfb03868c0f5a9267759",
    "progress-20261108T085010-081cc5b8.json": "70fae472c002edbfe0dde49424679ee0ea0927058dd8d653a10b589461682013",
    "progress-20261108T085511-73d0e5fd.json": "1077a40b7965f54e81552622163d775c794a79640f71d2d7916c6e50e35689ee",
    "progress-20261108T091357-d023d029.json": "40d9cd21dc657df68370bda8c2d3fc36aa299680815e285a7b4faffa353011fe",
}
PINNED_MODULES = ("cold_restore_visual", "deepseek_visual_mixed_7000", "deepseek_visual_resume_runner",
                  "old607_launcher", "prepare_visual_inventory")


def _now():
    return datetime.now(UTC).isoformat()


def _maxrss_mb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:  # noqa: BLE001
        return None


class EventLog:
    """Append-only local JSONL with fsync; mirrors each event to stdout."""

    def __init__(self, path: Path, echo=print):
        self.path, self.echo, self.lock = Path(path), echo, threading.Lock()
        self.phase = "init"

    def write(self, event: str, **fields):
        doc = {"time": _now(), "event": event, "phase": self.phase, "maxrss_mb": _maxrss_mb(), **fields}
        line = json.dumps(doc, ensure_ascii=False, sort_keys=True, default=str)
        with self.lock, open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.echo(line, flush=True) if self.echo is print else self.echo(line)
        return doc


class Watchdog(threading.Thread):
    def __init__(self, log: EventLog, requests: RequestLog, interval=60.0):
        super().__init__(daemon=True)
        self.log, self.requests, self.interval, self.stop = log, requests, interval, threading.Event()

    def run(self):
        while not self.stop.wait(self.interval):
            try:
                summary = self.requests.summary()
                self.log.write("watchdog", requests=summary["requests"], status=summary["status"],
                               rate_limited=summary["rate_limited"])
            except Exception:  # noqa: BLE001 - watchdog must never kill the run
                pass


def verify_code_zip(body: bytes, *, expected_sha: str, restorer_sha: str) -> list[str]:
    check(hashlib.sha256(body).hexdigest() == expected_sha, "Pinned code ZIP SHA differs")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and len(names) <= 32
              and sum(i.file_size for i in z.infolist()) <= 4 * 1024**2
              and all(not n.startswith("/") and ".." not in PurePosixPath(n).parts and "\\" not in n for n in names),
              "Unsafe pinned code ZIP")
        manifest = json.loads(z.read("CODE_SHA256.json"))
        check(set(manifest) == set(names) - {"CODE_SHA256.json"}, "Code manifest incomplete")
        for name, digest in manifest.items():
            check(hashlib.sha256(z.read(name)).hexdigest() == digest, "Code member hash differs")
        check(hashlib.sha256(z.read("cold_restore_visual.py")).hexdigest() == restorer_sha, "Restorer hash differs")
    return names


def import_pinned(body: bytes, workdir: Path = Path("/content")) -> dict:
    check(not any(m in sys.modules for m in PINNED_MODULES + ("data",)), "Fresh runtime required")
    path = workdir / ("cold_" + uuid.uuid4().hex + ".zip")
    with path.open("xb") as handle:
        handle.write(body)
    sys.path.insert(0, str(path))
    import importlib
    modules = {name: importlib.import_module(name) for name in PINNED_MODULES}
    modules["cfi"] = importlib.import_module("data.collect_from_index")
    return modules


def reuse_pinned(body: bytes, workdir: Path = Path("/content"), *, modules_table=None) -> dict:
    """Same-runtime rerun: reuse already imported pinned modules, but only when every one of
    them was loaded from a ZIP whose bytes still hash to the pinned code SHA."""
    table = sys.modules if modules_table is None else modules_table
    digest = hashlib.sha256(body).hexdigest()
    modules, archives = {}, set()
    for name, key in [(n, n) for n in PINNED_MODULES] + [("data.collect_from_index", "cfi")]:
        module = table.get(name)
        check(module is not None, "Pinned module not loaded in this runtime")
        archive = getattr(getattr(module, "__loader__", None), "archive", None)
        check(bool(archive), "Pinned module not loaded from a ZIP")
        archives.add(archive)
        modules[key] = module
    check(len(archives) == 1, "Pinned modules come from different archives")
    check(hashlib.sha256(Path(archives.pop()).read_bytes()).hexdigest() == digest, "Loaded pinned ZIP SHA differs")
    return modules


def encoding_probe(session, identifier: str, size: int, expected_sha: str) -> dict:
    """Read one pinned control file twice through ``response.raw`` (default vs identity)."""
    out = {}
    for mode, headers in (("default", {}), ("identity", {"Accept-Encoding": "identity"})):
        with session.get(API + "/" + identifier, params={"alt": "media"}, headers=headers, timeout=(20, 60),
                         stream=True, allow_redirects=False) as response:
            raw = response.raw.read(size + 1)
            out[mode] = {"status": response.status_code,
                         "content_encoding": response.headers.get("Content-Encoding"),
                         "content_length": response.headers.get("Content-Length"),
                         "raw_bytes": len(raw), "raw_sha_matches": hashlib.sha256(raw).hexdigest() == expected_sha}
    return out


def read_pinned(session, identifier: str, expected_sha: str, maximum: int) -> bytes:
    with session.get(API + "/" + identifier, params={"fields": "id,size,md5Checksum", "supportsAllDrives": "true"},
                     timeout=(20, 60), stream=True, allow_redirects=False) as response:
        check(response.status_code == 200, "Pinned metadata read failed")
        meta = json.loads(response.content)
    check(0 < int(meta["size"]) <= maximum, "Pinned file size invalid")
    with session.get(API + "/" + identifier, params={"alt": "media"}, timeout=(20, 90), stream=True,
                     allow_redirects=False) as response:
        check(response.status_code == 200, "Pinned media read failed")
        body = response.content
    check(len(body) == int(meta["size"]) and hashlib.md5(body).hexdigest() == meta["md5Checksum"],
          "Pinned file integrity failed")
    check(hashlib.sha256(body).hexdigest() == expected_sha, "Pinned SHA256 differs")
    return body


def check_072b_folder(folder: Path) -> dict:
    names = sorted(p.name for p in Path(folder).iterdir() if not p.name.startswith("."))
    actual = {name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() for name in names}
    return {"files": len(actual), "ledger_files": sum(n.startswith("ledger-") for n in names),
            "unchanged": actual == EXPECTED_072B,
            "unexpected": sorted(set(actual) - set(EXPECTED_072B)),
            "missing": sorted(set(EXPECTED_072B) - set(actual)),
            "changed": sorted(n for n in set(actual) & set(EXPECTED_072B) if actual[n] != EXPECTED_072B[n])}


def legacy_population(zip_path: Path, *, zip_sha: str, population_sha: str) -> list:
    body = Path(zip_path).read_bytes()
    check(hashlib.sha256(body).hexdigest() == zip_sha, "072b support ZIP SHA differs")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        raw = z.read("population_meta.json")
    check(hashlib.sha256(raw).hexdigest() == population_sha, "Population metadata SHA differs")
    return json.loads(raw)


def postcheck(runtime: dict, modules: dict, read_session) -> dict:
    """072b ``restore_ledger`` tail, read-only: recount history and reserved identities."""
    restore, mixed = modules["cold_restore_visual"], modules["deepseek_visual_mixed_7000"]
    journal, legacy = runtime["visual_journal"], runtime["visual_legacy"]
    with journal.exclusive():
        upper, reserved, pending, judged = mixed._ledger(journal, legacy)
        docs = {name: json.loads(journal.read(name)) for prefix in ("result-", "checkpoint-", "plan-")
                for name in journal.names(prefix)}
    proof = json.loads(restore._proof_payload(read_session))
    records = list(proof["results"])
    for name, doc in docs.items():
        if name.startswith("result-"):
            records.extend(doc["results"] if "results" in doc else [doc])
    history, duplicates = {}, 0
    for row in records:
        if row["image_sha256"] in history:
            duplicates += 1
        history[row["image_sha256"]] = row
    prior_reserved = set(reserved) | {r["image_sha256"] for r in legacy["selected"]}
    return {
        "ledger_upper_usd": str(upper), "ledger_reserved": len(reserved), "ledger_pending": len(pending),
        "ledger_judged_new": judged, "history_records": len(records), "history_unique": len(history),
        "history_duplicates": duplicates,
        "history_judged": sum(r["status"] == "judged" for r in history.values()),
        "status_counts": dict(Counter(r["status"] for r in history.values())),
        "decision_counts": dict(Counter(r.get("decision", {}).get("decision", "uncertain") for r in history.values())),
        "failure_categories": dict(Counter(r.get("error_category", r.get("error_type", "unknown"))
                                           for r in history.values() if r["status"] != "judged")),
        "prior_reserved_including_legacy": len(prior_reserved),
        "_prior_reserved": prior_reserved,
    }


def run_c4(session, params: dict, *, workdir: Path = Path("/content"), log: EventLog | None = None,
           import_modules=import_pinned, clock=time.monotonic, identity_encoding=True,
           tag="V_c4", probe_pin=None) -> dict:
    log = log or EventLog(workdir / f"{tag}_events.jsonl")
    requests_log = RequestLog(clock)
    ro = ReadOnlySession(session, recorder=requests_log, identity_encoding=identity_encoding)
    report = {"schema": "nova508-vlm-c4-v1", "tag": tag, "started": _now(), "paid_calls": 0, "drive_writes": 0,
              "key_present": False, "identity_encoding": identity_encoding, "phases": {}}
    watchdog = Watchdog(log, requests_log, params.get("watchdog_seconds", 60))
    watchdog.start()
    state = {}

    def phase(name, function):
        log.phase = name
        start = clock()
        log.write("start")
        try:
            value = function()
            report["phases"][name] = {"status": "ok", "seconds": round(clock() - start, 1), "maxrss_mb": _maxrss_mb()}
            log.write("ok", seconds=report["phases"][name]["seconds"])
            return value
        except BaseException as error:
            report["phases"][name] = {"status": "error", "seconds": round(clock() - start, 1),
                                      "maxrss_mb": _maxrss_mb(), **error_details(error, key_present=False),
                                      "traceback": full_traceback(error, key_present=False)}
            log.write("error", **{k: v for k, v in report["phases"][name].items() if k != "traceback"})
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            return None

    try:
        cold = phase("pinned_code", lambda: read_pinned(ro, params["cold_id"], params["cold_sha256"], 1024**2))
        if cold is None:
            return report
        if phase("pinned_verify", lambda: verify_code_zip(cold, expected_sha=params["cold_sha256"],
                                                          restorer_sha=params["restorer_sha256"])) is None:
            return report
        modules = phase("pinned_import", lambda: import_modules(cold, workdir))
        if modules is None:
            return report
        if probe_pin is not None:
            plain = ReadOnlySession(session, recorder=requests_log, identity_encoding=False)
            report["encoding_probe"] = phase("encoding_probe", lambda: encoding_probe(plain, *probe_pin))
        report["folder_072b"] = phase("folder_072b", lambda: check_072b_folder(Path(params["folder_072b"])))
        runtime = {"visual_drive": ro, "cfi": modules["cfi"]}
        restored = phase("restore_visual", lambda: modules["cold_restore_visual"].restore_visual(
            runtime, previous_writer_stopped=True, operator_approved=True))
        if restored is None:
            return report
        report["restore"] = {k: v for k, v in restored.items() if k != "pending_image_sha256"}
        report["baseline_diff"] = {k: {"expected": v, "actual": restored.get(k)}
                                   for k, v in BASELINE.items() if restored.get(k) != v}
        report["info_vs_collector_note"] = {**INFO_EXPECT, "journal_files": restored.get("journal_files"),
                                        "journal_verified_bytes": restored.get("journal_verified_bytes"),
                                        "foreign_files": restored.get("foreign_files")}
        post = phase("postcheck", lambda: postcheck(runtime, modules, ro))
        if post is not None:
            state["prior_reserved"] = post.pop("_prior_reserved")
            report["postcheck"] = post
        if params.get("scope_dry_run", True) and post is not None:
            def scope():
                import csv
                selection = list(csv.DictReader(io.StringIO(read_pinned(
                    ro, params["selection_id"], params["selection_sha256"], 4 * 1024**2).decode())))
                holdout = json.loads(read_pinned(ro, params["holdout_id"], params["holdout_sha256"], 1024**2))
                population = legacy_population(Path(params["legacy_support_zip"]), zip_sha=params["support_sha256"],
                                               population_sha=params["population_sha256"])
                priority, secondary, summary = build_scope_dry(
                    read_session=ro, runtime=runtime, modules=modules, selection=selection, holdout=holdout,
                    population=population, params=params)
                summary["ledger_dedup"] = ledger_dedup_summary(priority, secondary, state["prior_reserved"])
                return summary
            report["scope"] = phase("scope_dry_run", scope)
        return report
    finally:
        watchdog.stop.set()
        report["requests"] = requests_log.summary()
        report["finished"] = _now()
        report["verdict"] = verdict(report)
        body = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1, default=str).encode()
        (workdir / f"{tag}_report.json").write_bytes(body)
        report["report_sha256"] = hashlib.sha256(body).hexdigest()
        log.phase = "done"
        log.write("report", report_sha256=report["report_sha256"], verdict=report["verdict"])


def verdict(report: dict) -> dict:
    phases = report.get("phases", {})
    failed = [n for n, p in phases.items() if p.get("status") == "error"]
    rate = report.get("requests", {}).get("rate_limited", {})
    folder = report.get("folder_072b") or {}
    return {
        "restore_passed": phases.get("restore_visual", {}).get("status") == "ok",
        "baseline_matches": report.get("baseline_diff") == {},
        "history_judged_4372": (report.get("postcheck") or {}).get("history_judged") == 4372,
        "folder_072b_unchanged": bool(folder.get("unchanged")) and folder.get("ledger_files") == 0,
        "rate_limited_seen": bool(rate),
        "failed_phases": failed,
        "ready_for_paid_run": (not failed and report.get("baseline_diff") == {}
                               and (report.get("postcheck") or {}).get("history_judged") == 4372
                               and bool(folder.get("unchanged"))),
    }


def compact(report: dict) -> str:
    lines = [f"C4 verdict: {json.dumps(report.get('verdict'), ensure_ascii=False)}"]
    for name, p in report.get("phases", {}).items():
        extra = "" if p["status"] == "ok" else f" {p.get('error_type')}: {p.get('error_message')} @ {p.get('error_frame')}"
        lines.append(f"  {name}: {p['status']} {p['seconds']}s rss={p['maxrss_mb']}MB{extra}")
    if "restore" in report:
        r = report["restore"]
        lines.append("  restore: judged={total_judged} upper={campaign_accounted_upper_usd} pending={pending} "
                     "reserved={reserved_count} journal_files={journal_files} bytes={journal_verified_bytes}".format(**r))
    if report.get("encoding_probe"):
        lines.append("  encoding_probe: " + json.dumps(report["encoding_probe"], ensure_ascii=False))
    if report.get("baseline_diff"):
        lines.append("  baseline_diff: " + json.dumps(report["baseline_diff"], ensure_ascii=False))
    if report.get("prior_restore"):
        pr = report["prior_restore"]
        lines.append(f"  prior_restore: {pr.get('tag')} sha={str(pr.get('report_sha256'))[:16]} all_passed={pr.get('all_passed')}")
    if report.get("scope"):
        s = report["scope"]
        lines.append("  scope: " + json.dumps({k: s.get(k) for k in (
            "priority_total", "priority_after_protection", "priority_by_split", "priority_by_source",
            "secondary_before_ledger_dedup", "secondary_by_class", "excluded", "ledger_dedup")}, ensure_ascii=False))
        for item in s.get("priority_content_duplicates_excluded") or []:
            lines.append("  priority_dup_excluded: " + json.dumps(item, ensure_ascii=False))
    req = report.get("requests", {})
    lines.append(f"  requests={req.get('requests')} rate_limited={req.get('rate_limited')} retries={req.get('rate_retries')}")
    lines.append(f"  report_sha256={report.get('report_sha256')}")
    return "\n".join(lines)


def rerun_loaded(session, params: dict, *, workdir: Path = Path("/content")) -> dict:
    """C4 r3 scratch path: same Colab runtime, pinned modules reused (hash-checked), identity
    encoding on every read, encoding probe on the old-plan control pin, new local file names."""
    old = sys.modules.get("old607_launcher")
    check(old is not None, "Pinned modules not loaded; use the fresh-runtime notebook")
    return run_c4(session, params, workdir=workdir, import_modules=reuse_pinned, identity_encoding=True,
                  tag="V_c4r3", probe_pin=old.OLD_PLAN)


PRIOR_GATES = ("restore_passed", "baseline_matches", "history_judged_4372", "folder_072b_unchanged")


def prior_restore_evidence(path: Path) -> dict:
    """Read the r3 local report (same runtime) and keep only its restore/baseline gates."""
    body = Path(path).read_bytes()
    prior = json.loads(body)
    gates = {k: bool((prior.get("verdict") or {}).get(k)) for k in PRIOR_GATES}
    return {"report_sha256": hashlib.sha256(body).hexdigest(), "tag": prior.get("tag"), **gates,
            "restore": prior.get("restore"), "all_passed": all(gates.values())}


def flaking_inventory_direct(modules: dict, read_session) -> dict:
    """Same call and checks the restorer uses for the flaking inventory, without replaying the journal."""
    restore = modules["cold_restore_visual"]
    cfi = modules["cfi"]
    inventory = restore.flaking_inventory.build_flaking_visual_inventory(
        cfi.HttpDrive(read_session), backend=cfi, folder_id=restore.COLLECTION_FOLDER,
        plan_sha256=restore.COLLECTION_PLAN_SHA)
    check(bool(inventory["parts"]) and len(inventory["rows"]) == inventory["checkpoint_saved"]
          and all(str(row.get("class_id")) == "303" for row in inventory["rows"]), "Flaking completed inventory differs")
    return inventory


def run_scope_only(session, params: dict, *, workdir: Path = Path("/content"), prior_report: Path | None = None,
                   import_modules=reuse_pinned, inventory_builder=flaking_inventory_direct,
                   scope_builder=build_scope_dry, clock=time.monotonic, tag: str = "V_c4r4") -> dict:
    """C4 r4: scope dry run only, same runtime, no journal replay. Restore/baseline evidence is
    taken from the r3 local report; ledger de-duplication counts are left to the paid notebook."""
    log = EventLog(workdir / f"{tag}_events.jsonl")
    requests_log = RequestLog(clock)
    ro = ReadOnlySession(session, recorder=requests_log, identity_encoding=True)
    report = {"schema": "nova508-vlm-c4-v1", "tag": tag, "mode": "scope_only", "started": _now(), "paid_calls": 0,
              "drive_writes": 0, "key_present": False, "identity_encoding": True, "phases": {}}

    def phase(name, function):
        log.phase = name
        start = clock()
        log.write("start")
        try:
            value = function()
            report["phases"][name] = {"status": "ok", "seconds": round(clock() - start, 1), "maxrss_mb": _maxrss_mb()}
            log.write("ok", seconds=report["phases"][name]["seconds"])
            return value
        except BaseException as error:  # noqa: BLE001 - no key exists in this process
            report["phases"][name] = {"status": "error", "seconds": round(clock() - start, 1),
                                      "maxrss_mb": _maxrss_mb(), **error_details(error, key_present=False),
                                      "traceback": full_traceback(error, key_present=False)}
            log.write("error", **{k: v for k, v in report["phases"][name].items() if k != "traceback"})
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            return None

    try:
        report["prior_restore"] = phase("prior_restore", lambda: prior_restore_evidence(
            prior_report or workdir / "V_c4r3_report.json"))
        cold = phase("pinned_code", lambda: read_pinned(ro, params["cold_id"], params["cold_sha256"], 1024**2))
        if cold is None or phase("pinned_verify", lambda: verify_code_zip(
                cold, expected_sha=params["cold_sha256"], restorer_sha=params["restorer_sha256"])) is None:
            return report
        modules = phase("pinned_import", lambda: import_modules(cold, workdir))
        if modules is None:
            return report
        report["folder_072b"] = phase("folder_072b", lambda: check_072b_folder(Path(params["folder_072b"])))
        inventory = phase("flaking_inventory", lambda: inventory_builder(modules, ro))
        if inventory is None:
            return report

        def scope():
            import csv
            selection = list(csv.DictReader(io.StringIO(read_pinned(
                ro, params["selection_id"], params["selection_sha256"], 4 * 1024**2).decode())))
            holdout = json.loads(read_pinned(ro, params["holdout_id"], params["holdout_sha256"], 1024**2))
            population = legacy_population(Path(params["legacy_support_zip"]), zip_sha=params["support_sha256"],
                                           population_sha=params["population_sha256"])
            runtime = {"cfi": modules["cfi"], "visual_flaking_inventory": inventory}
            _priority, _secondary, summary = scope_builder(
                read_session=ro, runtime=runtime, modules=modules, selection=selection, holdout=holdout,
                population=population, params=params)
            summary["ledger_dedup"] = "deferred_to_paid_notebook_full_restore"
            return summary
        report["scope"] = phase("scope_dry_run", scope)
        return report
    finally:
        report["requests"] = requests_log.summary()
        report["finished"] = _now()
        prior = report.get("prior_restore") or {}
        folder = report.get("folder_072b") or {}
        failed = [n for n, p in report["phases"].items() if p.get("status") == "error"]
        report["verdict"] = {
            "prior_restore_gates_passed": bool(prior.get("all_passed")),
            "folder_072b_unchanged": bool(folder.get("unchanged")) and folder.get("ledger_files") == 0,
            "scope_passed": report["phases"].get("scope_dry_run", {}).get("status") == "ok",
            "failed_phases": failed,
            "ready_for_paid_run": (not failed and bool(prior.get("all_passed")) and bool(folder.get("unchanged"))
                                   and report["phases"].get("scope_dry_run", {}).get("status") == "ok"),
        }
        body = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1, default=str).encode()
        (workdir / f"{tag}_report.json").write_bytes(body)
        report["report_sha256"] = hashlib.sha256(body).hexdigest()
        log.phase = "done"
        log.write("report", report_sha256=report["report_sha256"], verdict=report["verdict"])

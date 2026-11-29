"""V pilot: suitability smoke 20 (072d) + diagnostic label pilot 20 (072c), one Colab runtime.

Two scratch cells, two phases.

* ``PilotRun.prepare()`` — no key, no paid call, no Drive write. Pinned code (hash-checked,
  reused from this runtime when already imported) → 072b folder check → full restore and
  baseline → recount and prior reservations → scope (protected set and the one recorded
  content-duplicate exclusion asserted unchanged) → SHA of every priority engine image (read
  from its allowed ZIP member only) → ledger de-duplication counts → fixed pilot lists.
* ``PilotRun.run_pilot(key)`` — only after the gate and the user's getpass. Fresh price and
  model evidence → old-ledger snapshot recheck → two new folders on the Drive mount → per
  image: reservation (new file, read back) → one call → result (new file). Hard caps:
  20 + 20 calls and US$0.45 pilot spend above the legacy upper bound (combined stop US$45,
  ceiling US$50). No automatic paid retry.

Drive writes go through the Colab Drive mount with O_CREAT|O_EXCL plus SHA readback (gate D5):
no Drive API write, no rclone, no overwrite/rename/delete code path. The key lives only in
``self._key`` during ``run_pilot`` and is dropped in ``finally``; it never enters a document,
event line, exception record or print.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import threading
import time
import zipfile
import zlib
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath

from vlm import diag, diag_table
from vlm.c4 import (
    BASELINE,
    EventLog,
    check_072b_folder,
    import_pinned,
    legacy_population,
    postcheck,
    read_pinned,
    reuse_pinned,
    verify_code_zip,
)
from vlm.errors import error_details, full_traceback
from vlm.ledger import OVER_RESERVATION, Budget, Chain, check, enc, replay, sha
from vlm.scope import ExactRange, _meta, build_scope_dry, norm
from vlm.session import ReadOnlySession, RequestLog

PRICE_URL = "https://api-docs.deepseek.com/quick_start/pricing/"
MODELS_URL = "https://api.deepseek.com/models"
MODEL = "deepseek-flash"
RESPONSE_MODELS = ["deepseek-flash", "DeepSeek-V4.1-Flash-1017"]  # same list as 072b
SELECT_RESERVE = Decimal("0.0098304")   # (8192 x 0.30 + 6144 x 1.20) / 1M
DIAG_RESERVE = Decimal("0.0122880")     # (8192 x 0.30 + 8192 x 1.20) / 1M
CAPS = {"select_calls": 20, "diag_calls": 20, "pilot_usd": "0.45", "combined_stop_usd": "45", "ceiling_usd": "50"}
EXPECTED_PRIORITY = 1849
EXPECTED_EXCLUDED = {"protected_group": 1159, "protected_key": 597, "protected_crc": 1}
EXPECTED_CONTENT_EXCLUSION = {"302_12_SYN-content-overlap.jpg":
                              ["302_19_SYN-protected-overlap.jpg"]}
MAX_IMAGE = 32 * 1024**2
# Fixed before the B2 results (gate 1109 08:36): within the 20-image selection smoke, at most this many
# outputs may end truncated at the pinned 6,144 cap (finish=length, cost known, no judgment, no re-call).
# Any other non-judged selection result still stops the run.
MAX_SELECT_TRUNCATED = 3
# B4 (검증 규칙): a new runtime rebuilds the state from the Drive ledger only. Values fixed from the
# 1109 transcripts (cell A2 lists, B2 r2 stop) before any B4 run; any difference stops before a key.
B4_FOLDERS = {"select": "reference-selection-run", "diag": "reference-diagnostic-run"}
B4_EXPECTED = {"lists_sha256_prefix": "10802ec13c8f09b5", "old_snapshot_sha256_prefix": "ee7efdc3ad1a9ba1",
               "legacy_upper_usd": "12.0885831", "select_events": 33, "select_reserved": 16,
               "select_status": {"judged": 14, "incomplete_no_retry": 1, "uncertain_no_retry": 1},
               "select_upper_usd": "0.0414666", "diag_events": 1, "accounted_upper_usd": "12.1300497"}
# Policy fields that may differ after a freshness refresh; everything else must be identical.
REFRESHABLE = {"sha256", "run_id", "price_evidence", "model_evidence"}
EVIDENCE_STABLE = {"price_evidence": ("url", "input_price_per_million", "output_price_per_million",
                                      "reservation_basis"),
                   "model_evidence": ("model", "available", "image_input_confirmed", "max_effort_confirmed")}


def _truncated(outcome) -> bool:
    return (outcome.get("status") == "incomplete_no_retry" and outcome.get("error_category") == "output_truncated"
            and not outcome.get("halt_campaign") and "observed_cost_upper_usd" in outcome)


def _quantiles(values):
    values = sorted(values)
    if not values:
        return None
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]
    return {"n": len(values), "p50": pick(.5), "p90": pick(.9), "p95": pick(.95), "p99": pick(.99), "max": values[-1]}


def legacy_truncation_stats(journal, proof_payload: bytes, legacy_cap: int = 16384) -> dict:
    """Read-only metadata summary of the restored 072 ledger: output truncation by output cap (call on the
    cell's main thread; the journal refuses other threads).

    Batch results take their policy from the reservation they name; single results from their intent;
    the legacy visual100 proof rows were run at ``legacy_cap``. Truncated = error_category
    ``output_truncated`` or finish_reason ``length``."""
    # The pinned DriveApiJournal only serves names()/read() inside ``exclusive()`` on the thread that
    # entered it (D2 failure 1109 08:45). exclusive() re-lists the folder and checks the owner record;
    # its session is the read-only session, so any write attempt would raise PermissionError.
    with journal.exclusive():
        docs = {name: json.loads(journal.read(name))
                for prefix in ("plan-", "intent-", "result-", "checkpoint-") for name in journal.names(prefix)}
    by_sha = {d["sha256"]: d for d in docs.values() if isinstance(d, dict) and "sha256" in d and "policy" in d}
    groups, unknown = {}, Counter()

    def add(cap, defect, outcome):
        g = groups.setdefault(f"{cap}:{defect}", {"status": Counter(), "truncated": 0, "judged_completion": [],
                                                  "truncated_completion": []})
        g["status"][outcome.get("status", "missing")] += 1
        usage = outcome.get("usage") or {}
        if outcome.get("error_category") == "output_truncated" or outcome.get("finish_reason") == "length":
            g["truncated"] += 1
            if isinstance(usage.get("completion_tokens"), int):
                g["truncated_completion"].append(usage["completion_tokens"])
        elif outcome.get("status") == "judged" and isinstance(usage.get("completion_tokens"), int):
            g["judged_completion"].append(usage["completion_tokens"])

    for name, doc in sorted(docs.items()):
        if not name.startswith("result-") or not isinstance(doc, dict):
            continue
        if "results" in doc:
            policy = (by_sha.get(doc.get("reservation_sha256")) or {}).get("policy")
            outcomes = doc["results"]
        else:
            policy = (docs.get("intent-" + str(doc.get("image_sha256")) + ".json") or {}).get("policy")
            outcomes = [doc]
        if not policy:
            unknown["result_without_policy"] += len(outcomes)
            continue
        for outcome in outcomes:
            add(policy.get("output_cap"), policy.get("defect_class", "scratch"), outcome)
    proof = json.loads(proof_payload)
    for outcome in proof.get("results", []):
        add(legacy_cap, "legacy_visual100", outcome)
    out = {}
    for key, g in sorted(groups.items()):
        n = sum(g["status"].values())
        out[key] = {"outcomes": n, "status": dict(g["status"]), "truncated": g["truncated"],
                    "truncated_rate": round(g["truncated"] / n, 4) if n else None,
                    "judged_completion": _quantiles(g["judged_completion"]),
                    "truncated_completion": _quantiles(g["truncated_completion"])}
        cap = key.split(":")[0]
        if cap.isdigit():
            near = [c for c in g["judged_completion"] if c >= 0.9 * int(cap)]
            out[key]["judged_ge_90pct_cap"] = len(near)
    return {"groups": out, "unknown": dict(unknown), "journal_documents": len(docs)}


def _now():
    return datetime.now(UTC).isoformat()


def caps() -> dict:
    check(Decimal(CAPS["pilot_usd"]) >= CAPS["select_calls"] * SELECT_RESERVE + CAPS["diag_calls"] * DIAG_RESERVE,
          "Pilot cap below the reservations it must cover")
    return dict(CAPS)


def bounded(response, maximum: int) -> bytes:
    check(response.status_code == 200, "Read request failed")
    body = bytearray()
    for piece in response.iter_content(65536):
        body.extend(piece)
        check(len(body) <= maximum, "Read byte limit exceeded")
    return bytes(body)


def priority_internal_duplicates(priority):
    """Same content (SHA) twice inside the priority scope: keep one, exclude and record the rest.

    Keeper order is fixed before looking at results: train before val, collected before engine,
    then image key. Protected data is not involved here (it was excluded by the scope gate)."""
    order = sorted(priority, key=lambda r: (r["split"] != "train", r["source_kind"] != "collected",
                                            norm(r["image_key"])))
    keeper, drop, excluded = {}, set(), []
    for row in order:
        digest = row["image_sha256"]
        check(bool(digest), "Priority SHA missing")
        first = keeper.get(digest)
        if first is None:
            keeper[digest] = row
            continue
        drop.add(id(row))
        excluded.append({
            "image_key": row["image_key"], "split": row["split"], "group_id": row["group_id"],
            "source_kind": row["source_kind"], "image_sha256": digest, "crc32": row.get("crc32", ""),
            "source_bytes": row.get("source_bytes"), "kept_image_key": first["image_key"],
            "kept_split": first["split"], "kept_group_id": first["group_id"],
            "kept_source_kind": first["source_kind"], "same_group": first["group_id"] == row["group_id"],
            "train_val_cross": {first["split"], row["split"]} == {"train", "val"}})
    kept = [r for r in priority if id(r) not in drop]
    check(len(kept) + len(excluded) == len(priority), "Priority partition lost rows")
    return kept, excluded


class Watchdog(threading.Thread):
    def __init__(self, log: EventLog, status, interval=60.0):
        super().__init__(daemon=True)
        self.log, self.status, self.interval, self.stop = log, status, interval, threading.Event()

    def run(self):
        while not self.stop.wait(self.interval):
            try:
                self.log.write("watchdog", **self.status())
            except Exception:  # noqa: BLE001,S110 - the watchdog must never stop the run
                pass


class MountFolder:
    """Create-only folder on the Drive mount. ``create`` never overwrites (O_EXCL) and re-reads."""

    def __init__(self, path: Path):
        self.path = Path(path)
        check(self.path.is_dir(), "Output folder missing")
        self.created = []

    @classmethod
    def new(cls, parent: Path, name: str) -> MountFolder:
        parent = Path(parent)
        check(parent.is_dir() and "/" not in name and name not in ("", ".", ".."), "Invalid output folder")
        os.mkdir(parent / name)  # FileExistsError when it exists: never reuse a folder
        return cls(parent / name)

    def create(self, name: str, body: bytes) -> dict:
        check("/" not in name and isinstance(body, bytes) and 0 < len(body) <= MAX_IMAGE, "Invalid output file")
        target = self.path / name
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        check(sha(target.read_bytes()) == sha(body), "Readback SHA differs after create")
        receipt = {"name": name, "sha256": sha(body), "bytes": len(body)}
        self.created.append(receipt)
        return receipt


class PilotRun:
    def __init__(self, session, params: dict, *, workdir: Path = Path("/content"), modules=None,
                 transport=None, clock=time.monotonic, echo=print, watchdog_seconds=60.0, modules_table=None,
                 prep_name="V_pilot_prep.json", report_name="V_pilot_report.json"):
        self.session, self.p, self.workdir, self.clock = session, params, Path(workdir), clock
        self.requests = RequestLog(clock)
        self.ro = ReadOnlySession(session, recorder=self.requests, identity_encoding=True)
        self.log = EventLog(self.workdir / "V_pilot_events.jsonl", echo=echo)
        self.modules, self.modules_table = modules, modules_table
        self.transport = transport
        self.watchdog_seconds = watchdog_seconds
        self.prep_name, self.report_name = prep_name, report_name
        self.prepared = self.dedup_done = self.ran = False
        self.budget = None
        self.state = {"phase": "init", "select_calls": 0, "diag_calls": 0}
        self._key = None
        self.report = {"schema": "nova508-vlm-pilot-v1", "started": _now(), "phases": {}, "caps": caps(),
                       "paid_calls": 0, "protected_images_opened": 0, "protected_images_sent": 0}

    # ------------------------------------------------------------------ helpers
    def _status(self):
        s = self.requests.summary()
        out = {"select_calls": self.state["select_calls"], "diag_calls": self.state["diag_calls"],
               "requests": s["requests"], "rate_limited": s["rate_limited"]}
        if self.budget is not None:
            out["accounted_upper_usd"] = str(self.budget.total_upper())
        return out

    def _phase(self, name, function):
        self.state["phase"] = self.log.phase = name
        start = self.clock()
        self.log.write("start")
        try:
            value = function()
        except BaseException as error:
            key_present = self._key is not None
            details = error_details(error, key_present=key_present, secrets=(self._key,) if key_present else ())
            self.report["phases"][name] = {"status": "error", "seconds": round(self.clock() - start, 1), **details,
                                           "traceback": full_traceback(error, key_present=key_present)}
            self.log.write("error", **details)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError(f"V pilot stopped at {name}; no automatic paid retry") from None
        self.report["phases"][name] = {"status": "ok", "seconds": round(self.clock() - start, 1)}
        self.log.write("ok", seconds=self.report["phases"][name]["seconds"])
        return value

    def _with_watchdog(self, function):
        dog = Watchdog(self.log, self._status, self.watchdog_seconds)
        dog.start()
        try:
            return function()
        finally:
            dog.stop.set()

    def _save_local(self, name):
        body = json.dumps(self.report, ensure_ascii=False, sort_keys=True, indent=1, default=str).encode()
        (self.workdir / name).write_bytes(body)
        return sha(body)

    # ------------------------------------------------------------------ prepare (no key)
    def prepare(self) -> str:
        check(not self.prepared, "Already prepared in this object")
        try:
            return self._with_watchdog(self._prepare)
        finally:
            self.report["requests"] = self.requests.summary()
            self.report["prep_sha256"] = self._save_local(self.prep_name)

    def resume_prepare(self, old) -> str:
        """Same runtime, after a prepare() that failed *after* restore/postcheck/scope succeeded:
        adopt that object's verified state (no second 22-minute restore), re-verify what is cheap
        (pinned modules, 072b folder, old-ledger snapshot, engine ZIP metadata, scope summary,
        protected checks), then run the remaining phases. No key, no paid call, no Drive write."""
        check(not self.prepared and not old.prepared and not old.ran and old._key is None, "Resume state invalid")
        check(all(old.report["phases"].get(n, {}).get("status") == "ok"
                   for n in ("restore_visual", "postcheck", "scope")), "Prior restore/postcheck/scope not ok")
        self.report["resumed_from"] = {"prep_sha256": old.report.get("prep_sha256"), "phases": old.report["phases"]}
        try:
            return self._with_watchdog(lambda: self._resume(old))
        finally:
            self.report["requests"] = self.requests.summary()
            self.report["prep_sha256"] = self._save_local(self.prep_name)

    def _resume(self, old):
        cold = self._phase("pinned_code", lambda: read_pinned(self.ro, self.p["cold_id"], self.p["cold_sha256"], 1024**2))
        self._phase("pinned_verify", lambda: verify_code_zip(cold, expected_sha=self.p["cold_sha256"],
                                                             restorer_sha=self.p["restorer_sha256"]))
        modules = self._phase("pinned_import", lambda: reuse_pinned(cold, self.workdir, modules_table=self.modules_table))
        check(all(modules[k] is old.modules[k] for k in modules), "Prior object used different pinned modules")
        self.modules = modules
        self._phase("folder_072b", self._folder_072b)
        self._phase("adopt", lambda: self._adopt(old))
        self._phase("old_snapshot", lambda: check(
            self.modules["cold_restore_visual"]._snapshot(self.ro) == self.old_snapshot,
            "Prior writer changed the old ledger"))
        self._phase("engine_source", self._engine_source)
        self._phase("engine_sha", self._engine_sha)
        self._phase("priority_dedup", self._priority_dedup)
        self._phase("ledger_dedup", self._dedup)
        self._phase("pilot_lists", self._pilot_lists)
        self.prepared = True
        return self.summary_prepare()

    def _adopt(self, old):
        restored = old.report["restore"]
        check(all(restored.get(k) == v for k, v in BASELINE.items()), "Prior baseline differs")
        check(old.report["postcheck"]["history_judged"] == 4372, "Prior recount differs")
        self._check_scope_summary(old.report["scope"])
        for name in ("runtime", "legacy_upper", "prior_reserved", "old_snapshot", "selection", "priority",
                     "secondary", "blocked_sha", "engine_info", "engine_members"):
            setattr(self, name, getattr(old, name))
        self.priority = [dict(r) for r in self.priority]
        check(len(self.priority) == EXPECTED_PRIORITY, "Prior priority size differs")
        protected = {norm(r["image_key"]) for r in self.selection if r["split"] in ("test", "holdout")}
        check(not any(norm(r["image_key"]) in protected for r in self.priority), "Protected key in priority")
        for row in self.priority:
            digest = row.get("image_sha256", "")
            check(digest == "" or (len(digest) == 64 and digest not in self.blocked_sha), "Prior SHA invalid")
        check(sha(enc(self.old_snapshot)) == old.report["postcheck"]["old_snapshot_sha256"], "Prior snapshot differs")
        self.allowed = {norm(r["image_key"]) for r in self.priority}
        for key in ("restore", "postcheck", "scope", "folder_072b"):
            self.report.setdefault(key, old.report[key])
        self.report["adopted"] = {"priority": len(self.priority),
                                  "engine_hashed_before": sum(bool(r.get("image_sha256")) for r in self.priority
                                                              if r["source_kind"] == "engine")}

    def _engine_source(self):
        check(_meta(self.ro, self.p["engine_zip_id"]) == self.engine_info, "Engine source changed")
        self.engine_zip = zipfile.ZipFile(ExactRange(self.ro, self.engine_info))

    def _modules(self, cold):
        table = sys.modules if self.modules_table is None else self.modules_table
        if self.modules is not None:
            return self.modules
        if "cold_restore_visual" in table:
            return reuse_pinned(cold, self.workdir, modules_table=self.modules_table)
        return import_pinned(cold, self.workdir)

    def _prepare(self):
        cold = self._phase("pinned_code", lambda: read_pinned(self.ro, self.p["cold_id"], self.p["cold_sha256"], 1024**2))
        self._phase("pinned_verify", lambda: verify_code_zip(cold, expected_sha=self.p["cold_sha256"],
                                                             restorer_sha=self.p["restorer_sha256"]))
        self.modules = self._phase("pinned_import", lambda: self._modules(cold))
        self._phase("folder_072b", self._folder_072b)
        self.runtime = {"visual_drive": self.ro, "cfi": self.modules["cfi"]}
        self._phase("restore_visual", self._restore)
        self._phase("postcheck", self._postcheck)
        self._phase("scope", self._scope)
        self._phase("engine_sha", self._engine_sha)
        self._phase("priority_dedup", self._priority_dedup)
        self._phase("ledger_dedup", self._dedup)
        self._phase("pilot_lists", self._pilot_lists)
        self.prepared = True
        return self.summary_prepare()

    def _folder_072b(self):
        folder = check_072b_folder(Path(self.p["folder_072b"]))
        check(folder["unchanged"] and folder["ledger_files"] == 0, "072b folder changed")
        self.report["folder_072b"] = folder

    def _restore(self):
        restored = self.modules["cold_restore_visual"].restore_visual(
            self.runtime, previous_writer_stopped=True, operator_approved=True)
        diff = {k: (v, restored.get(k)) for k, v in BASELINE.items() if restored.get(k) != v}
        check(not diff, "Legacy baseline differs: " + json.dumps(diff, default=str))
        check(not restored.get("systemic_stop") and not restored.get("budget_exhausted"), "Legacy stop condition")
        self.legacy_upper = Decimal(restored["campaign_accounted_upper_usd"])
        self.report["restore"] = {k: v for k, v in restored.items() if k != "pending_image_sha256"}

    def _postcheck(self):
        post = postcheck(self.runtime, self.modules, self.ro)
        check(post["history_judged"] == 4372, "Historical recount differs")
        self.prior_reserved = post.pop("_prior_reserved")
        self.old_snapshot = self.modules["cold_restore_visual"]._snapshot(self.ro)
        post["old_snapshot_sha256"] = sha(enc(self.old_snapshot))
        self.report["postcheck"] = post

    def _scope(self):
        self.selection = list(csv.DictReader(io.StringIO(read_pinned(
            self.ro, self.p["selection_id"], self.p["selection_sha256"], 4 * 1024**2).decode())))
        holdout = json.loads(read_pinned(self.ro, self.p["holdout_id"], self.p["holdout_sha256"], 1024**2))
        population = legacy_population(Path(self.p["legacy_support_zip"]), zip_sha=self.p["support_sha256"],
                                       population_sha=self.p["population_sha256"])
        priority, secondary, summary, context = build_scope_dry(
            read_session=self.ro, runtime=self.runtime, modules=self.modules, selection=self.selection,
            holdout=holdout, population=population, params=self.p, return_context=True)
        self._check_scope_summary(summary)
        protected = {norm(r["image_key"]) for r in self.selection if r["split"] in ("test", "holdout")}
        check(not any(norm(r["image_key"]) in protected for r in priority), "Protected key in priority")
        self.priority, self.secondary = priority, secondary
        self.blocked_sha = context["blocked_sha"]
        self.engine_info = context["engine_info"]
        self.engine_members = context["engine_members"]
        self.engine_zip = zipfile.ZipFile(ExactRange(self.ro, self.engine_info))
        self.allowed = {norm(r["image_key"]) for r in priority}
        self.report["scope"] = summary

    @staticmethod
    def _check_scope_summary(summary):
        excluded = {i["image_key"]: [o["image_key"] for o in i["protected"]]
                    for i in summary["priority_content_duplicates_excluded"]}
        check(summary["priority_total"] == 1850 and summary["priority_after_protection"] == EXPECTED_PRIORITY
              and excluded == EXPECTED_CONTENT_EXCLUSION and summary["excluded"] == EXPECTED_EXCLUDED,
              "Protected set or recorded exclusion changed")

    def load_original(self, row) -> bytes:
        """Allowed priority rows only; protected keys/content are refused before or after the read."""
        check(norm(row["image_key"]) in self.allowed, "Image outside allowed scope")
        if row["source_kind"] == "engine":
            check(_meta(self.ro, self.p["engine_zip_id"]) == self.engine_info, "Engine source changed")
            entry = self.engine_members[norm(row["image_key"])]
            check(entry.filename == row["member"] and 0 < entry.file_size <= MAX_IMAGE, "Engine member differs")
            with self.engine_zip.open(entry) as handle:
                body = handle.read(MAX_IMAGE + 1)
            check(_meta(self.ro, self.p["engine_zip_id"]) == self.engine_info, "Engine source changed during read")
        else:
            before = _meta(self.ro, row["collected_zip_id"])
            check(int(before["size"]) == int(row["collected_zip_bytes"]), "Collected source size changed")
            with zipfile.ZipFile(ExactRange(self.ro, before)) as archive:  # exact ranges: no neighbour prefetch
                entry = archive.getinfo(row["raw_path"])
                check(0 < entry.file_size <= MAX_IMAGE and not entry.flag_bits & 1
                      and row["raw_path"].startswith("raw/") and ".." not in PurePosixPath(row["raw_path"]).parts,
                      "Unsafe collected member")
                with archive.open(entry) as handle:
                    body = handle.read(MAX_IMAGE + 1)
            check(_meta(self.ro, row["collected_zip_id"]) == before, "Collected source changed during read")
        check(len(body) == int(row["source_bytes"]) and f"{zlib.crc32(body):08x}" == str(row["crc32"]).lower(),
              "Image size/CRC differs")
        check(not row.get("image_sha256") or sha(body) == row["image_sha256"], "Image SHA differs")
        check(sha(body) not in self.blocked_sha, "Protected content SHA blocked")
        return body

    def _engine_sha(self):
        rows = [r for r in self.priority if r["source_kind"] == "engine"]
        todo = [r for r in rows if not r.get("image_sha256")]  # resume: rows hashed in this runtime are kept
        for index, row in enumerate(todo, 1):
            row["image_sha256"] = sha(self.load_original(row))
            if index % 50 == 0:
                self.log.write("progress", hashed=index, of=len(todo))
        check(all(r.get("image_sha256") for r in self.priority), "Priority SHA missing")
        check(not any(r["image_sha256"] in self.blocked_sha for r in self.priority), "Protected content SHA blocked")
        self.report["engine_sha"] = {"engine_rows": len(rows), "hashed_now": len(todo),
                                     "reused": len(rows) - len(todo), "protected_sha_hits": 0}

    def _priority_dedup(self):
        kept, excluded = priority_internal_duplicates(self.priority)
        self.priority = kept
        self.allowed = {norm(r["image_key"]) for r in kept}
        self.report["priority_internal_duplicates_excluded"] = excluded
        self.report["priority_after_internal_dedup"] = len(kept)
        self.report["priority_internal_train_val_cross"] = sum(e["train_val_cross"] for e in excluded)

    def _dedup(self):
        reserved = [r for r in self.priority if r["image_sha256"] in self.prior_reserved]
        self.report["ledger_dedup"] = {
            "priority_rows": len(self.priority), "priority_already_reserved": len(reserved),
            "priority_unreserved": len(self.priority) - len(reserved),
            "already_reserved_by_split": dict(sorted(Counter(r["split"] for r in reserved).items())),
            "already_reserved_by_source": dict(sorted(Counter(r["source_kind"] for r in reserved).items())),
            "secondary_rows": len(self.secondary),
            "secondary_already_reserved": sum(bool(r.get("image_sha256")) and r["image_sha256"] in self.prior_reserved
                                              for r in self.secondary),
            "secondary_sha_unknown": sum(not r.get("image_sha256") for r in self.secondary),
            "prior_reserved_including_legacy": len(self.prior_reserved)}
        self.dedup_done = True

    def _pilot_lists(self):
        ordered = sorted(self.priority, key=lambda r: (r["split"] != "train", r["image_key"]))
        self.select_rows = [r for r in ordered if r["image_sha256"] not in self.prior_reserved][:CAPS["select_calls"]]
        check(len(self.select_rows) == CAPS["select_calls"], "Fewer than 20 unreserved priority images")
        annotations = self._annotations()
        frames = {r["image_key"]: (int(r["width"]), int(r["height"])) for r in self.selection}
        candidates, skipped = [], Counter()
        for row in self.priority:
            if row["split"] != "train":
                continue
            if row["image_key"] not in annotations:
                skipped["no_annotation"] += 1
                continue
            width, height = frames[row["image_key"]]
            try:
                boxes = diag.boxes_from_annotations(annotations[row["image_key"]], width, height)
            except ValueError:
                skipped["box_outside_frame"] += 1
                continue
            candidates.append(dict(row, boxes=boxes, label_width=width, label_height=height))
        self.diag_rows = diag.pilot_sample(candidates, n=CAPS["diag_calls"])
        self.report["pilot_lists"] = {
            "select": [{k: r[k] for k in ("image_key", "split", "source_kind", "image_sha256")} for r in self.select_rows],
            "diag": [{k: r[k] for k in ("image_key", "split", "source_kind", "bucket", "image_sha256")}
                     for r in self.diag_rows],
            "diag_candidates": len(candidates), "diag_skipped": dict(skipped),
            "prompt_sha256": sha(diag.prompt_bytes())}
        self.report["pilot_lists"]["sha256"] = sha(enc(self.report["pilot_lists"]))

    def _annotations(self):
        body = Path(self.p["annotations_path"]).read_bytes()
        check(sha(body) == self.p["annotations_sha256"], "Annotations SHA differs")
        out = {}
        for line in body.splitlines():
            item = json.loads(line)
            if norm(item["image_key"]) in self.allowed:  # protected rows are dropped on read
                out.setdefault(item["image_key"], []).append(item)
        return out

    def summary_prepare(self) -> str:
        restore, scope = self.report["restore"], self.report["scope"]
        lists = self.report["pilot_lists"]
        lines = [
            "V pilot prepare: OK (키 0 · 결제 0 · Drive 쓰기 0)",
            (f"  restore: judged={restore['total_judged']} upper={restore['campaign_accounted_upper_usd']}"
             f" snapshot={self.report['postcheck']['old_snapshot_sha256'][:16]}"),
            (f"  scope: priority={scope['priority_after_protection']} excluded={json.dumps(scope['excluded'])}"
             f" content_dup={list(EXPECTED_CONTENT_EXCLUSION)}"),
            (f"  priority_internal_dup: after={self.report['priority_after_internal_dedup']} excluded="
             + json.dumps([{k: e[k] for k in ("image_key", "split", "kept_image_key", "kept_split", "same_group",
                                              "train_val_cross")}
                           for e in self.report["priority_internal_duplicates_excluded"]], ensure_ascii=False)),
            "  ledger_dedup: " + json.dumps(self.report["ledger_dedup"], ensure_ascii=False),
            (f"  pilot: select={len(self.select_rows)} diag={len(self.diag_rows)}"
             f" candidates={lists['diag_candidates']} skipped={lists['diag_skipped']}"
             f" lists_sha={lists['sha256'][:16]}"),
            "  caps: " + json.dumps(caps(), ensure_ascii=False),
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------ paid pilot (key)
    def run_pilot(self, key: str, *, policy_fetcher=None) -> str:
        check(self.prepared and self.dedup_done, "prepare() must finish before any paid call")
        check(not self.ran, "Pilot already ran in this object; no automatic paid retry")
        check(isinstance(key, str) and bool(key.strip()), "Empty provider key")
        self.ran = True
        self._key = key.strip()
        try:
            return self._with_watchdog(lambda: self._run(policy_fetcher))
        finally:
            self._key = None
            self._write_diag_jsonl()
            self.report["finished"] = _now()
            self.report["requests"] = self.requests.summary()
            self.report["pilot_summary"] = self._pilot_summary()
            self.report["pilot_sha256"] = self._save_local(self.report_name)

    def continue_pilot(self, old, key: str) -> str:
        """B2: same runtime, after the cell-B object stopped inside the selection smoke. Adopts its
        prepared lists, policies, folders and persisted ledger (re-read and replayed), then resumes:
        remaining selection rows (already reserved rows are never called again) → diagnostic pilot.
        Caps are cumulative over both objects (20 + 20 calls, US$0.45 above the legacy upper)."""
        return self._resume_paid(old, key, select=True)

    def diag_only_pilot(self, old, key: str) -> str:
        """B3 (decision 1109 09:33): the selection smoke is closed where the prior object stopped. The
        remaining selection rows are never called; the closure is recorded (report + a create-only
        ``closure-select-v1.json`` next to the selection ledger), then only the 20-image diagnostic pilot
        runs. Same adoption checks and cumulative caps as B2."""
        return self._resume_paid(old, key, select=False)

    def _resume_paid(self, old, key: str, *, select: bool) -> str:
        check(not self.prepared and not self.ran, "Fresh object required")
        check(old.prepared and old.ran and old._key is None and old.budget is not None, "Prior paid object invalid")
        phases = old.report["phases"]
        check(phases.get("select_smoke", {}).get("status") == "error" and "diag_pilot" not in phases,
              "Prior object did not stop inside the selection smoke")
        check(isinstance(key, str) and bool(key.strip()), "Empty provider key")
        self.ran = True
        self.report["continued_from"] = {"pilot_sha256": old.report.get("pilot_sha256"), "phases": phases,
                                         "paid_calls": old.report["paid_calls"],
                                         "chain": [*old.report.get("continued_from", {}).get("chain", []),
                                                   old.report.get("pilot_sha256")]}
        self._key = key.strip()
        try:
            return self._with_watchdog(lambda: self._continue(old, select=select))
        finally:
            self._key = None
            self._write_diag_jsonl()
            self.report["finished"] = _now()
            self.report["requests"] = self.requests.summary()
            self.report["pilot_summary"] = self._pilot_summary()
            self.report["pilot_sha256"] = self._save_local(self.report_name)

    def _continue(self, old, *, select: bool = True):
        self._phase("adopt_paid", lambda: self._adopt_paid(old))
        self._phase("old_snapshot", lambda: check(
            self.modules["cold_restore_visual"]._snapshot(self.ro) == self.old_snapshot,
            "Prior writer changed the old ledger"))
        self._phase("engine_source", self._engine_source)
        self._phase("select_smoke" if select else "select_closed", self._select_smoke if select else self._close_select)
        self._phase("diag_pilot", self._diag_pilot)
        self._phase("readback", self._readback)
        return self.summary_pilot()

    def _adopt_paid(self, old):
        for name in ("modules", "runtime", "legacy_upper", "prior_reserved", "old_snapshot", "selection", "priority",
                     "secondary", "blocked_sha", "engine_info", "engine_members", "allowed", "select_rows",
                     "diag_rows", "policies", "out_select", "out_diag", "budget"):
            setattr(self, name, getattr(old, name))
        for key in ("restore", "postcheck", "scope", "folder_072b", "ledger_dedup", "pilot_lists", "prep_sha256",
                    "folders", "priority_internal_duplicates_excluded", "priority_after_internal_dedup"):
            if key in old.report:
                self.report[key] = old.report[key]
        self.prepared = self.dedup_done = True
        self.report["paid_calls"] = old.report["paid_calls"]
        self.state.update(select_calls=old.state["select_calls"], diag_calls=old.state["diag_calls"])
        check(not self.budget.stopped, "Prior budget stopped")
        check(self.report["pilot_lists"]["sha256"] == sha(enc({k: v for k, v in self.report["pilot_lists"].items()
                                                               if k != "sha256"})), "Pilot lists changed")
        self.modules["deepseek_visual_mixed_7000"].validate_policy(self.policies["scratch"])  # 24 h freshness
        self.modules["deepseek_visual_resume_runner"].verify_sealed(self.policies["diag"])
        check(self.policies["diag"]["prompt_sha256"] == sha(diag.prompt_bytes()), "Prompt changed")
        self._readback()  # persisted chains == in-memory chains, replayable
        sel, dg = self.budget.chains["select"].state(), self.budget.chains["diag"].state()
        check(not sel.pending and not dg.pending, "Pending reservation in prior ledger")
        check(len(sel.reserved) == self.state["select_calls"] == old.report["paid_calls"] and not dg.reserved,
              "Prior call counts differ from the ledger")
        for name in ("select", "diag"):
            baseline = self.budget.chains[name].events[0]
            check(baseline["kind"] == "baseline" and baseline["lists_sha256"] == self.report["pilot_lists"]["sha256"]
                  and baseline["policy"]["sha256"] == self.policies["scratch" if name == "select" else "diag"]["sha256"],
                  "Ledger baseline differs")
        self.report["adopted_paid"] = {"select_done": len(sel.outcomes), "accounted_upper_usd": str(self.budget.total_upper()),
                                       "truncated": sum(_truncated(e["outcome"]) for e in sel.outcomes.values())}

    def _run(self, policy_fetcher):
        self.policies = self._phase("policies", lambda: (policy_fetcher or self._fresh_policies)())
        self._phase("old_snapshot", lambda: check(
            self.modules["cold_restore_visual"]._snapshot(self.ro) == self.old_snapshot,
            "Prior writer changed the old ledger"))
        self._phase("folders", self._folders)
        self._phase("select_smoke", self._select_smoke)
        self._phase("diag_pilot", self._diag_pilot)
        self._phase("readback", self._readback)
        return self.summary_pilot()

    def _folders(self):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        parent = Path(self.p["colab_vlm_dir"])
        self.out_select = MountFolder.new(parent, f"072d-select-{stamp}")
        self.out_diag = MountFolder.new(parent, f"072c-diag-{stamp}")
        chains = {"select": Chain("select", "072d", SELECT_RESERVE, self.out_select.create),
                  "diag": Chain("diag", "072c", DIAG_RESERVE, self.out_diag.create)}
        stop = min(Decimal(CAPS["combined_stop_usd"]), self.legacy_upper + Decimal(CAPS["pilot_usd"]))
        self.budget = Budget(legacy_upper=self.legacy_upper, stop=stop, ceiling=Decimal(CAPS["ceiling_usd"]),
                             chains=chains)
        common = {"legacy_upper_usd": str(self.legacy_upper), "stop_usd": str(stop), "caps": caps(),
                  "prep_sha256": self.report["prep_sha256"], "lists_sha256": self.report["pilot_lists"]["sha256"],
                  "old_snapshot_sha256": self.report["postcheck"]["old_snapshot_sha256"]}
        chains["select"].append("baseline", policy=self.policies["scratch"], **common)
        chains["diag"].append("baseline", policy=self.policies["diag"], **common)
        self.report["folders"] = {"select": self.out_select.path.name, "diag": self.out_diag.path.name}

    def _fresh_policies(self):
        raw = self._price_page()
        modelraw = self._model_list()
        return self.make_policies(raw, modelraw, datetime.now(UTC))

    @staticmethod
    def _price_page() -> bytes:
        """Official pricing page (no key). Stops when the column identity or the peak prices changed."""
        import requests
        from bs4 import BeautifulSoup
        with requests.Session() as s:
            s.trust_env = False
            with s.get(PRICE_URL, timeout=(20, 60), stream=True, allow_redirects=False) as response:
                raw = bounded(response, 2 * 1024**2)
        table = BeautifulSoup(raw.decode("utf-8"), "html.parser").find("table")
        rows = [[x.get_text(" ", strip=True) for x in tr.find_all(["td", "th"])] for tr in table.find_all("tr")]
        check(rows[0][1].startswith(MODEL), "Pricing column identity changed")
        context, prices = None, {}
        for row in rows:
            if any("CACHE MISS" in v for v in row):
                context = "input"
            elif any("1M OUTPUT TOKENS" in v for v in row):
                context = "output"
            if row[0] == "PEAK" and context:
                prices[context] = Decimal(row[1].removeprefix("$"))
        check(prices == {"input": Decimal(".30"), "output": Decimal("1.20")}, "Official prices changed")
        return raw

    def _model_list(self) -> bytes:
        """/models with the key (no billing): model present, image input, max effort, output cap."""
        import requests
        with requests.Session() as s:
            s.trust_env = False
            with s.get(MODELS_URL, headers={"Authorization": "Bearer " + self._key}, timeout=(20, 60),
                       stream=True, allow_redirects=False) as response:
                modelraw = bounded(response, 2 * 1024**2)
        matches = [x for x in json.loads(modelraw)["data"] if x.get("id") == MODEL]
        check(len(matches) == 1 and "image" in matches[0].get("input_modalities", [])
              and "max" in matches[0].get("effort", {}).get("supported_levels", [])
              and matches[0].get("max_output_tokens", 0) >= diag.DIAG_OUTPUT_CAP, "Model capabilities not confirmed")
        return modelraw

    def make_policies(self, price_page: bytes, model_list: bytes, now) -> dict:
        mixed, runner = self.modules["deepseek_visual_mixed_7000"], self.modules["deepseek_visual_resume_runner"]
        price = {"url": PRICE_URL, "checked_at": now.isoformat(), "input_price_per_million": "0.30",
                 "output_price_per_million": "1.20", "page_sha256": sha(price_page),
                 "reservation_basis": "peak_no_cache_discount"}
        price["sha256"] = mixed.resume.digest(price)
        model = {"sha256": sha(model_list), "checked_at": now.isoformat(), "model": MODEL, "available": True,
                 "image_input_confirmed": True, "max_effort_confirmed": True}
        scratch = mixed.make_policy(defect_class="scratch", run_id="NOVA508-072d-scratch-" + now.strftime("%Y%m%d"),
                                    revision="072d-priority-protected-6144-max-v1", model=MODEL,
                                    response_models=RESPONSE_MODELS, input_price_per_million="0.30",
                                    output_price_per_million="1.20", price_evidence=price, model_evidence=model,
                                    output_cap=6144, now=now)
        check(runner.cost(scratch, scratch["input_cap"], scratch["output_cap"]) == SELECT_RESERVE,
              "Selection reservation basis differs")
        diag_policy = runner.sealed({
            "run_id": "NOVA508-072c-diag-" + now.strftime("%Y%m%d"), "model": MODEL, "response_models": RESPONSE_MODELS,
            "input_cap": diag.DIAG_INPUT_CAP, "output_cap": diag.DIAG_OUTPUT_CAP, "reasoning_effort": "max",
            "input_price_per_million": "0.30", "output_price_per_million": "1.20", "reserve_usd": str(DIAG_RESERVE),
            "prompt_id": diag.PROMPT_ID, "prompt_sha256": sha(diag.prompt_bytes()), "conditioned_on_gt": True,
            "price_evidence": price, "model_evidence": model})
        check(runner.cost(diag_policy, diag.DIAG_INPUT_CAP, diag.DIAG_OUTPUT_CAP) == DIAG_RESERVE,
              "Diagnostic reservation basis differs")
        return {"scratch": scratch, "diag": diag_policy}

    def _call(self, payload):
        self.report["paid_calls"] += 1
        transport = self.transport or self.modules["deepseek_visual_resume_runner"].post_once
        return transport(self._key, payload)

    def _select_smoke(self):
        mixed, runner = self.modules["deepseek_visual_mixed_7000"], self.modules["deepseek_visual_resume_runner"]
        policy = self.policies["scratch"]
        for row in self.select_rows:
            if row["image_sha256"] in self.budget.chains["select"].state().reserved:
                continue  # already called (B2 resume): never call the same image again
            check(self.state["select_calls"] < CAPS["select_calls"], "Selection call cap reached")
            check(row["image_sha256"] not in self.prior_reserved, "Prior reservation must not be called")
            original = self.load_original(row)
            jpeg = runner.prepare_jpeg(original, row["image_sha256"])
            del original
            mixed.validate_policy(policy)
            reservation = self.budget.reserve("select", row["image_sha256"], image_key=row["image_key"],
                                              split=row["split"], group_id=row["group_id"], stage="pilot_select",
                                              sent_image_sha256=sha(jpeg), policy_sha256=policy["sha256"])
            check(reservation is not None, "Pilot budget stop before 20 selection calls")
            intent = {"image_sha256": row["image_sha256"], "sample_id": row.get("sample_id", row["image_key"]),
                      "sent_image_sha256": sha(jpeg), "policy": policy}
            self.state["select_calls"] += 1
            response = None
            try:
                response = self._call(mixed._payload(policy, jpeg))
                outcome = mixed._outcome(response, intent)
                if outcome["status"] == "judged" and any(outcome["usage"][k] <= 0
                                                         for k in ("prompt_tokens", "completion_tokens")):
                    outcome.update(status="uncertain_no_retry", error_category="invalid_zero_usage")
                    outcome.pop("decision", None)
            except Exception as error:  # noqa: BLE001 - message dropped (key present)
                outcome = mixed._outcome({}, intent)
                outcome.update(error_type=type(error).__name__, error_category="provider_or_transport_no_retry")
            outcome = self._excess(outcome, response, policy, SELECT_RESERVE)
            del jpeg
            self.budget.settle("select", reservation, outcome)
            self.log.write("call", chain="select", n=self.state["select_calls"], status=outcome["status"],
                           cost=outcome.get("observed_cost_upper_usd"))
            if outcome["status"] == "judged" and not outcome.get("halt_campaign"):
                continue
            if _truncated(outcome):
                done = self.budget.chains["select"].state().outcomes.values()
                if sum(_truncated(e["outcome"]) for e in done) <= MAX_SELECT_TRUNCATED:
                    continue  # no judgment, no re-call, full reservation retained in the ledger
                raise RuntimeError("Selection truncation limit exceeded")
            raise RuntimeError("Selection smoke result invalid; full reservation retained")

    # ------------------------------------------------------------------ B4: new runtime, ledger-only state
    def recover_ledger(self, *, price_check=None) -> str:
        """B4 preparation, after ``prepare()`` in a NEW runtime (no key, no paid call, no Drive write).
        Rebuilds both chains from the persisted ``ledger-*`` files only (no prior object), replays them and
        checks them against the freshly prepared lists and old-ledger snapshot and against the values
        fixed from the 1109 transcripts; then checks the official price page (no key) so that a changed
        price stops before the key is asked for."""
        check(self.prepared and self.dedup_done and not self.ran and self.budget is None, "prepare() first, once")
        try:
            return self._with_watchdog(lambda: self._recover(price_check or self._price_page))
        finally:
            self.report["requests"] = self.requests.summary()
            self.report["recover_sha256"] = self._save_local("V_pilot_recover_b4.json")

    def _recover(self, price_check):
        self._phase("ledger_recover", self._load_chains)
        self._phase("price_precheck", lambda: self.report.__setitem__("price_precheck", {
            "checked_at": _now(), "page_sha256": sha(price_check())}))
        self.recovered = True
        return self.summary_recover()

    def _load_chains(self):
        exp = B4_EXPECTED
        lists_sha = self.report["pilot_lists"]["sha256"]
        snapshot_sha = self.report["postcheck"]["old_snapshot_sha256"]
        check(lists_sha.startswith(exp["lists_sha256_prefix"]), "Re-prepared pilot lists differ from cell A2")
        check(snapshot_sha.startswith(exp["old_snapshot_sha256_prefix"]), "Old ledger snapshot differs from cell A")
        check(Decimal(self.legacy_upper) == Decimal(exp["legacy_upper_usd"]), "Legacy upper differs")
        parent = Path(self.p["colab_vlm_dir"])
        folders = {name: MountFolder(parent / B4_FOLDERS[name]) for name in ("select", "diag")}
        chains = {}
        for name, campaign, reserve in (("select", "072d", SELECT_RESERVE), ("diag", "072c", DIAG_RESERVE)):
            files = sorted(folders[name].path.iterdir())
            check(all(f.name.startswith(f"ledger-{name}-") for f in files), f"Unexpected file in the {name} folder")
            events = [json.loads(f.read_bytes()) for f in files]
            for f, event in zip(files, events, strict=True):
                check(f.name == f"ledger-{name}-{event['sequence']:06d}-{event['sha256'][:16]}.json",
                      f"{name} ledger file name differs from its content")
            chain = Chain(name, campaign, reserve, folders[name].create)
            replay(events, chain=name, campaign=campaign, reserve=reserve)  # raises on any break
            chain.events = events
            chains[name] = chain
            base = events[0]
            check(base["kind"] == "baseline" and base["lists_sha256"] == lists_sha
                  and base["old_snapshot_sha256"] == snapshot_sha
                  and Decimal(base["legacy_upper_usd"]) == Decimal(exp["legacy_upper_usd"])
                  and base["caps"] == caps(), f"{name} ledger baseline differs from the re-prepared state")
        sel, dg = chains["select"].state(), chains["diag"].state()
        statuses = dict(Counter(e["outcome"]["status"] for e in sel.outcomes.values()))
        order = [e["image_sha256"] for e in chains["select"].events if e["kind"] == "reservation"]
        check(len(chains["select"].events) == exp["select_events"] and len(sel.reserved) == exp["select_reserved"]
              and not sel.pending and statuses == exp["select_status"]
              and sel.upper == Decimal(exp["select_upper_usd"])
              and order == [r["image_sha256"] for r in self.select_rows[:exp["select_reserved"]]],
              "Selection ledger differs from the 1109 stop")
        check(len(chains["diag"].events) == exp["diag_events"] and not dg.reserved, "Diagnostic ledger not empty")
        stop = min(Decimal(CAPS["combined_stop_usd"]), self.legacy_upper + Decimal(CAPS["pilot_usd"]))
        self.budget = Budget(legacy_upper=self.legacy_upper, stop=stop, ceiling=Decimal(CAPS["ceiling_usd"]),
                             chains=chains)
        check(self.budget.total_upper() == Decimal(exp["accounted_upper_usd"]), "Accounted upper differs")
        self.out_select, self.out_diag = folders["select"], folders["diag"]
        self.old_policies = {"scratch": chains["select"].events[0]["policy"], "diag": chains["diag"].events[0]["policy"]}
        self.state.update(select_calls=len(sel.reserved), diag_calls=0)
        self.report["paid_calls"] = len(sel.reserved)  # cumulative over cells B and B2 r2
        self.report["folders"] = dict(B4_FOLDERS)
        self.report["ledger_recovered"] = {
            "select_events": len(chains["select"].events), "select_reserved": len(sel.reserved),
            "select_status": statuses, "select_upper_usd": str(sel.upper),
            "select_last_sha256": chains["select"].events[-1]["sha256"],
            "diag_events": len(chains["diag"].events), "diag_baseline_sha256": chains["diag"].events[0]["sha256"],
            "accounted_upper_usd": str(self.budget.total_upper()), "stop_usd": str(stop),
            "not_called_select": len(self.select_rows) - len(sel.reserved),
            "old_policy_sha256": {k: v["sha256"] for k, v in self.old_policies.items()}}

    def summary_recover(self) -> str:
        rec = self.report["ledger_recovered"]
        worst = Decimal(rec["accounted_upper_usd"]) - self.legacy_upper + CAPS["diag_calls"] * DIAG_RESERVE
        return "\n".join([
            "V B4 recover: OK (키 0 · 결제 0 · Drive 쓰기 0)",
            (f"  lists_sha={self.report['pilot_lists']['sha256'][:16]}"
             f" snapshot={self.report['postcheck']['old_snapshot_sha256'][:16]} diag_rows={len(self.diag_rows)}"),
            "  ledger: " + json.dumps(rec, ensure_ascii=False),
            f"  price_precheck: {json.dumps(self.report['price_precheck'])}",
            f"  pilot worst case after diag 20: {worst} (<= {CAPS['pilot_usd']})"])

    def run_diag_b4(self, key: str, *, policy_fetcher=None) -> str:
        """B4 paid: fresh evidence (price page + /models with the key, the 05 procedure), policy identity
        check against the ledger baselines, selection closure + policy refresh appended to the chains
        (new files), then the 20-image diagnostic pilot with the 05 §3 stop rules and the result table."""
        check(getattr(self, "recovered", False) and not self.ran, "recover_ledger() first; paid run once")
        check(isinstance(key, str) and bool(key.strip()), "Empty provider key")
        self.ran = True
        self._key = key.strip()
        try:
            return self._with_watchdog(lambda: self._run_b4(policy_fetcher))
        finally:
            self._key = None
            self._write_diag_jsonl()
            self._write_diag_table()
            self.report["finished"] = _now()
            self.report["requests"] = self.requests.summary()
            self.report["pilot_summary"] = self._pilot_summary()
            self.report["pilot_sha256"] = self._save_local(self.report_name)

    def _run_b4(self, policy_fetcher):
        self.policies = self._phase("policies", lambda: (policy_fetcher or self._fresh_policies)())
        self._phase("policy_identity", self._check_refreshed)
        self._phase("old_snapshot", lambda: check(
            self.modules["cold_restore_visual"]._snapshot(self.ro) == self.old_snapshot,
            "Prior writer changed the old ledger"))
        self._phase("ledger_marks", self._ledger_marks)
        self._phase("diag_pilot", self._diag_pilot)
        self._phase("readback", self._readback)
        return self.summary_pilot()

    def _check_refreshed(self):
        """Only the evidence (and so run id / seal) may change; prices, caps, model, prompt stay identical."""
        self.modules["deepseek_visual_mixed_7000"].validate_policy(self.policies["scratch"])
        self.modules["deepseek_visual_resume_runner"].verify_sealed(self.policies["diag"])
        for name in ("scratch", "diag"):
            old, new = self.old_policies[name], self.policies[name]
            check(set(old) == set(new) and all(old[k] == new[k] for k in old if k not in REFRESHABLE),
                  f"Refreshed {name} policy differs beyond evidence")
            for field, stable in EVIDENCE_STABLE.items():
                check(all(old[field].get(k) == new[field].get(k) for k in stable), f"{name} {field} differs")
                check(new[field]["checked_at"] > old[field]["checked_at"], "Evidence not newer")
        check(self.policies["diag"]["prompt_sha256"] == sha(diag.prompt_bytes()), "Prompt changed")
        self.report["policy_refresh"] = {
            "evidence_checked_at": self.policies["scratch"]["price_evidence"]["checked_at"],
            "model_checked_at": self.policies["scratch"]["model_evidence"]["checked_at"],
            "scratch_sha256": self.policies["scratch"]["sha256"], "diag_sha256": self.policies["diag"]["sha256"],
            "superseded": {k: v["sha256"] for k, v in self.old_policies.items()}}

    def _ledger_marks(self):
        """Chained, create-only records (replay ignores these kinds; accounting unchanged)."""
        sel_chain = self.budget.chains["select"]
        state = sel_chain.state()
        not_called = [r["image_sha256"] for r in self.select_rows if r["image_sha256"] not in state.reserved]
        sel_chain.append("closure", reason="selection_smoke_closed_by_decision_1109_0933",
                         select_calls=len(state.reserved), not_called_image_sha256=not_called,
                         select_upper_usd=str(state.upper))
        self.budget.chains["diag"].append(
            "policy_refresh", reason="evidence_expired_1110_b3_not_run_v1111a", policy=self.policies["diag"],
            scratch_policy_sha256=self.policies["scratch"]["sha256"],
            superseded_policy_sha256=self.old_policies["diag"]["sha256"])
        self.report["select_closed"] = {"not_called": len(not_called), "select_calls": len(state.reserved)}

    def _write_diag_table(self):
        rows = getattr(self, "diag_table", None)
        if not rows or getattr(self, "out_diag", None) is None:
            return
        try:
            meta = {"diag_policy_sha256": self.policies["diag"]["sha256"],
                    "prompt_sha256": self.policies["diag"]["prompt_sha256"],
                    "lists_sha256": self.report["pilot_lists"]["sha256"],
                    "evidence_checked_at": self.policies["diag"]["price_evidence"]["checked_at"],
                    "model": MODEL, "created_at": _now()}
            doc = diag_table.document(rows, meta=meta, reserve=DIAG_RESERVE, planned=len(self.diag_rows))
            text = diag_table.markdown(doc)
            self.report["diag_table"] = {
                "json": self.out_diag.create("diag-pilot-table-v1.json", enc(doc)),
                "md": self.out_diag.create("diag-pilot-table-v1.md", text.encode()), "summary": doc["summary"]}
            (self.workdir / "V_pilot_table_b4.md").write_text(text)
        except Exception as error:  # noqa: BLE001
            self.report["diag_table_error"] = type(error).__name__

    def _close_select(self):
        """Record that the selection smoke ends here; nothing is called in this phase."""
        chain = self.budget.chains["select"]
        state = chain.state()
        check(not state.pending, "Pending selection reservation")
        not_called = [r["image_sha256"] for r in self.select_rows if r["image_sha256"] not in state.reserved]
        check(len(state.reserved) == self.state["select_calls"] and len(state.reserved) + len(not_called)
              == len(self.select_rows) == CAPS["select_calls"], "Selection rows and ledger differ")
        outcomes = [e["outcome"] for e in state.outcomes.values()]
        record = {"schema": "v-pilot-select-closure-v1", "created_at": _now(),
                  "reason": "selection_smoke_closed_by_decision_1109_0933_no_further_selection_calls",
                  "lists_sha256": self.report["pilot_lists"]["sha256"],
                  "policy_sha256": self.policies["scratch"]["sha256"],
                  "select_calls": self.state["select_calls"],
                  "select_status": dict(Counter(o["status"] for o in outcomes)),
                  "select_truncated": sum(_truncated(o) for o in outcomes),
                  "select_ledger_events": len(chain.events),
                  "select_ledger_last_sha256": sha(enc(chain.events[-1])),
                  "select_upper_usd": str(state.upper),
                  "not_called_image_sha256": not_called}
        receipt = self.out_select.create("closure-select-v1.json", enc(record))
        self.report["select_closed"] = dict(record, receipt=receipt)
        self.log.write("select_closed", calls=self.state["select_calls"], not_called=len(not_called))

    def _excess(self, outcome, response, policy, reserve):
        """Usage above the caps can cost more than the reservation: account the observed excess."""
        if not outcome.get("halt_campaign") or not isinstance(response, dict):
            return outcome
        try:
            usage = response["usage"]
            cost = self.modules["deepseek_visual_resume_runner"].cost(
                policy, usage["prompt_tokens"], usage["completion_tokens"])
        except (KeyError, TypeError, ValueError):
            return outcome
        if cost > reserve:
            outcome = dict(outcome, status=OVER_RESERVATION, observed_cost_upper_usd=str(cost))
        return outcome

    def _diag_pilot(self):
        mixed, runner = self.modules["deepseek_visual_mixed_7000"], self.modules["deepseek_visual_resume_runner"]
        from PIL import Image
        policy = self.policies["diag"]
        template = diag.prompt_bytes()
        check(sha(template) == policy["prompt_sha256"], "Prompt changed after policy")
        self.diag_records, self.diag_table = [], []
        for number, row in enumerate(self.diag_rows, 1):
            check(self.state["diag_calls"] < CAPS["diag_calls"], "Diagnostic call cap reached")
            original = self.load_original(row)
            jpeg = runner.prepare_jpeg(original, row["image_sha256"])
            del original
            with Image.open(io.BytesIO(jpeg)) as picture:
                frame_ok = picture.size == (row["label_width"], row["label_height"])
            if not frame_ok:  # D19: boxes are in the EXIF-applied frame; never send a mismatched frame
                self.log.write("skip", chain="diag", image_key=row["image_key"], reason="frame_mismatch_no_call")
                self.diag_table.append(diag_table.table_row(number, row, None, None))
                continue
            mixed.validate_policy(self.policies["scratch"])  # price/model evidence freshness (24 h), per call
            system, user = diag.render(row["defect_class"], row["boxes"], template)
            payload = diag.diag_payload(mixed._payload(self.policies["scratch"], jpeg), system, user, MODEL)
            sent = sha(jpeg)
            reservation = self.budget.reserve("diag", row["image_sha256"], image_key=row["image_key"],
                                              split=row["split"], group_id=row["group_id"], stage="pilot_diag",
                                              sent_image_sha256=sent, policy_sha256=policy["sha256"])
            check(reservation is not None, "Pilot budget stop before 20 diagnostic calls")
            self.state["diag_calls"] += 1
            response = None
            try:
                response = self._call(payload)
                outcome = diag.diag_outcome(response, image_sha256=row["image_sha256"],
                                            sent_image_sha256=sent, policy=policy)
            except Exception as error:  # noqa: BLE001 - message dropped (key present)
                outcome = {"image_sha256": row["image_sha256"], "sent_image_sha256": sent,
                           "policy_sha256": policy["sha256"], "status": "uncertain_no_retry",
                           "error_type": type(error).__name__, "error_category": "provider_or_transport_no_retry"}
            del jpeg, payload
            if isinstance(response, dict):
                raw = json.dumps(response, ensure_ascii=False, sort_keys=True).encode()
                outcome["response_raw_sha256"] = self.out_diag.create(
                    f"response-{row['image_sha256']}-{sha(raw)[:16]}.json", raw)["sha256"]
            self.budget.settle("diag", reservation, outcome)
            self.diag_table.append(diag_table.table_row(number, row, outcome, response))
            validation = outcome.get("validation") or {}
            self.log.write("call", chain="diag", n=self.state["diag_calls"], status=outcome["status"],
                           cost=outcome.get("observed_cost_upper_usd"), schema_ok=validation.get("schema_ok"),
                           forbidden=validation.get("forbidden_hits"))
            if outcome.get("usage") and outcome.get("observed_cost_upper_usd"):
                self.diag_records.append(diag.record(
                    row=dict(row, sent_image_sha256=sent), boxes=row["boxes"], prompt_sha256=policy["prompt_sha256"],
                    policy_sha256=policy["sha256"], model=MODEL,
                    response_raw_sha256=outcome.get("response_raw_sha256", ""), usage=outcome["usage"],
                    cost_upper_usd=outcome["observed_cost_upper_usd"], created_at=_now(), label=outcome.get("label"),
                    validation=validation or {"schema_ok": False, "errors": [outcome.get("error_category", "no_label")],
                                              "forbidden_hits": []}))
            if outcome["status"] in ("uncertain_no_retry", OVER_RESERVATION) or outcome.get("halt_campaign"):
                raise RuntimeError("Diagnostic pilot stop condition; full reservation retained")

    def _write_diag_jsonl(self):
        records = getattr(self, "diag_records", None)
        if not records or getattr(self, "out_diag", None) is None:
            return
        try:
            body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records).encode()
            self.report["diag_jsonl"] = self.out_diag.create("diag-pilot-v1.jsonl", body)
        except Exception as error:  # noqa: BLE001
            self.report["diag_jsonl_error"] = type(error).__name__

    def _readback(self):
        for name, folder in (("select", self.out_select), ("diag", self.out_diag)):
            files = sorted(p for p in folder.path.iterdir() if p.name.startswith("ledger-"))
            events = [json.loads(p.read_bytes()) for p in files]
            chain = self.budget.chains[name]
            check(events == chain.events, f"Persisted {name} ledger differs")
            check(replay(events, chain=name, campaign=chain.campaign, reserve=chain.reserve).upper
                  == chain.state().upper, f"Persisted {name} ledger total differs")

    def _pilot_summary(self) -> dict:
        if self.budget is None:
            return {"paid_calls": self.report["paid_calls"], "budget": None}
        sel = self.budget.chains["select"].state()
        dg = self.budget.chains["diag"].state()
        sel_out = [e["outcome"] for e in sel.outcomes.values()]
        dg_out = [e["outcome"] for e in dg.outcomes.values()]

        def costs(rows):
            return [Decimal(o["observed_cost_upper_usd"]) for o in rows if "observed_cost_upper_usd" in o]
        sel_cost, dg_cost = costs(sel_out), costs(dg_out)
        mean = sum(dg_cost, Decimal(0)) / len(dg_cost) if dg_cost else None
        return {
            "paid_calls": self.report["paid_calls"],
            "select_calls": self.state["select_calls"], "select_status": dict(Counter(o["status"] for o in sel_out)),
            "select_decisions": dict(Counter((o.get("decision") or {}).get("decision", "none") for o in sel_out)),
            "select_cost_max": str(max(sel_cost)) if sel_cost else None,
            "select_truncated": sum(_truncated(o) for o in sel_out),
            "diag_calls": self.state["diag_calls"], "diag_status": dict(Counter(o["status"] for o in dg_out)),
            "diag_schema_ok": sum(bool((o.get("validation") or {}).get("schema_ok")) for o in dg_out),
            "diag_forbidden": sum(bool((o.get("validation") or {}).get("forbidden_hits")) for o in dg_out),
            "diag_finish": dict(Counter(str(o.get("finish_reason")) for o in dg_out)),
            "diag_completion_tokens_max": max((o["usage"]["completion_tokens"] for o in dg_out if o.get("usage")),
                                              default=None),
            "diag_cost_mean": str(mean) if mean is not None else None,
            "diag_cost_max": str(max(dg_cost)) if dg_cost else None,
            "diag_cost_mean_over_0_008": bool(mean is not None and mean > Decimal("0.008")),
            "pending_reservations": len(sel.pending) + len(dg.pending),
            "accounted_upper_usd": str(self.budget.total_upper()),
            "pilot_spent_upper_usd": str(self.budget.total_upper() - self.legacy_upper),
        }

    def summary_pilot(self) -> str:
        lines = ["V pilot: done — 진단 20장은 사람 검수 전(에이전트 합격 판정 없음)",
                 "  " + json.dumps(self._pilot_summary(), ensure_ascii=False),
                 f"  folders: {self.report['folders']}"]
        for rec in getattr(self, "diag_records", []):
            label = rec["label"] or {}
            lines.append(f"  diag {rec['image_key'][:20]} schema_ok={rec['validation']['schema_ok']}"
                         f" forbidden={rec['validation']['forbidden_hits']} visible={label.get('defect_visible')}"
                         f" size={label.get('size_class')} tokens={rec['usage']['completion_tokens']}")
        return "\n".join(lines)

import hashlib
import io
import json
import zipfile

import pytest
from vlm_fakes import FakeResponse, FakeSession

from vlm import c4

RESTORER = b"# fake restorer\n"


def cold_zip():
    members = {"cold_restore_visual.py": RESTORER, "x.py": b"pass\n"}
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in members.items()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in members.items():
            z.writestr(k, v)
        z.writestr("CODE_SHA256.json", json.dumps(manifest))
    return buf.getvalue()


def drive_handler(files):
    def handler(method, url, kwargs):
        assert method == "GET"
        ident = url.rsplit("/", 1)[-1]
        body = files[ident]
        if kwargs.get("params", {}).get("alt") == "media":
            return FakeResponse(200, body)
        return FakeResponse(200, json.dumps({"id": ident, "size": str(len(body)),
                                             "md5Checksum": hashlib.md5(body).hexdigest()}).encode())
    return handler


class FakeRestore:
    def __init__(self, behaviour):
        self.behaviour = behaviour

    def restore_visual(self, runtime, **kw):
        assert kw == {"previous_writer_stopped": True, "operator_approved": True}
        with pytest.raises(PermissionError):
            runtime["visual_drive"].post("x")
        return self.behaviour(runtime)


def params(tmp_path, body):
    folder = tmp_path / "072b"
    folder.mkdir()
    for name, digest in c4.EXPECTED_072B.items():
        (folder / name).write_text("not the real bytes")
    return {"cold_id": "COLD", "cold_sha256": hashlib.sha256(body).hexdigest(),
            "restorer_sha256": hashlib.sha256(RESTORER).hexdigest(), "folder_072b": str(folder),
            "scope_dry_run": False, "watchdog_seconds": 0.05}


def run(tmp_path, behaviour):
    body = cold_zip()
    raw = FakeSession(drive_handler({"COLD": body}))
    modules = {"cold_restore_visual": FakeRestore(behaviour), "cfi": object()}
    report = c4.run_c4(raw, params(tmp_path, body), workdir=tmp_path,
                       log=c4.EventLog(tmp_path / "V_c4_events.jsonl", echo=lambda line: None),
                       import_modules=lambda b, w: modules)
    return report, raw


def test_restore_failure_is_fully_recorded_and_persisted(tmp_path):
    def boom(runtime):
        raise RuntimeError("retries_exhausted:transport:AttributeError")
    report, raw = run(tmp_path, boom)
    phase = report["phases"]["restore_visual"]
    assert phase["status"] == "error" and phase["error_message"] == "retries_exhausted:transport:AttributeError"
    assert phase["error_frame"].startswith("test_vlm_c4.py:") and "Traceback" in phase["traceback"]
    assert report["verdict"]["ready_for_paid_run"] is False and report["paid_calls"] == 0
    saved = json.loads((tmp_path / "V_c4_report.json").read_bytes())
    assert saved["phases"]["restore_visual"]["error_type"] == "RuntimeError"
    events = [json.loads(line) for line in (tmp_path / "V_c4_events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "report" and any(e["event"] == "error" for e in events)
    assert all(call[0] == "GET" for call in raw.calls)
    assert "Previous" not in c4.compact(report) and "restore_visual: error" in c4.compact(report)


def test_baseline_compare_and_folder_mismatch(tmp_path):
    def ok(runtime):
        return {"total_judged": 4372, "campaign_accounted_upper_usd": "12.0885831", "pending": 1,
                "reserved_count": 4508, "legacy_unknown_reserved": 48, "journal_files": 1409,
                "journal_verified_bytes": 1, "pending_image_sha256": ["x"]}
    report, _ = run(tmp_path, ok)
    assert report["baseline_diff"] == {"pending": {"expected": 0, "actual": 1}}
    assert "pending_image_sha256" not in report["restore"]
    assert report["folder_072b"]["changed"] and report["verdict"]["folder_072b_unchanged"] is False
    assert report["phases"]["postcheck"]["status"] == "error"  # fake runtime has no journal


def test_bad_code_zip_stops_before_import(tmp_path):
    body = cold_zip()
    p = params(tmp_path, body)
    p["restorer_sha256"] = "0" * 64
    called = []
    report = c4.run_c4(FakeSession(drive_handler({"COLD": body})), p, workdir=tmp_path,
                       log=c4.EventLog(tmp_path / "e.jsonl", echo=lambda line: None),
                       import_modules=lambda b, w: called.append(1))
    assert report["phases"]["pinned_verify"]["error_message"] == "Restorer hash differs" and not called


def test_check_072b_folder_detects_new_ledger(tmp_path):
    (tmp_path / "ledger-000001-x.json").write_text("{}")
    out = c4.check_072b_folder(tmp_path)
    assert out["ledger_files"] == 1 and not out["unchanged"] and len(out["missing"]) == 6


def test_reuse_pinned_requires_same_verified_zip(tmp_path):
    from types import SimpleNamespace
    body = cold_zip()
    archive = tmp_path / "cold.zip"
    archive.write_bytes(body)
    names = list(c4.PINNED_MODULES) + ["data.collect_from_index"]
    table = {n: SimpleNamespace(__loader__=SimpleNamespace(archive=str(archive))) for n in names}
    modules = c4.reuse_pinned(body, modules_table=table)
    assert set(modules) == set(c4.PINNED_MODULES) | {"cfi"}
    with pytest.raises(RuntimeError, match="SHA differs"):
        c4.reuse_pinned(body + b"x", modules_table=table)
    table.pop("old607_launcher")
    with pytest.raises(RuntimeError, match="not loaded"):
        c4.reuse_pinned(body, modules_table=table)


def test_encoding_probe_reports_gzip_vs_identity():
    import gzip
    from vlm_fakes import FakeRaw
    payload = b'{"plan": 1}' * 50
    digest = hashlib.sha256(payload).hexdigest()

    def handler(method, url, kwargs):
        identity = (kwargs.get("headers") or {}).get("Accept-Encoding") == "identity"
        body = payload if identity else gzip.compress(payload)
        response = FakeResponse(200, body, {} if identity else {"Content-Encoding": "gzip"})
        response.raw = FakeRaw(body)
        return response
    from vlm.session import ReadOnlySession
    out = c4.encoding_probe(ReadOnlySession(FakeSession(handler)), "PLAN", len(payload), digest)
    assert out["default"]["content_encoding"] == "gzip" and not out["default"]["raw_sha_matches"]
    assert out["identity"]["raw_sha_matches"] and out["identity"]["raw_bytes"] == len(payload)


def _prior(tmp_path, ok=True):
    verdict = {k: ok for k in c4.PRIOR_GATES}
    (tmp_path / "V_c4r3_report.json").write_text(json.dumps({"tag": "V_c4r3", "verdict": verdict,
                                                            "restore": {"total_judged": 4372}}))


def _summary(**kw):
    return {"priority_total": 1850, "priority_after_protection": 1849, "priority_by_split": {"train": 1478, "val": 371},
            "priority_content_duplicates_excluded": [{"image_key": "a.jpg", "reason": "protected_crc",
                                                      "protected": [{"image_key": "b.jpg", "split": "test"}]}], **kw}


def test_scope_only_uses_prior_restore_and_never_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(c4, "check_072b_folder", lambda folder: {"unchanged": True, "ledger_files": 0})
    monkeypatch.setattr(c4, "read_pinned", lambda s, i, sha, m: {"COLD": cold_zip(), "SEL": b"image_key\n", "HO": b"{}"}[i])
    monkeypatch.setattr(c4, "legacy_population", lambda *a, **k: [])

    def scope_builder(**kw):
        with pytest.raises(PermissionError):
            kw["read_session"].post("x")
        assert kw["runtime"]["visual_flaking_inventory"] == {"rows": []}
        return [], [], _summary()
    report = _run_scope_only_with_patched_reads(tmp_path, scope_builder)
    assert report["verdict"]["ready_for_paid_run"] is True and report["verdict"]["scope_passed"]
    assert report["scope"]["ledger_dedup"] == "deferred_to_paid_notebook_full_restore"
    text = c4.compact(report)
    assert "priority_dup_excluded" in text and "b.jpg" in text and "all_passed=True" in text
    assert (tmp_path / "V_c4r4_report.json").exists() and not (tmp_path / "V_c4r3_report.json").read_text().count("r4")


def _run_scope_only_with_patched_reads(tmp_path, scope_builder, ok_prior=True):
    _prior(tmp_path, ok_prior)
    params_ = {"cold_id": "COLD", "cold_sha256": hashlib.sha256(cold_zip()).hexdigest(),
               "restorer_sha256": hashlib.sha256(RESTORER).hexdigest(), "folder_072b": str(tmp_path),
               "selection_id": "SEL", "selection_sha256": "x", "holdout_id": "HO", "holdout_sha256": "y",
               "legacy_support_zip": "z", "support_sha256": "s", "population_sha256": "p"}
    return c4.run_scope_only(FakeSession(), params_, workdir=tmp_path,
                             import_modules=lambda b, w: {"cfi": object()},
                             inventory_builder=lambda m, s: {"rows": []}, scope_builder=scope_builder)


def test_scope_only_not_ready_when_prior_restore_failed_or_scope_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(c4, "check_072b_folder", lambda folder: {"unchanged": True, "ledger_files": 0})
    monkeypatch.setattr(c4, "read_pinned", lambda s, i, sha, m: {"COLD": cold_zip(), "SEL": b"image_key\n", "HO": b"{}"}[i])
    monkeypatch.setattr(c4, "legacy_population", lambda *a, **k: [])
    report = _run_scope_only_with_patched_reads(tmp_path, lambda **kw: ([], [], _summary()), ok_prior=False)
    assert report["verdict"]["ready_for_paid_run"] is False

    def boom(**kw):
        raise RuntimeError("Priority overlaps protected data (protected_group)")
    report = _run_scope_only_with_patched_reads(tmp_path, boom)
    assert report["verdict"]["ready_for_paid_run"] is False
    assert report["phases"]["scope_dry_run"]["error_message"].endswith("(protected_group)")

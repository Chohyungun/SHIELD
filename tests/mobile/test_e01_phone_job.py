from pathlib import Path

import pytest

from mobile.tools import e01_phone_job as job
from mobile.tools.e01_phone_agreement import compare
from mobile.tools.e01_phone_common import read_json, repetition_summary, write_json


@pytest.mark.parametrize("command", [
    ("install", "x.apk"), ("uninstall", job.PKG), ("reboot",), ("root",),
    ("shell", "pm", "clear", job.PKG), ("shell", "pm", "uninstall", job.PKG),
    ("shell", "pm", "disable", job.PKG), ("shell", "pm", "hide", job.PKG),
    ("shell", "settings", "put", "system", "screen_brightness", "0"),
    ("shell", "svc", "wifi", "disable"), ("shell", "cmd", "package", "uninstall", job.PKG),
    ("shell", "wipe"), ("shell", "rm", "-rf", job.APP),
    ("shell", "rm", "-f", job.APP + "/inputs/other/file"),
    ("shell", "sh", "-c", "pm clear " + job.PKG),
    ("shell", "getprop", "ro.product.model; wipe"), ("logcat", "-c"),
    ("logcat", "-d", "-v", "threadtime"),
    ("logcat", "-d", "-v", "threadtime", "--pid=999"),
])
def test_forbidden_commands_never_reach_runner(command):
    sent = []
    adb = job.GuardedAdb("synthetic-device", "job", runner=lambda *a, **kw: sent.append(a))
    with pytest.raises(ValueError, match="refused"):
        adb.run(*command)
    assert sent == [] and not adb.sent and len(adb.refused) == 1


@pytest.mark.parametrize("problem", ["missing", "scope", "selection", "subset", "metadata"])
def test_real_approval_rejected_before_device_commands(publication, job_args, fake_adb, problem):
    job_args.kind, job_args.images = "real", str(publication["images"])
    approval = read_json(publication["approval"])
    if problem == "missing":
        job_args.approval = str(Path(job_args.out).parent / "missing.json")
    else:
        if problem == "scope":
            approval["scope"] = "training"
        elif problem == "selection":
            approval["selection_sha256"] = "0" * 64
        elif problem == "subset":
            approval["complete_sha256"] = "0" * 64
        else:
            approval.pop("approved_by")
        write_json(publication["approval"], approval)
        job_args.approval = str(publication["approval"])
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and not fake_adb.commands
    assert result["commands_sent_by_kind"] == {}


@pytest.mark.parametrize("problem", ["locked", "asleep", "apk", "emulator", "serial"])
def test_device_preconditions_block_all_writes(job_args, fake_adb, problem):
    if problem == "apk":
        fake_adb.files["/data/app/s1/base.apk"] = b"different installed APK"
    elif problem == "serial":
        job_args.serial = "emulator-5554"
    else:
        setattr(fake_adb, problem, True)
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error"
    assert not fake_adb.pushes
    assert not any(a[0] == "push" or a[:2] in {("shell", "rm"), ("shell", "am"),
                                              ("shell", "mkdir")} for a in fake_adb.commands)


def test_publication_verify_failure_precedes_device(publication, job_args, fake_adb):
    model = next(publication["root"].rglob("*.tflite"))
    model.write_bytes(b"tampered")
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and not fake_adb.commands


def test_partial_transfer_reuses_verified_files_and_repairs_only_bad(tmp_path, fake_adb):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"complete first image")
    b.write_bytes(b"complete second image")
    adb = job.GuardedAdb("synthetic-device", "job", runner=fake_adb)
    adb.files = {adb.roots[0] + "/a.png": a, adb.roots[0] + "/b.png": b}
    journal = tmp_path / "transfer.json"
    # 첫 push 성공 뒤 두 번째 push 도중 프로세스 중단. 장부는 push 전에 기록되어 있다.
    original = fake_adb.__call__

    def interrupted(command, **kwargs):
        if command[3] == "push" and command[-1].endswith("b.png"):
            fake_adb.files[command[-1]] = b"partial"
            raise KeyboardInterrupt()
        return original(command, **kwargs)

    adb.runner = interrupted
    with pytest.raises(KeyboardInterrupt):
        job.transfer(adb, journal, {"job_id": "job"})
    assert len(read_json(journal)["owned"]) == 2
    resumed = job.GuardedAdb("synthetic-device", "job", runner=fake_adb)
    resumed.files = adb.files
    result = job.transfer(resumed, journal, {"job_id": "job"})
    assert result == {"sent": 1, "reused_verified": 1, "verified_files": 2}
    assert fake_adb.pushes == [adb.roots[0] + "/a.png", adb.roots[0] + "/b.png"]
    removed = job.cleanup(resumed)
    assert removed["verified_zero"] and removed["remaining_entries"] == 0
    assert fake_adb.files == {"/data/app/s1/base.apk": fake_adb.files["/data/app/s1/base.apk"]}


def test_existing_unowned_input_is_not_overwritten_or_removed(tmp_path, fake_adb):
    image = tmp_path / "image.png"
    image.write_bytes(b"new")
    adb = job.GuardedAdb("synthetic-device", "job", runner=fake_adb)
    remote = adb.roots[0] + "/image.png"
    adb.files[remote] = image
    fake_adb.files[remote] = b"pre-existing user file"
    with pytest.raises(ValueError, match="ownership journal"):
        job.transfer(adb, tmp_path / "journal.json", {})
    assert not adb.owned and fake_adb.files[remote] == b"pre-existing user file"


@pytest.mark.parametrize("leave_remaining", [False, True])
def test_whole_synthetic_job_records_repetitions_cleanup_and_redacts(
        job_args, fake_adb, monkeypatch, leave_remaining):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    fake_adb.keep_files = leave_remaining
    fake_adb.model_label = "SECRET-SERIAL /Users/person account@example.invalid"
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == ("error" if leave_remaining else "ok"), result.get("reason")
    assert len(result["sessions"]) == 3
    assert result["cleanup"]["verified_zero"] is not leave_remaining
    assert (result["cleanup"]["remaining_entries"] == 0) is not leave_remaining
    assert result["private_store"] == {"available": True, "files_before": 1, "files_after": 1,
                                       "changed": 0, "added": 0, "removed": 0}
    metrics = result["repetitions"][0]["model_ms"]["p50"]
    assert metrics["n"] == 3 and len(metrics["values"]) == 3
    assert metrics["range"] == [min(metrics["values"]), max(metrics["values"])]
    assert result["sessions"][0]["summary"]["delegation"]["effective"] == "cpu_xnnpack"
    assert all(a[-1] == "--pid=12345" for a in fake_adb.commands if a[0] == "logcat")
    for path in Path(job_args.out).rglob("*.json"):
        text = path.read_text()
        assert "SECRET-SERIAL" not in text and "/Users/person" not in text
        assert "account@example.invalid" not in text
    assert not list(Path(job_args.out).rglob("header.json"))
    assert not result["refused_commands"]


def test_real_50_detection_coverage_has_49_latency_samples(publication, job_args, fake_adb, monkeypatch):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    job_args.kind, job_args.images = "real", str(publication["images"])
    job_args.approval, job_args.reps = str(publication["approval"]), 1
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "ok", result.get("reason")
    detections = read_json(Path(job_args.out) / result["sessions"][0]["session_output"] / "detections.json")
    assert [f["warmup"] for f in detections["frames"]] == [True] + [False] * 49
    summary = result["sessions"][0]["summary"]
    assert summary["model_ms"]["n"] == 49
    assert summary["frames"]["processed"] == 50
    assert summary["frames"]["warmup"] == 1 and summary["frames"]["measured"] == 49
    agreement = compare(detections, read_json(Path(job_args.out) / "input_manifest.json"))
    assert agreement["status"] == "complete" and agreement["totals_uncapped"]["images_included"] == 50
    assert any(row["chosen_frame"] == 0 and row["status"] == "included"
               for row in agreement["images"])
    assert result["cleanup"]["remaining_entries"] == 0


def test_repetition_summary_retains_rounds_and_excludes_failed_round():
    sessions = [{"precision": "fp16", "accel": "cpu", "status": "ok", "rep": i,
                 "summary": {"model_ms": {"p50": n, "p95": n + 2, "mean": n + 1}}}
                for i, n in enumerate([3, 9, 6])]
    sessions.append({"precision": "fp16", "accel": "cpu", "status": "error", "rep": 3})
    result = repetition_summary(sessions)[0]
    assert result["attempted"] == 4
    assert result["model_ms"]["p50"] == {"values": [3, 9, 6], "n": 3, "median": 6, "range": [3, 9]}


def test_resume_cannot_label_arbitrary_images_as_synthetic(job_args, fake_adb):
    job_args.resume = True
    folder = Path(job_args.out) / "synthetic_inputs"
    folder.mkdir(parents=True)
    (folder / "synth_0000.png").write_bytes(b"not the fixed synthetic generator")
    (folder / "synth_0001.png").write_bytes(b"unapproved substitute")
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and "synthetic bytes differ" in result["reason"]
    assert fake_adb.commands == []


def test_output_cannot_modify_verified_publication(job_args, fake_adb):
    job_args.out = str(Path(job_args.publication) / "new-output")
    with pytest.raises(ValueError, match="outside"):
        job.run_job(job_args, runner=fake_adb)
    assert not Path(job_args.out).exists() and not fake_adb.commands


def test_lock_between_rounds_stops_before_next_measurement(job_args, fake_adb, monkeypatch):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    original = fake_adb.start_session

    def lock_after_first(extras):
        original(extras)
        fake_adb.locked = True

    monkeypatch.setattr(fake_adb, "start_session", lock_after_first)
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and len(fake_adb.sessions) == 1
    assert result["sessions"][-1]["end_reason"] == "host_error"
    assert result["cleanup"]["verified_zero"]


@pytest.mark.parametrize("field", ["config", "model", "device"])
def test_null_header_object_records_failure_and_cleans(job_args, fake_adb, monkeypatch, field):
    import json

    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    original = fake_adb.start_session

    def malformed(extras):
        original(extras)
        header = json.loads(fake_adb.sessions[fake_adb.last]["header.json"])
        header[field] = None
        fake_adb.sessions[fake_adb.last]["header.json"] = json.dumps(header)

    monkeypatch.setattr(fake_adb, "start_session", malformed)
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and len(fake_adb.sessions) == 1
    entry = result["sessions"][0]
    assert entry["end_reason"] == "host_error" and field in entry["reason"]
    assert "must be an object" in entry["reason"]
    assert result["cleanup"]["verified_zero"]
    assert result["repetitions"][0]["model_ms"]["p50"]["n"] == 0
    assert not list(Path(job_args.out).rglob("detections.json"))


def test_safety_stop_retains_original_end_reason(job_args, fake_adb, monkeypatch):
    import json

    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    original = fake_adb.start_session

    def stopped(extras):
        original(extras)
        footer = json.loads(fake_adb.sessions[fake_adb.last]["footer.json"])
        footer["end_reason"] = "safety_stop"
        fake_adb.sessions[fake_adb.last]["footer.json"] = json.dumps(footer)

    monkeypatch.setattr(fake_adb, "start_session", stopped)
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and result["sessions"][0]["end_reason"] == "safety_stop"
    assert len(fake_adb.sessions) == 1 and result["cleanup"]["verified_zero"]


def test_guard_rejects_parent_traversal_even_if_journal_claims_ownership(tmp_path, fake_adb):
    adb = job.GuardedAdb("synthetic-device", "job", runner=fake_adb)
    remote = adb.roots[0] + "/../other/image.png"
    adb.files[remote] = tmp_path / "image.png"
    adb.owned.add(remote)
    with pytest.raises(ValueError, match="refused"):
        adb.run("shell", "rm", "-f", remote)
    assert fake_adb.commands == []


def test_sealed_source_change_is_not_pushed(tmp_path, fake_adb):
    adb = job.GuardedAdb("synthetic-device", "job", runner=fake_adb)
    local = tmp_path / "image.png"
    local.write_bytes(b"unexpected replacement")
    remote = adb.roots[0] + "/image.png"
    adb.files[remote] = local
    adb.expected[remote] = {"sha256": "0" * 64, "bytes": local.stat().st_size}
    with pytest.raises(ValueError, match="source changed"):
        job.transfer(adb, tmp_path / "journal.json", {})
    assert fake_adb.pushes == []


def test_resume_preserves_failed_attempt_and_prior_session_summaries(job_args, fake_adb, monkeypatch):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    job_args.reps = 1
    fake_adb.keep_files = True
    first = job.run_job(job_args, runner=fake_adb)
    assert first["status"] == "error"
    job_args.resume, fake_adb.keep_files = True, False
    second = job.run_job(job_args, runner=fake_adb)
    assert second["status"] == "ok" and second["attempt"] == 1
    assert second["transfer"]["reused_verified"] == 4 and second["transfer"]["sent"] == 0
    assert read_json(Path(job_args.out) / "attempts/0.json")["status"] == "error"
    for result in (first, second):
        assert (Path(job_args.out) / result["sessions"][0]["session_output"] / "summary.json").exists()


def test_unknown_preexisting_job_image_is_never_measured_or_removed(job_args, fake_adb):
    remote = job.APP + "/inputs/job/unknown.png"
    fake_adb.files[remote] = b"pre-existing image"
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and not fake_adb.sessions and not fake_adb.pushes
    assert fake_adb.files[remote] == b"pre-existing image"


def device_writes(fake):
    return [a for a in fake.commands if a[0] == "push" or a[:2] in {
        ("shell", "am"), ("shell", "mkdir"), ("shell", "rm")}]


def test_resume_on_another_device_has_zero_writes(publication, job_args, fake_adb, monkeypatch):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    job_args.reps = 1
    fake_adb.keep_files = True
    assert job.run_job(job_args, runner=fake_adb)["status"] == "error"
    journal = read_json(Path(job_args.out) / "transfer_state.json")
    other = type(fake_adb)(publication["apk"])
    foreign = {path: b"foreign existing contents" for path in journal["owned"]}
    other.files.update(foreign)
    job_args.serial, job_args.resume = "ANOTHER-SECRET-SERIAL", True
    result = job.run_job(job_args, runner=other)
    assert result["status"] == "error"
    assert device_writes(other) == []
    assert {path: other.files[path] for path in foreign} == foreign
    assert "cleanup" not in result and not result["sessions"]


@pytest.mark.parametrize("problem", ["legacy", "truncated", "not_object", "owned_string",
                                     "owned_object", "owned_duplicate", "owned_foreign",
                                     "binding", "properties", "missing"])
def test_invalid_resume_journal_rejected_before_any_device_write(
        job_args, fake_adb, monkeypatch, problem):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    job_args.reps, fake_adb.keep_files = 1, True
    assert job.run_job(job_args, runner=fake_adb)["status"] == "error"
    journal = Path(job_args.out) / "transfer_state.json"
    state = read_json(journal)
    if problem == "legacy":
        state.pop("device_fingerprint")
    elif problem == "not_object":
        state = []
    elif problem == "owned_string":
        state["owned"] = state["owned"][0]
    elif problem == "owned_object":
        state["owned"] = [{}]
    elif problem == "owned_duplicate":
        state["owned"] *= 2
    elif problem == "owned_foreign":
        state["owned"].append(job.APP + "/inputs/other/image.png")
    elif problem == "binding":
        state["binding"]["job_id"] = "another-job"
    elif problem == "properties":
        fake_adb.model_label = "AnotherDevice"
    write_json(journal, state)
    if problem == "truncated":
        journal.write_text('{"owned": [')
    elif problem == "missing":
        journal.unlink()
    saved = journal.read_bytes() if journal.exists() else None
    files_before, sessions_before = dict(fake_adb.files), len(fake_adb.sessions)
    fake_adb.commands.clear()
    job_args.resume = True
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error" and device_writes(fake_adb) == []
    assert "cleanup" not in result and fake_adb.files == files_before
    assert len(fake_adb.sessions) == sessions_before and not result["sessions"]
    assert (journal.read_bytes() if journal.exists() else None) == saved


def test_valid_session_keeps_requested_and_observed_provenance(job_args, fake_adb, monkeypatch):
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    job_args.reps = 1
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "ok"
    entry = result["sessions"][0]
    requested, observed = (entry["provenance"][k] for k in ("requested", "observed"))
    assert requested == observed
    assert observed["kind"] == "synthetic" and observed["data_origin"] == "synthetic"
    assert observed["input_path"] == "job" and observed["tag"] == "job_fp16_cpu_r0"
    folder = Path(job_args.out) / entry["session_output"]
    for name in ("detections.json", "summary.json"):
        assert read_json(folder / name)["provenance"] == entry["provenance"]
    assert read_json(folder / "detections.json")["kind"] == observed["kind"]
    fingerprint = read_json(Path(job_args.out) / "transfer_state.json")["device_fingerprint"]
    assert len(fingerprint) == 64 and int(fingerprint, 16) >= 0
    assert result["device"]["fingerprint"] == fingerprint


@pytest.mark.parametrize("field,value", [("input_path", "another-job"),
                                         ("data_origin", "aihub_71447"),
                                         ("tag", "another-round"),
                                         ("model_sha256", "0" * 64), ("accel", "gpu")])
def test_session_provenance_mismatch_is_not_saved_or_aggregated(
        job_args, fake_adb, monkeypatch, field, value):
    import json

    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    original = fake_adb.start_session

    def mismatched(extras):
        original(extras)
        header = json.loads(fake_adb.sessions[fake_adb.last]["header.json"])
        if field == "model_sha256":
            header["model"]["artifact_sha256"] = value
        else:
            header["config"][field] = value
        fake_adb.sessions[fake_adb.last]["header.json"] = json.dumps(header)

    monkeypatch.setattr(fake_adb, "start_session", mismatched)
    result = job.run_job(job_args, runner=fake_adb)
    assert result["status"] == "error"
    assert len(fake_adb.sessions) == len(result["sessions"]) == 1
    entry = result["sessions"][0]
    assert entry["status"] == "error" and entry["end_reason"] == "host_error"
    assert entry["provenance"]["observed"][field] == value
    assert entry["provenance"]["requested"][field] != value
    assert result["repetitions"][0]["model_ms"]["p50"]["n"] == 0
    assert not list(Path(job_args.out).rglob("detections.json"))
    assert not list(Path(job_args.out).rglob("summary.json"))
    assert result["cleanup"]["verified_zero"]

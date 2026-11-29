import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from export.e01_bundle import C_MANIFEST, extract_bundle, make_bundle, verify_export_dir
from export.e01_common import digest, json_bytes
from export.e01_process import read_result, run_logged, run_stage, write_result
from export.e01_publish import publish, verify


def test_result_is_exclusive_atomic_and_typed(tmp_path):
    path = tmp_path / "result.json"
    write_result(path, "job", "compute", {"n": 1})
    assert read_result(path, 0, "job", "compute") == {"n": 1}
    with pytest.raises(FileExistsError):
        write_result(path, "job", "compute", {"n": 2})
    assert not list(tmp_path.glob("*.partial-*"))


@pytest.mark.parametrize("kind", ["prefix", "truncated", "nonfinite", "duplicate", "wrong_job",
                                  "wrong_stage", "wrong_schema", "failure_status", "bad_payload"])
def test_corrupted_result_rejected(tmp_path, kind):
    path = tmp_path / "r.json"
    write_result(path, "job", "compute", {"n": 1})
    text = path.read_text()
    doc = json.loads(text)
    if kind == "prefix":
        text = "Welcome!\n" + text
    elif kind == "truncated":
        text = text[:-5]
    elif kind == "nonfinite":
        text = text.replace('"n": 1', '"n": NaN')
    elif kind == "duplicate":
        text = text.replace('"n": 1', '"n": 1, "n": 2')
    else:
        field, value = {"wrong_job": ("job_id", "other"), "wrong_stage": ("stage", "other"),
                        "wrong_schema": ("schema", "old"), "failure_status": ("status", "failed"),
                        "bad_payload": ("payload", [])}[kind]
        doc[field] = value
        text = json.dumps(doc)
    path.write_text(text)
    with pytest.raises(ValueError):
        read_result(path, 0, "job", "compute")


def test_failure_code_wins_even_with_good_file(tmp_path):
    path = tmp_path / "r.json"
    write_result(path, "job", "compute", {})
    with pytest.raises(RuntimeError):
        read_result(path, 1, "job", "compute")


def test_missing_result_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_result(tmp_path / "missing", 0, "job", "compute")


def test_first_import_noise_does_not_pollute_result(tmp_path, frozen_root):
    result = tmp_path / "r.json"
    logs = tmp_path / "logs"
    assert not (logs / "compute-yolo").exists()
    # 실제 첫 ultralytics import와 별개로 stdout/stderr 안내문을 강제한다.
    program = (
        "import sys,socket; "
        "socket.create_connection=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network')); "
        "socket.getaddrinfo=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network')); "
        "from pathlib import Path; from export.e01_training import activate; "
        "activate(Path(sys.argv[1])); from training.model import runtime_info; "
        "print('Welcome: fresh settings'); print('Native startup notice',file=sys.stderr); "
        "from export.e01_process import write_result; "
        "write_result(Path(sys.argv[2]),'job','compute',runtime_info())"
    )
    got = run_stage([sys.executable, "-c", program, str(frozen_root), str(result)],
                    cwd=Path.cwd(), result=result, logs=logs, job_id="job", stage="compute",
                    deadline=time.monotonic() + 30)
    assert got["yolo_offline_env"] == "1"
    assert "Welcome" in (logs / "compute.stdout.log").read_text()
    assert "Native startup" in (logs / "compute.stderr.log").read_text()


def test_timeout_kills_stage_and_has_no_result(tmp_path):
    result = tmp_path / "r.json"
    with pytest.raises(subprocess.TimeoutExpired):
        run_stage([sys.executable, "-c", "import time; time.sleep(30)"], cwd=Path.cwd(),
                  result=result, logs=tmp_path / "logs", job_id="job", stage="compute",
                  deadline=time.monotonic() + 0.2)
    assert not result.exists()


@pytest.mark.parametrize("parent_mode", ["wait", "success", "failure"])
def test_owned_group_cleanup_with_term_ignoring_descendant(tmp_path, monkeypatch, parent_mode):
    from export import e01_process

    worker = tmp_path / "heartbeat.py"
    worker.write_text("""import os, signal, sys, time
from pathlib import Path
root = Path(sys.argv[1])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
(root / 'pgid').write_text(str(os.getpgrp()))
with (root / 'heartbeat').open('ab', buffering=0) as f:
    until = time.monotonic() + 15
    while time.monotonic() < until:
        f.write(b'x')
        time.sleep(.02)
""")
    parent = """import subprocess, sys, time
from pathlib import Path
p = subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])
while not (Path(sys.argv[2]) / 'heartbeat').exists(): time.sleep(.01)
if sys.argv[3] == 'wait': p.wait()
if sys.argv[3] == 'failure': sys.exit(7)
"""
    other = tmp_path / "other"
    other.mkdir()
    unrelated = subprocess.Popen([sys.executable, str(worker), str(other)], start_new_session=True)
    real_killpg = os.killpg
    signaled = []

    def owned_only(pgid, sig):
        assert pgid not in {os.getpgrp(), unrelated.pid}
        signaled.append(pgid)
        return real_killpg(pgid, sig)

    monkeypatch.setattr(e01_process.os, "killpg", owned_only)
    try:
        command = [sys.executable, "-c", parent, str(worker), str(tmp_path),
                   parent_mode]
        if parent_mode != "wait":
            assert run_logged(command, cwd=Path.cwd(), logs=tmp_path / "logs", stage="probe",
                              deadline=time.monotonic() + 10) == (7 if parent_mode == "failure" else 0)
        else:
            with pytest.raises(subprocess.TimeoutExpired):
                run_logged(command, cwd=Path.cwd(), logs=tmp_path / "logs", stage="probe",
                           deadline=time.monotonic() + 1)
        pgid = int((tmp_path / "pgid").read_text())
        assert set(signaled) <= {pgid}
        before = (tmp_path / "heartbeat").stat().st_size
        other_before = (other / "heartbeat").stat().st_size
        time.sleep(.2)
        assert (tmp_path / "heartbeat").stat().st_size == before
        assert unrelated.poll() is None
        assert (other / "heartbeat").stat().st_size > other_before
    finally:
        # run_logged가 회수한 그룹 번호에는 시험의 정리 코드도 다시 신호를 보내지 않는다.
        if unrelated.returncode is None:
            try:
                real_killpg(unrelated.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        unrelated.wait(timeout=3)


def test_group_signals_precede_leader_reap(tmp_path, monkeypatch):
    from export import e01_process

    original_signal = e01_process._signal_group
    observations = []

    def observe(pgid, sig):
        try:
            status = os.waitpid(pgid, os.WNOHANG)
        except ChildProcessError:
            status = "already_reaped"
        observations.append((int(sig), status))
        if status != (0, 0):
            return False  # 재사용 가능한 숫자에는 시험도 실제 신호를 보내지 않는다.
        return original_signal(pgid, sig)

    monkeypatch.setattr(e01_process, "_signal_group", observe)
    assert run_logged([sys.executable, "-c", "pass"], cwd=Path.cwd(), logs=tmp_path / "logs",
                      stage="probe", deadline=time.monotonic() + 10) == 0
    assert observations == [(int(signal.SIGTERM), (0, 0)), (int(signal.SIGKILL), (0, 0))]


@pytest.mark.parametrize("mode", ["success", "failure", "timeout"])
def test_cleanup_failure_records_original_outcome(tmp_path, monkeypatch, mode):
    from export import e01_process

    real_signal = e01_process._signal_group

    def denied_term(pgid, sig):
        if sig == signal.SIGTERM:
            raise PermissionError(1, "synthetic TERM denial")
        return real_signal(pgid, sig)

    monkeypatch.setattr(e01_process, "_signal_group", denied_term)
    program = "import time; time.sleep(.3)" if mode == "timeout" else (
        "import sys; sys.exit(7)" if mode == "failure" else "pass")
    logs = tmp_path / "logs"
    with pytest.raises(e01_process.StageCleanupError) as failure:
        run_logged([sys.executable, "-c", program], cwd=Path.cwd(), logs=logs, stage="probe",
                   deadline=time.monotonic() + (.1 if mode == "timeout" else 10))
    record = json.loads((logs / "probe.lifecycle.json").read_text())
    assert failure.value.record == record
    assert record["cleanup_errors"][0]["type"] == "PermissionError"
    if mode == "timeout":
        assert isinstance(failure.value.original_exception, subprocess.TimeoutExpired)
        assert record["original"]["exception"]["type"] == "TimeoutExpired"
        assert record["original"]["returncode"] is None
    else:
        assert record["original"] == {"returncode": 7 if mode == "failure" else 0,
                                      "exception": None}


@pytest.mark.parametrize("when_gone", ["before_term", "during_grace"])
def test_cleanup_group_disappearance_never_signals_after_reap(monkeypatch, when_gone):
    from export import e01_process

    events = []

    class Leader:
        pid = 987654321
        returncode = None

        def wait(self, timeout):
            self.returncode = 0
            events.append("reap")
            return 0

    leader = Leader()

    def gone(pgid, sig):
        assert leader.returncode is None
        events.append(sig)
        if when_gone == "before_term" or sig == signal.SIGKILL:
            raise ProcessLookupError()

    monkeypatch.setattr(e01_process.os, "killpg", gone)
    monkeypatch.setattr(e01_process.time, "sleep", lambda seconds: events.append("grace"))
    assert e01_process._stop_owned_group(leader, time.monotonic() + 10) == []
    assert events == ([signal.SIGTERM, "reap"] if when_gone == "before_term" else
                      [signal.SIGTERM, "grace", signal.SIGKILL, "reap"])


def test_cleanup_rejects_already_reaped_leader(monkeypatch):
    from types import SimpleNamespace

    from export import e01_process

    signals = []
    monkeypatch.setattr(e01_process.os, "killpg", lambda *args: signals.append(args))
    with pytest.raises(RuntimeError, match="unowned"):
        e01_process._stop_owned_group(SimpleNamespace(pid=987654321, returncode=0),
                                      time.monotonic() + 10)
    assert signals == []


def test_exited_but_unreaped_real_leader(tmp_path, monkeypatch):
    from export import e01_process

    leader = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True,
                              stdout=subprocess.PIPE)
    leader.stdout.read()  # EOF만 관측한다. wait/poll/communicate로 회수하지 않는다.
    leader.stdout.close()
    real_signal = e01_process._signal_group
    observed = []

    def signal_before_reap(pgid, sig):
        assert pgid == leader.pid and leader.returncode is None
        observed.append(sig)
        return real_signal(pgid, sig)

    monkeypatch.setattr(e01_process, "_signal_group", signal_before_reap)
    try:
        errors = e01_process._stop_owned_group(leader, time.monotonic() + 5)
        # macOS의 종료 그룹 EPERM은 지우지 않고 정리 실패로 상위 호출자에게 전달한다.
        assert all(e["type"] == "PermissionError" and e["errno"] == 1
                   and e["operation"] in {"group_SIGTERM", "group_SIGKILL"} for e in errors)
    finally:
        leader.wait(timeout=2)
    assert observed and leader.returncode == 0


def test_unexpected_supervisor_exit_is_failure_with_original_record(tmp_path, monkeypatch):
    from export import e01_process

    monkeypatch.setattr(e01_process, "_SUPERVISOR", "pass")
    with pytest.raises(RuntimeError):
        run_logged([sys.executable, "-c", "pass"], cwd=Path.cwd(), logs=tmp_path / "logs",
                   stage="probe", deadline=time.monotonic() + 5)
    record = json.loads((tmp_path / "logs/probe.lifecycle.json").read_text())
    assert record["original"]["returncode"] is None
    assert record["original"]["exception"]["type"] == "RuntimeError"


def test_command_start_error_preserves_exception_and_logs(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_logged([str(tmp_path / "missing-command")], cwd=Path.cwd(), logs=tmp_path / "logs",
                   stage="probe", deadline=time.monotonic() + 10)
    record = json.loads((tmp_path / "logs/probe.lifecycle.json").read_text())
    assert record["original"]["exception"]["type"] == "FileNotFoundError"
    assert record["cleanup_errors"] == []


def test_cleanup_cost_is_counted_against_deadline(tmp_path):
    with pytest.raises(TimeoutError):
        run_logged([sys.executable, "-c", "pass"], cwd=Path.cwd(), logs=tmp_path / "logs",
                   stage="probe", deadline=time.monotonic() + 1)
    record = json.loads((tmp_path / "logs/probe.lifecycle.json").read_text())
    assert record["original"] == {"returncode": 0, "exception": None}
    assert record["deadline_error"]["type"] == "TimeoutError"


def test_publish_new_only_and_detect_corruption(tmp_path):
    src = tmp_path / "file"
    src.write_bytes(b"synthetic artifact")
    (tmp_path / "drive").mkdir()
    dst = tmp_path / "drive/exports/e01/job"
    publish({"run/model.tflite": src}, dst, "job", deadline=time.monotonic() + 10)
    assert verify(dst, "job")["files"] == 1
    with pytest.raises(FileExistsError):
        publish({"run/model.tflite": src}, dst, "job", deadline=time.monotonic() + 10)
    (dst / "run/model.tflite").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(dst, "job")


def test_failed_publication_has_no_completion_marker(tmp_path, monkeypatch):
    from export import e01_publish

    src = tmp_path / "file"
    src.write_bytes(b"x")
    monkeypatch.setattr(e01_publish._PublicationTree, "sha256", lambda *args: "0" * 64)
    (tmp_path / "drive").mkdir()
    dst = tmp_path / "drive/exports/e01/job"
    with pytest.raises(ValueError):
        publish({"model": src}, dst, "job", deadline=time.monotonic() + 10)
    assert not (dst / "COMPLETE.json").exists()


@pytest.mark.parametrize("component", ["exports", "exports/e01"])
@pytest.mark.parametrize("outside_drive", [False, True])
def test_publication_rejects_ancestor_symlinks(tmp_path, component, outside_drive):
    drive = tmp_path / "drive"
    outside = tmp_path / "outside" if outside_drive else drive / "other"
    outside.mkdir(parents=True)
    link = drive / component
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    src = tmp_path / "source"
    src.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="publication.*(boundary|symlink)"):
        publish({"model": src}, drive / "exports/e01/job", "job", deadline=time.monotonic() + 10)
    assert list(outside.rglob("*")) == []


@pytest.mark.parametrize("component", ["exports", "exports/e01", "exports/e01/job/run"])
def test_publication_boundary_checked_during_copy(tmp_path, monkeypatch, component):
    from export import e01_publish

    drive, outside = tmp_path / "drive", tmp_path / "outside"
    drive.mkdir()
    outside.mkdir()
    src = tmp_path / "source"
    src.write_bytes(b"synthetic")
    original_sha = e01_publish.sha256_file
    changed = False

    def replace_parent(path):
        nonlocal changed
        if path == src and not changed:
            changed = True
            link = drive / component
            if link.exists():
                link.rename(link.with_name(link.name + "-original"))
            link.symlink_to(outside, target_is_directory=True)
        return original_sha(path)

    monkeypatch.setattr(e01_publish, "sha256_file", replace_parent)
    with pytest.raises((ValueError, OSError)):
        publish({"run/model": src}, drive / "exports/e01/job", "job",
                deadline=time.monotonic() + 10)
    assert list(outside.rglob("*")) == []
    assert not list(drive.rglob("COMPLETE.json"))


def test_publication_boundary_rechecked_before_completion(tmp_path, monkeypatch):
    from export import e01_publish

    drive, outside = tmp_path / "drive", tmp_path / "outside"
    drive.mkdir()
    outside.mkdir()
    src = tmp_path / "source"
    src.write_bytes(b"synthetic")
    original_inventory = e01_publish._PublicationTree.inventory

    def replace_after_inventory(tree):
        files = original_inventory(tree)
        link = drive / "exports/e01"
        link.rename(link.with_name("e01-original"))
        link.symlink_to(outside, target_is_directory=True)
        return files

    monkeypatch.setattr(e01_publish._PublicationTree, "inventory", replace_after_inventory)
    with pytest.raises(ValueError, match="boundary changed"):
        publish({"run/model": src}, drive / "exports/e01/job", "job",
                deadline=time.monotonic() + 10)
    assert list(outside.rglob("*")) == []
    assert not list(drive.rglob("COMPLETE.json"))


def test_empty_completion_marker_at_open_boundary_is_not_consumable(tmp_path, monkeypatch):
    import shutil

    from export import e01_publish

    drive, outside = tmp_path / "drive", tmp_path / "outside"
    drive.mkdir()
    outside.mkdir()
    source = tmp_path / "source"
    source.write_bytes(b"synthetic")
    original_open = os.open

    def replace_at_marker_open(path, flags, *args, **kwargs):
        if path == "COMPLETE.json" and flags & os.O_CREAT:
            edge = drive / "exports/e01"
            edge.rename(edge.with_name("e01-original"))
            edge.symlink_to(outside, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(e01_publish.os, "open", replace_at_marker_open)
        with pytest.raises(ValueError, match="boundary changed"):
            publish({"run/model": source}, drive / "exports/e01/job", "job",
                    deadline=time.monotonic() + 10)
    partial = drive / "exports/e01-original/job"
    assert (partial / "COMPLETE.json").stat().st_size == 0
    assert list(outside.rglob("*")) == []
    # 유효한 소비 경로에서도 빈 표지 자체를 거부함을 확인한다(시험의 합성 사본만).
    consumer = tmp_path / "consumer/exports/e01/job"
    shutil.copytree(partial, consumer)
    with pytest.raises(json.JSONDecodeError):
        verify(consumer, "job")


def test_verify_rejects_published_directory_replaced_by_symlink(tmp_path):
    (tmp_path / "drive").mkdir()
    src = tmp_path / "source"
    src.write_bytes(b"synthetic")
    dst = tmp_path / "drive/exports/e01/job"
    publish({"run/model": src}, dst, "job", deadline=time.monotonic() + 10)
    (dst / "run").rename(dst / "original")
    (dst / "run").symlink_to(dst / "original", target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        verify(dst, "job")


def code_tar(path, entries, commit="a" * 40):
    manifest = {"schema": "nova508.e01.code/v1", "commit": commit,
                "files": {n: digest(b) for n, b in entries.items()}}
    with tarfile.open(path, "w") as tf:
        for name, data in [(C_MANIFEST, json_bytes(manifest)), *entries.items()]:
            m = tarfile.TarInfo(name)
            m.size = len(data)
            tf.addfile(m, io.BytesIO(data))
    return digest(path.read_bytes())


@pytest.mark.parametrize("name", ["../escape.py", "/escape.py", "other.py"])
def test_bundle_path_escape(tmp_path, name):
    tar = tmp_path / "c.tar"
    sha = code_tar(tar, {name: b"x"})
    with pytest.raises(ValueError):
        extract_bundle(tar, sha, tmp_path / "out", kind="export", expected_commit="a" * 40)
    assert not (tmp_path / "out").exists()


def test_bundle_hash_and_source_tamper(tmp_path):
    tar = tmp_path / "c.tar"
    sha = code_tar(tar, {"export/e01_job.py": b"# synthetic"})
    with pytest.raises(ValueError):
        extract_bundle(tar, "0" * 64, tmp_path / "bad", kind="export", expected_commit="a" * 40)
    root = tmp_path / "good"
    extract_bundle(tar, sha, root, kind="export", expected_commit="a" * 40)
    verify_export_dir(root, "a" * 40)
    (root / "export/e01_job.py").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_export_dir(root, "a" * 40)


def test_snapshot_deterministic_and_committed_sources_only(tmp_path):
    repo = tmp_path / "git"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for args in (("config", "user.name", "Synthetic Test"), ("config", "user.email", "test@example.invalid")):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "export").mkdir()
    (repo / "export/e01_job.py").write_text("# synthetic\n")
    subprocess.run(["git", "-C", str(repo), "add", "export"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"],
                   check=True)
    (repo / "export/e01_job.py").write_text("# uncommitted change\n")
    a, b = tmp_path / "a.tar", tmp_path / "b.tar"
    assert make_bundle(repo, "HEAD", a) == make_bundle(repo, "HEAD", b)
    with tarfile.open(a) as tf:
        assert tf.extractfile("export/e01_job.py").read() == b"# synthetic\n"


def test_notebook_cells_compile_and_are_clean():
    nb = json.loads(Path("export/colab/e01_convert.ipynb").read_text())
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            compile("".join(cell["source"]), f"cell-{i}", "exec")


@pytest.mark.parametrize("scope", ["e01", "e01_fsprobe"])
def test_inventory_uses_fresh_handles_when_pinned_listing_is_stale(tmp_path, monkeypatch, scope):
    from export import e01_publish

    trees, reads = [], []
    enter = e01_publish._PublicationTree.__enter__
    leave = e01_publish._PublicationTree.__exit__
    listdir = os.listdir

    def track(tree):
        result = enter(tree)
        trees.append(tree)
        return result

    def stale(fd):
        assert isinstance(fd, int)  # 경로 기반 목록 조회는 허용하지 않는다.
        pinned = any(fd in tree.dirs.values() for tree in trees)
        reads.append(pinned)
        return [] if pinned else listdir(fd)

    def untrack(tree, *args):
        try:
            return leave(tree, *args)
        finally:
            trees.remove(tree)

    monkeypatch.setattr(e01_publish._PublicationTree, "__enter__", track)
    monkeypatch.setattr(e01_publish._PublicationTree, "__exit__", untrack)
    monkeypatch.setattr(e01_publish.os, "listdir", stale)
    drive, source = tmp_path / "drive", tmp_path / "source"
    drive.mkdir()
    source.write_bytes(json_bytes(e01_publish.probe_payload("job")))
    destination = drive / "exports" / scope / "job"
    if scope == "e01_fsprobe":
        receipt = e01_publish.publish_probe(source, drive, "job", deadline=time.monotonic() + 30)
        assert e01_publish.verify_probe(destination, "job", deadline=time.monotonic() + 30
                                       ) == receipt
    else:
        marker = publish({"nested/payload": source}, destination, "job",
                         deadline=time.monotonic() + 30)
        assert verify(destination, "job") == marker
    assert reads and not any(reads)


@pytest.fixture
def inventory_clock(monkeypatch):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=100.0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(time, "sleep", sleep)
    return clock


@pytest.mark.parametrize("phase", ["publish", "verify"])
def test_inventory_missing_name_appears_on_third_read(tmp_path, monkeypatch, inventory_clock,
                                                     capsys, phase):
    drive, source = tmp_path / "drive", tmp_path / "source"
    drive.mkdir()
    source.write_bytes(b"synthetic")
    destination = drive / "exports/e01/job"
    if phase == "verify":
        publish({"nested/payload": source}, destination, "job", deadline=160)
    listdir, reads = os.listdir, []

    def delayed(fd):
        names = listdir(fd)
        if "payload" in names:
            reads.append(fd)
            if len(reads) < 3:
                return []
        return names

    monkeypatch.setattr(os, "listdir", delayed)
    if phase == "publish":
        publish({"nested/payload": source}, destination, "job", deadline=160)
    else:
        verify(destination, "job")
    assert len(reads) == 3 and inventory_clock.sleeps == [1, 1]
    log = capsys.readouterr().out
    assert "retry retries=1 elapsed_s=1.000" in log
    assert "matched retries=2 elapsed_s=2.000" in log


@pytest.mark.parametrize("kind", ["file", "directory", "symlink", "fifo"])
def test_inventory_unexpected_entry_fails_without_retry(tmp_path, inventory_clock, kind):
    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    logs = []
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=160,
                          log=logs.append) as tree:
        tree.write("payload", [b"synthetic"])
        fd = tree.dirs[()]
        if kind == "file":
            tree.write("extra", [b"unexpected"])
        elif kind == "directory":
            os.mkdir("extra", dir_fd=fd)
        elif kind == "symlink":
            os.symlink("payload", "extra", dir_fd=fd)
        else:
            os.mkfifo("extra", dir_fd=fd)
        with pytest.raises(ValueError) as error:
            tree.check_inventory({"payload"})
    assert inventory_clock.sleeps == []
    if kind in {"file", "directory"}:
        assert "missing_count=0 extra_count=1" in str(error.value)
        extra = "extra/" if kind == "directory" else "extra"
        assert f"extra=['{extra}'] retries=0" in str(error.value)
        assert "pinned_entries=" in str(error.value) and "fresh_entries=" in str(error.value)
        assert logs == [str(error.value)]
    else:
        assert "symlink or special file" in str(error.value)


def test_inventory_persistent_missing_is_bounded_and_diagnostic_only(tmp_path, monkeypatch,
                                                                   inventory_clock):
    import ast

    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    logs, reads = [], []
    listdir = os.listdir
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=160,
                          log=logs.append) as tree:
        expected = {f"nested/file-{i}" for i in range(8)}
        for name in expected:
            tree.write(name, [b"synthetic"])

        def missing(fd):
            names = listdir(fd)
            if fd not in tree.dirs.values() and "file-0" in names:
                reads.append(fd)
                # 최종 판정 뒤 진단에서만 모두 보이더라도 실패 판정을 뒤집지 않는다.
                if len(reads) <= 21:
                    return []
            return names

        monkeypatch.setattr(os, "listdir", missing)
        with pytest.raises(ValueError) as error:
            tree.check_inventory(expected)
    message = str(error.value)
    assert "missing_count=8 extra_count=0" in message
    names = ast.literal_eval(message.split("missing=", 1)[1].split(" extra=", 1)[0])
    assert names == [f"nested/file-{i}" for i in range(5)]
    assert "retries=20 elapsed_s=20.000" in message
    assert "pinned_entries=9 fresh_entries=9" in message
    assert logs[-1] == message and sum(inventory_clock.sleeps) == 20
    assert len(reads) == 22  # 판정 21회 + 실패 시 새 핸들 진단 1회.


def test_inventory_extra_name_sample_is_limited(tmp_path, inventory_clock):
    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=160) as tree:
        for i in range(8):
            tree.write(f"extra-{i}", [b"synthetic"])
        with pytest.raises(ValueError) as error:
            tree.check_inventory({"missing"})
    assert "missing_count=1 extra_count=8" in str(error.value)
    assert "extra-4" in str(error.value) and "extra-5" not in str(error.value)
    assert "retries=0" in str(error.value) and inventory_clock.sleeps == []


def test_inventory_deadline_expires_during_retry(tmp_path, monkeypatch, inventory_clock):
    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    logs = []
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=100.5,
                          log=logs.append) as tree:
        tree.write("payload", [b"synthetic"])
        monkeypatch.setattr(os, "listdir", lambda fd: [])
        with pytest.raises(TimeoutError, match="4-hour budget"):
            tree.check_inventory({"payload"})
    assert inventory_clock.sleeps == [.5]
    assert "retries=1 elapsed_s=0.500" in logs[-1]


def test_inventory_fresh_handle_identity_mismatch_closes_without_retry(
        tmp_path, monkeypatch, inventory_clock):
    from types import SimpleNamespace

    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    fresh = []
    open_fd, fstat = os.open, os.fstat
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=160) as tree:
        def changed_open(name, flags, *args, **kwargs):
            fd = open_fd(name, flags, *args, **kwargs)
            if name == ".":
                assert kwargs["dir_fd"] in tree.dirs.values()
                assert flags & os.O_NOFOLLOW and flags & os.O_DIRECTORY
                fresh.append(fd)
            return fd

        def changed_identity(fd):
            value = fstat(fd)
            if fd in fresh:
                return SimpleNamespace(st_mode=value.st_mode, st_dev=value.st_dev,
                                       st_ino=value.st_ino + 1)
            return value

        monkeypatch.setattr(os, "open", changed_open)
        monkeypatch.setattr(os, "fstat", changed_identity)
        with pytest.raises(ValueError, match="inventory directory identity changed"):
            tree.check_inventory({"payload"})
        assert len(fresh) == 1
        with pytest.raises(OSError):
            fstat(fresh[0])  # 실패한 새 핸들도 닫힌다.
    assert inventory_clock.sleeps == []


def test_inventory_directory_cannot_substitute_for_expected_file(tmp_path, inventory_clock):
    from export.e01_publish import _PublicationTree

    drive = tmp_path / "drive"
    drive.mkdir()
    with _PublicationTree(drive / "exports/e01/job", new=True, deadline=160) as tree:
        os.mkdir("payload", dir_fd=tree.dirs[()])
        with pytest.raises(ValueError) as error:
            tree.check_inventory({"payload"})
    assert "missing=['payload'] extra=['payload/'] retries=0" in str(error.value)
    assert inventory_clock.sleeps == []

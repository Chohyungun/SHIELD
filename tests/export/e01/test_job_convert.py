import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from export.e01_common import digest, new_json
from export.e01_convert import convert_model
from export.e01_job import BUDGET_S, parameters, verify_environment


def job_params(tmp_path):
    job, drive = tmp_path / "vm", tmp_path / "drive"
    return {"schema": "nova508.e01.job/v1", "job_id": "synthetic-job", "device": "cpu",
            "drive_work": str(drive), "vm_root": str(job),
            "export_root": str(job / "export"), "training_root": str(job / "training"),
            "training_tar_sha256": "a" * 64, "export_tar_sha256": "b" * 64,
            "export_commit": "c" * 40, "approval_file": str(drive / "approval.yaml"),
            "approval_sha256": "d" * 64, "subset_id": "e01-frozen-subset",
            "subset_complete_sha256": "e" * 64, "started_monotonic": time.monotonic()}


@pytest.mark.parametrize("kind", ["gpu", "late", "future", "subset", "drive_output", "code_outside"])
def test_job_bounds(tmp_path, kind):
    p = job_params(tmp_path)
    if kind == "gpu":
        p["device"] = "cuda"
    elif kind == "late":
        p["started_monotonic"] -= BUDGET_S + 1
    elif kind == "future":
        p["started_monotonic"] += 100
    elif kind == "subset":
        p["subset_id"] = "other"
    elif kind == "drive_output":
        p["vm_root"] = p["drive_work"]
    else:
        p["export_root"] = str(tmp_path / "outside")
    path = tmp_path / "p.json"
    new_json(path, p)
    with pytest.raises((ValueError, TimeoutError)):
        parameters(path)


@pytest.mark.parametrize("component", ["exports", "exports/e01"])
@pytest.mark.parametrize("outside_drive", [False, True])
def test_parameters_reject_publication_ancestor_symlinks(tmp_path, component, outside_drive):
    from pathlib import Path

    p = job_params(tmp_path)
    drive = Path(p["drive_work"])
    outside = tmp_path / "outside" if outside_drive else drive / "other"
    outside.mkdir(parents=True)
    link = drive / component
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    path = tmp_path / "params.json"
    new_json(path, p)
    with pytest.raises(ValueError, match="publication.*(boundary|symlink)"):
        parameters(path)
    assert list(outside.rglob("*")) == []


@pytest.fixture
def colab_environment(monkeypatch):
    from export import e01_job

    monkeypatch.setattr(e01_job.sys, "version_info", (3, 13, 18))
    monkeypatch.setattr(e01_job.platform, "python_version", lambda: "3.13.18")


def test_environment_pins_without_install(colab_environment):
    env = verify_environment()
    assert env["device"] == "cpu"
    assert env["python"] == "3.13.18"


@pytest.mark.parametrize("version", [(3, 11, 0), (3, 12, 0), (3, 14, 0)])
def test_environment_wrong_python_refused(monkeypatch, version):
    from export import e01_job

    monkeypatch.setattr(e01_job.sys, "version_info", version)
    with pytest.raises(ValueError, match="Python 3.13"):
        verify_environment()


@pytest.mark.parametrize("local", ["", "+cpu"])
def test_environment_cpu_versions_preserved(colab_environment, monkeypatch, local):
    import importlib.metadata

    installed = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name:
                        installed(name) + (local if name in {"torch", "torchvision"} else ""))
    env = verify_environment()
    assert env["packages"]["torch"] == "2.14.1" + local
    assert env["packages"]["torchvision"] == "0.29.1" + local


@pytest.mark.parametrize("name,version", [
    ("torch", "2.14.1+cu130"), ("torchvision", "0.29.1+cu130"),
    ("torch", "2.14.1+cpu.extra"), ("torch", "2.14.1+"),
    ("torch", "2.14.0+cpu"), ("numpy", "2.4.6+cpu"),
])
def test_environment_disallowed_local_or_public_version(
        colab_environment, monkeypatch, name, version):
    import importlib.metadata

    installed = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda n:
                        version if n == name else installed(n))
    with pytest.raises(ValueError, match="package mismatch"):
        verify_environment()


def test_environment_mismatch_refused(monkeypatch, colab_environment):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda n: "wrong")
    with pytest.raises(ValueError, match="package mismatch"):
        verify_environment()


def test_launch_rejects_corrupt_payload_before_publication(tmp_path, monkeypatch):
    from export import e01_job

    p = job_params(tmp_path)
    (tmp_path / "drive").mkdir()
    path = tmp_path / "params.json"
    new_json(path, p)
    called = []

    def invalid(*a, **kw):
        called.append(kw["stage"])
        return {"unexpected": True}

    monkeypatch.setattr(e01_job, "run_stage", invalid)
    with pytest.raises(ValueError, match="payload schema"):
        e01_job.launch(path, tmp_path / "result.json")
    assert called == ["compute"]
    assert not (tmp_path / "result.json").exists()


def fsprobe_launch_fixture(tmp_path, monkeypatch, *, change_probe=None):
    import shutil
    from pathlib import Path

    from export import cli, e01_job
    from export.e01_checkpoint import TARGETS
    from export.e01_common import new_bytes, sha256_file
    from export.e01_process import write_result

    p = job_params(tmp_path)
    job, drive = Path(p["vm_root"]), Path(p["drive_work"])
    drive.mkdir()
    params = tmp_path / "params.json"
    new_json(params, p)
    stages = []
    # 변환/산출물 검수만 대역. 사전 확인·게시·파일 프로토콜은 실제 코드다.
    monkeypatch.setattr(e01_job, "validate_computation", lambda *args: None)
    monkeypatch.setattr(cli, "verify", lambda *args: 0)

    def stage(*args, **kwargs):
        name = kwargs["stage"]
        stages.append(name)
        probe = drive / "exports/e01_fsprobe" / p["job_id"]
        assert (probe / "COMPLETE.json").is_file()
        assert (job / "fsprobe.json").is_file()
        if name == "publish":
            return e01_job.publish_job(p)
        for target in TARGETS:
            out = job / "outputs" / target.run_id
            new_bytes(out / "model.onnx", b"synthetic")
            new_json(out / "comparisons.json", {})
            new_json(out / "val_report.json", {})
            new_json(out / "export_manifest.json", {
                "onnx": {"file": "model.onnx"}, "artifacts": [],
                "val": {"sha256": sha256_file(out / "val_report.json")}})
        for name in ("data/selection_private.json", "environment.json"):
            new_json(job / name, {})
        for name in ("compute.stdout.log", "compute.stderr.log"):
            new_bytes(job / "logs" / name, b"synthetic log\n")
        write_result(job / "results/compute.json", p["job_id"], "compute", {})
        if change_probe == "identity":
            old = probe.with_name(probe.name + "-original")
            probe.rename(old)
            shutil.copytree(old, probe)  # 바이트는 같고 새 폴더 inode만 다르다.
        elif change_probe == "content":
            (probe / "synthetic/payload.json").write_bytes(b"changed synthetic content")
        return {}

    monkeypatch.setattr(e01_job, "run_stage", stage)
    return p, params, stages


def test_fsprobe_launch_before_compute_and_publish(tmp_path, monkeypatch):
    from pathlib import Path

    from export import e01_job, e01_publish
    from export.e01_common import strict_json

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    marker = e01_job.launch(params, tmp_path / "result.json")
    assert stages == ["compute", "publish"]
    assert marker["schema"] == "nova508.e01.complete/v1"
    drive, job = Path(p["drive_work"]), Path(p["vm_root"])
    probe = drive / "exports/e01_fsprobe" / p["job_id"]
    receipt = strict_json((job / "fsprobe.json").read_bytes())
    assert receipt["directory_identity"] == {"device": probe.stat().st_dev,
                                             "inode": probe.stat().st_ino}
    assert e01_publish.verify_probe(probe, p["job_id"], deadline=time.monotonic() + 10)[
        "marker"]["schema"] == "nova508.e01.fsprobe/v1"
    actual = drive / "exports/e01" / p["job_id"]
    with pytest.raises(ValueError):
        e01_publish.verify(probe, p["job_id"])
    with pytest.raises(ValueError):
        e01_publish.verify_probe(actual, p["job_id"], deadline=time.monotonic() + 10)
    payload = strict_json((probe / "synthetic/payload.json").read_bytes())
    assert payload == {"message": "NOVA508 E01 filesystem publication probe",
                       "job_id": p["job_id"]}
    for path in probe.rglob("*"):
        if path.is_file():
            assert str(tmp_path).encode() not in path.read_bytes()


def test_fsprobe_failure_does_not_start_compute(tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    from export import e01_job, e01_publish

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    original = e01_publish._PublicationTree.write

    def fail_fsync(*args):
        raise OSError(errno.ENOTSUP, "synthetic unsupported operation")

    def write_with_fsync_failure(tree, *args):
        with monkeypatch.context() as patch:
            patch.setattr(e01_publish.os, "fsync", fail_fsync)
            return original(tree, *args)

    monkeypatch.setattr(e01_publish._PublicationTree, "write", write_with_fsync_failure)
    with pytest.raises(OSError, match="fsync.*errno") as error:
        e01_job.launch(params, tmp_path / "result.json")
    assert error.value.errno == errno.ENOTSUP
    assert stages == []
    job, drive = Path(p["vm_root"]), Path(p["drive_work"])
    assert not (job / "logs/compute.stdout.log").exists()
    assert not (job / "results/compute.json").exists()
    assert not (drive / "exports/e01" / p["job_id"]).exists()
    assert "fsync" in (job / "logs/fsprobe.log").read_text()
    assert f"errno={errno.ENOTSUP}" in (job / "logs/fsprobe.log").read_text()


@pytest.mark.parametrize("method,operation", [("lstat", "lstat_symlink"),
                                             ("exists", "stat_exists"),
                                             ("is_dir", "stat_directory")])
def test_fsprobe_precheck_error_names_operation(tmp_path, monkeypatch, method, operation):
    import errno
    from pathlib import Path

    from export import e01_job

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    probe_parent = Path(p["drive_work"]) / "exports/e01_fsprobe"
    probe_parent.mkdir(parents=True)
    original = getattr(Path, method)

    def metadata_error(path, *args, **kwargs):
        if path == probe_parent:
            raise OSError(errno.EIO, "synthetic metadata I/O failure", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, method, metadata_error)
    with pytest.raises(OSError) as error:
        e01_job.launch(params, tmp_path / "result.json")
    assert error.value.errno == errno.EIO
    assert f"operation={operation}" in str(error.value)
    log = (Path(p["vm_root"]) / "logs/fsprobe.log").read_text()
    assert f"operation={operation}" in log and f"errno={errno.EIO}" in log
    assert stages == []
    assert not (Path(p["drive_work"]) / "exports/e01" / p["job_id"]).exists()


@pytest.mark.parametrize("component", ["exports", "exports/e01_fsprobe"])
def test_fsprobe_location_symlink_refused(tmp_path, monkeypatch, component):
    from pathlib import Path

    from export import e01_job

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = Path(p["drive_work"]) / component
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        e01_job.launch(params, tmp_path / "result.json")
    assert stages == [] and list(outside.iterdir()) == []


def test_fsprobe_existing_directory_refused(tmp_path, monkeypatch):
    from pathlib import Path

    from export import e01_job

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    probe = Path(p["drive_work"]) / "exports/e01_fsprobe" / p["job_id"]
    probe.mkdir(parents=True)
    (probe / "keep").write_bytes(b"do not overwrite")
    with pytest.raises(FileExistsError):
        e01_job.launch(params, tmp_path / "result.json")
    assert stages == []
    assert (probe / "keep").read_bytes() == b"do not overwrite"
    assert list(probe.iterdir()) == [probe / "keep"]


@pytest.mark.parametrize("change,match", [
    ("identity", "launch 이후 Drive 디렉터리 식별이 바뀜"),
    ("content", "content SHA mismatch"),
])
def test_fsprobe_change_stops_before_job_creation(tmp_path, monkeypatch, change, match):
    from pathlib import Path

    from export import e01_job

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch, change_probe=change)
    with pytest.raises(ValueError, match=match):
        e01_job.launch(params, tmp_path / "result.json")
    assert stages == ["compute", "publish"]
    assert not (Path(p["drive_work"]) / "exports/e01" / p["job_id"]).exists()


def test_fsprobe_uses_launch_deadline(tmp_path, monkeypatch):
    from pathlib import Path

    from export import e01_job, e01_publish

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    now = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    original = e01_publish._PublicationTree.write

    def deadline_during_probe(tree, *args):
        assert tree.deadline == p["started_monotonic"] + BUDGET_S
        now[0] = tree.deadline + 1
        return original(tree, *args)

    monkeypatch.setattr(e01_publish._PublicationTree, "write", deadline_during_probe)
    with pytest.raises(TimeoutError):
        e01_job.launch(params, tmp_path / "result.json")
    assert stages == []
    assert not list(Path(p["drive_work"]).rglob("COMPLETE.json"))


def test_fsprobe_rejects_job_schema_even_at_probe_location(tmp_path, monkeypatch):
    from pathlib import Path

    from export import e01_job, e01_publish

    p, params, _ = fsprobe_launch_fixture(tmp_path, monkeypatch)
    e01_job.launch(params, tmp_path / "result.json")
    probe = Path(p["drive_work"]) / "exports/e01_fsprobe" / p["job_id"]
    path = probe / "COMPLETE.json"
    marker = json.loads(path.read_text())
    marker["schema"] = "nova508.e01.complete/v1"
    path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="marker mismatch"):
        e01_publish.verify_probe(probe, p["job_id"], deadline=time.monotonic() + 10)


@pytest.mark.parametrize("persistent", [False, True])
def test_fsprobe_inventory_retry_and_failure_details_reach_log(tmp_path, monkeypatch, persistent):
    import os
    from pathlib import Path

    from export import e01_job

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    now, reads, sleeps = [time.monotonic()], [], []
    listdir = os.listdir

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def delayed(fd):
        names = listdir(fd)
        if "payload.json" in names:
            reads.append(fd)
            if persistent or len(reads) < 3:
                return []
        return names

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(os, "listdir", delayed)
    if persistent:
        with pytest.raises(ValueError, match="publication inventory changed") as error:
            e01_job.launch(params, tmp_path / "result.json")
        assert stages == [] and sum(sleeps) == 20
        message = str(error.value)
        assert "missing_count=1 extra_count=0" in message
        assert "missing=['synthetic/payload.json']" in message
        assert "pinned_entries=2 fresh_entries=2" in message
        assert not list(Path(p["drive_work"]).rglob("COMPLETE.json"))
    else:
        e01_job.launch(params, tmp_path / "result.json")
        assert stages == ["compute", "publish"] and sleeps == [1, 1]
        message = "publication inventory matched retries=2 elapsed_s=2.000"
    log = (Path(p["vm_root"]) / "logs/fsprobe.log").read_text()
    assert message in log
    assert "publication inventory retry retries=1 elapsed_s=1.000" in log


def test_fsprobe_surplus_is_logged_and_stops_without_wait(tmp_path, monkeypatch):
    from pathlib import Path

    from export import e01_job, e01_publish

    p, params, stages = fsprobe_launch_fixture(tmp_path, monkeypatch)
    write = e01_publish._PublicationTree.write
    sleeps = []

    def with_extra(tree, name, chunks):
        write(tree, name, chunks)
        if name == "SHA256SUMS":
            write(tree, "unexpected", [b"synthetic"])

    monkeypatch.setattr(e01_publish._PublicationTree, "write", with_extra)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    with pytest.raises(ValueError, match="extra_count=1") as error:
        e01_job.launch(params, tmp_path / "result.json")
    assert "extra=['unexpected'] retries=0" in str(error.value)
    assert str(error.value) in (Path(p["vm_root"]) / "logs/fsprobe.log").read_text()
    assert sleeps == [] and stages == []
    assert not list(Path(p["drive_work"]).rglob("COMPLETE.json"))


@pytest.mark.parametrize("change", [None, "directory", "receipt"])
def test_compute_rechecks_probe_after_prepare_before_conversion(tmp_path, monkeypatch,
                                                               frozen_root, change):
    import shutil
    from pathlib import Path

    import training.paths

    from export import (
        e01_bundle,
        e01_checkpoint,
        e01_convert,
        e01_data,
        e01_job,
        e01_training,
        realdata,
    )

    p = job_params(tmp_path)
    job, drive = Path(p["vm_root"]), Path(p["drive_work"])
    drive.mkdir()
    e01_job.launch_probe(p)  # 영수증·식별 재검증은 실제 게시 코드로 수행한다.
    for name, commit in (("export", p["export_commit"]),
                         ("training", e01_training.TRAINING_COMMIT)):
        new_json(Path(p[f"{name}_root"]) / ".e01_bundle.json",
                 {"commit": commit, "tar_sha256": p[f"{name}_tar_sha256"]})
    approval_path = Path(p["approval_file"])
    approval_path.write_bytes(b"synthetic approval")
    p["approval_sha256"] = digest(approval_path.read_bytes())
    source = drive / "subsets" / p["subset_id"]
    source.mkdir(parents=True)
    (source / "COMPLETE").write_text(p["subset_complete_sha256"])
    targets = [SimpleNamespace(run_id=name, filename="model.pt", file_sha256="a" * 64)
               for name in ("first", "second")]
    for target in targets:
        for path in (drive / "checkpoints" / target.run_id / target.filename,
                     drive / "runs" / target.run_id / "config.json"):
            path.parent.mkdir(parents=True)
            for suffix in ("", ".sha256", ".complete.json"):
                path.with_name(path.name + suffix).write_bytes(b"synthetic")
    monkeypatch.setattr(e01_bundle, "verify_export_dir", lambda *args: None)
    monkeypatch.setattr(e01_training, "activate", lambda *args: None)
    monkeypatch.setattr(e01_job, "verify_environment", dict)
    monkeypatch.setattr(e01_job, "verified_published", lambda *args: b"synthetic")
    monkeypatch.setattr(training.paths, "load_approval", lambda *args: SimpleNamespace(
        subset_id=p["subset_id"], complete_sha256=p["subset_complete_sha256"]))
    monkeypatch.setattr(e01_checkpoint, "TARGETS", targets)
    cfg = SimpleNamespace(data="synthetic")
    monkeypatch.setattr(e01_checkpoint, "load_config", lambda *args: (cfg, {}))
    monkeypatch.setattr(e01_checkpoint, "load_checkpoint", lambda *args: (None, cfg, {"inputs": {}}))
    monkeypatch.setattr(e01_data, "verify_source_identity", lambda *args: None)
    monkeypatch.setattr(realdata, "load_approval", lambda *args: None)
    monkeypatch.setattr(realdata, "require_approved", lambda *args: None)
    events = []
    original_verify = e01_job.verify_launch_probe

    def prepare(*args, **kwargs):
        events.append("prepare")
        if change == "directory":
            probe = drive / "exports/e01_fsprobe" / p["job_id"]
            old = probe.with_name(probe.name + "-old")
            probe.rename(old)
            shutil.copytree(old, probe)
        elif change == "receipt":
            receipt = json.loads((job / "fsprobe.json").read_text())
            receipt["directory_identity"]["inode"] += 1
            (job / "fsprobe.json").write_text(json.dumps(receipt))
        return SimpleNamespace(identity={})

    def verify_probe(params):
        events.append("verify")
        return original_verify(params)

    class ConversionReached(Exception):
        pass

    def convert(*args, **kwargs):
        events.append("convert")
        raise ConversionReached()

    monkeypatch.setattr(e01_data, "prepare", prepare)
    monkeypatch.setattr(e01_job, "verify_launch_probe", verify_probe)
    monkeypatch.setattr(e01_convert, "convert_model", convert)
    if change is None:
        with pytest.raises(ConversionReached):
            e01_job.compute(p)
        assert events == ["prepare", "verify", "convert"]
    else:
        with pytest.raises(ValueError, match="launch 이후 Drive 디렉터리 식별이 바뀜"):
            e01_job.compute(p)
        assert events == ["prepare", "verify"]
        assert not (Path(p["export_root"]) / "configs/local/realdata.yaml").exists()
        assert "식별이 바뀜" in (job / "logs/fsprobe.log").read_text()


def test_computation_manifest_binding(tmp_path):
    from pathlib import Path

    from export.e01_checkpoint import TARGETS
    from export.e01_common import sha256_file
    from export.e01_job import validate_computation
    from export.e01_training import TRAINING_COMMIT

    p = job_params(tmp_path)
    job = Path(p["vm_root"])
    code = {"training_commit": TRAINING_COMMIT, "training_tar_sha256": p["training_tar_sha256"],
            "export_commit": p["export_commit"], "export_tar_sha256": p["export_tar_sha256"]}
    selection = new_json(job / "data/selection_private.json", {"synthetic": True})
    env = new_json(job / "environment.json", {"device": "cpu"})
    computed = {"code": code, "decisions": {}, "exports": {},
                "data": {"selection_sha256": selection}, "environment_sha256": env}
    for t in TARGETS:
        computed["decisions"][t.run_id] = {"deployment_precision": "fp16"}
        path = job / "outputs" / t.run_id / "export_manifest.json"
        new_json(path, {"schema": "nova508.e01.export/v1", "code": code,
                       "source": {"run_id": t.run_id, "checkpoint_sha256": t.file_sha256,
                                  "model_state_sha256": t.state_sha256},
                       "val": {"decision": computed["decisions"][t.run_id]}})
        computed["exports"][t.run_id] = sha256_file(path)
    validate_computation(p, computed)
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        validate_computation(p, computed)


@pytest.mark.parametrize("bad_int8", [False, True])
def test_convert_control_flow_and_record_only_finite_guard(tmp_path, monkeypatch, bad_int8):
    import torch

    from export import calib, runners, to_onnx, to_tflite
    from export import e01_convert as conversion

    private = tmp_path / "selection.json"
    new_json(private, {"selected": {"calibration": ["a.png"]},
                       "rows": [{"image_key": "val-1", "split": "val"}]})
    prep = SimpleNamespace(index=SimpleNamespace(root=tmp_path), private_file=private,
                           choices={"compare": []}, val=[], summary={"selection_sha256": "a" * 64})

    class FakeRunner:
        def __init__(self, model=None):
            self.bad = bad_int8 and str(model).endswith("_int8.tflite")
            self.input_dtype = np.dtype("float32")
            self.inp = {"quantization": (0.0, 0)}
            self.outs = [{"shape": np.array([1, 5, 8400]), "dtype": np.float32}]

        def run(self, x):
            return [np.full((1, 5, 8400), np.nan if self.bad else 0, np.float32)]

    def fake_onnx(model, hw, path, opset):
        path.write_bytes(b"synthetic-onnx")
        return {"opset": opset, "exporter": "fixture", "input_shape": [1, 3, 640, 640],
                "output_shapes": [[1, 5, 8400]]}

    def fake_tfl(onnx_path, out, stem, **kwargs):
        paths = {}
        for prec in ("fp32", "fp16", "int8", "int8io"):
            paths[prec] = out / f"{stem}_{prec}.tflite"
            paths[prec].write_bytes(b"synthetic-" + prec.encode())
        return {"artifacts": paths}

    monkeypatch.setattr(conversion, "export_copy", lambda model: model)
    monkeypatch.setattr(conversion, "PytorchRunner", FakeRunner)
    for cls in ("TorchRunner", "OrtRunner", "LiteRtRunner"):
        monkeypatch.setattr(runners, cls, FakeRunner)
    monkeypatch.setattr(conversion, "input_stream",
                        lambda *a: [(None, np.zeros((1, 3, 640, 640), np.float32), None)])
    monkeypatch.setattr(to_onnx, "export_onnx", fake_onnx)
    monkeypatch.setattr(to_tflite, "convert", fake_tfl)
    monkeypatch.setattr(calib, "from_image_dir", lambda *a: SimpleNamespace(
        data=np.zeros((1, 3, 32, 32), np.float32), descriptor={"ids_sha256": digest(b"a.png")}))
    seen = []

    def fake_evaluate(*args, **kwargs):
        seen.append(kwargs["expected_keys"])
        return {"decision": {"deployment_precision": "fp16"}}

    monkeypatch.setattr(conversion, "evaluate", fake_evaluate)
    call = lambda: convert_model(
        torch.nn.Linear(1, 1), SimpleNamespace(eval=None), {"run_id": "fixture", "inputs": {}},
        prep, tmp_path / "output", {"approval": "synthetic"}, {"export_commit": "f" * 40},
        deadline=time.monotonic() + 20)
    if bad_int8:
        with pytest.raises(ValueError, match="shape/finite"):
            call()
        assert not seen
        assert not (tmp_path / "output/export_manifest.json").exists()
    else:
        assert call()["deployment_precision"] == "fp16"
        assert seen == [{"val-1"}]
        doc = json.loads((tmp_path / "output/export_manifest.json").read_text())
        assert len(doc["artifacts"]) == 4
        assert doc["tolerance_status"] == "provisional"
        assert doc["data"] == prep.summary
        report = json.loads((tmp_path / "output/val_report.json").read_text())
        assert report["data_selection"] == prep.summary


@pytest.mark.resource_heavy
def test_full_random_yolo_conversion_gate_only(checkpoint_factory, subset_factory,
                                               train_cfg, tmp_path):
    from export.e01_checkpoint import load_checkpoint
    from export.e01_data import prepare

    ckpt, cfg_file, target = checkpoint_factory()
    model, cfg, source = load_checkpoint(ckpt, cfg_file, target)
    src, _ = subset_factory()
    p = prepare(src, tmp_path / "data", train_cfg, None, deadline=time.monotonic() + 14400)
    approval = {"approved_roots": [p.index.root.resolve()], "approval": "synthetic-only"}
    decision = convert_model(model, cfg, source, p, tmp_path / "out", approval,
                             {"export_commit": "0" * 40}, deadline=time.monotonic() + 14400)
    assert decision["aggregation"] == "unweighted_three_silos"
    assert all(p.is_file() for p in (tmp_path / "out").glob("*.tflite"))

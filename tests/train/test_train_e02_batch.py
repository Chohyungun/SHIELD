import ast
import json
import shlex
import tomllib
from pathlib import Path

import pytest

from training import e02_batch as batch
from training.checkpoint import round_metrics_name
from training.e02_notebooks import JOBS, build_notebooks
from training.hashing import pretty_json_bytes
from training.store import publish_bytes

RUN = "e02-1129a-pooled-seed0"
CAMPAIGN = "e02-1129a"
COMMIT = "c" * 40
PIN = "d" * 64
EXPECTED = {batch.V2: "a" * 64, batch.R0: "b" * 64}


def approval(root, name, complete):
    directory = root / "approvals"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.json").write_bytes(
        pretty_json_bytes(
            {
                "subset_id": name,
                "complete_sha256": complete,
                "approved_by": "test",
                "approved_at": "2026-11-29",
                "ref": "synthetic",
            }
        )
    )


def test_wait_for_approvals_waits_for_both_without_training(tmp_path):
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        if elapsed == 10:
            approval(tmp_path, batch.V2, EXPECTED[batch.V2])
        if elapsed == 20:
            approval(tmp_path, batch.R0, EXPECTED[batch.R0])

    got = batch.wait_for_approvals(
        tmp_path,
        EXPECTED,
        timeout_s=25,
        poll_s=10,
        clock=lambda: elapsed,
        sleep=sleep,
    )
    assert {k: v.name for k, v in got.items()} == {k: f"{k}.json" for k in EXPECTED}
    assert elapsed == 20


def test_wait_stops_at_90_minutes_and_rejects_bad_complete_immediately(tmp_path):
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    with pytest.raises(TimeoutError, match=batch.R0):
        batch.wait_for_approvals(
            tmp_path,
            EXPECTED,
            poll_s=1200,
            clock=lambda: elapsed,
            sleep=sleep,
        )
    assert elapsed == batch.APPROVAL_TIMEOUT_S == 5400
    approval(tmp_path, batch.V2, "f" * 64)
    with pytest.raises(ValueError, match=batch.V2):
        batch.wait_for_approvals(tmp_path, EXPECTED, sleep=pytest.fail)


@pytest.mark.parametrize("field", ["campaign", "code_commit"])
def test_g3_requires_existing_and_exact_identity(tmp_path, field):
    with pytest.raises(ValueError, match="missing"):
        batch.require_g3(tmp_path, CAMPAIGN, COMMIT)
    folder = tmp_path / "approvals"
    folder.mkdir()
    path = folder / batch.G3_GO
    valid = {"campaign": CAMPAIGN, "code_commit": COMMIT}
    path.write_bytes(pretty_json_bytes({**valid, field: "different"}))
    with pytest.raises(ValueError, match="differs"):
        batch.require_g3(tmp_path, CAMPAIGN, COMMIT)
    path.write_bytes(pretty_json_bytes(valid))
    assert batch.require_g3(tmp_path, CAMPAIGN, COMMIT) == path


def post_metric(root, round_number):
    return publish_bytes(
        pretty_json_bytes(
            {
                "run_id": RUN,
                "round": round_number,
                "epochs_done": round_number * 5,
                "time_utc": "2026-11-29T04:00:00+00:00",
                "extra": {"round_wall_seconds": 60.0},
                "peak_memory": {"device_allocated_peak_bytes": 1000},
                "val": {"per_silo": {"s1": {"map50": 0.4}}},
            }
        ),
        root / "runs" / RUN,
        round_metrics_name(round_number),
        exclusive=True,
    )


def test_status_updates_only_its_run_and_carries_committed_metrics(tmp_path):
    status = batch.RoundStatus(tmp_path, RUN, CAMPAIGN, COMMIT, "prep_pilot", ["A100"])
    status.write("waiting_for_approvals")
    other = status.directory / "unrelated.json"
    other.write_bytes(b"existing")
    first = post_metric(tmp_path, 1)
    status.sync()
    status.write("waiting_for_g3")
    value = json.loads(status.path.read_bytes())
    assert value["epoch"] == 5 and value["round_wall_seconds"] == 60.0
    assert value["gpu"] == ["A100"] and value["metrics_sha256"] == first.sha256
    assert value["peak_memory"]["device_allocated_peak_bytes"] == 1000
    assert value["val"]["per_silo"]["s1"]["map50"] == 0.4
    assert value["state"] == "waiting_for_g3"
    resumed = batch.RoundStatus(tmp_path, RUN, CAMPAIGN, COMMIT, "parallel", ["L4"])
    assert resumed.round == 1
    post_metric(tmp_path, 2)
    resumed.sync()
    assert json.loads(status.path.read_bytes())["epoch"] == 10
    assert other.read_bytes() == b"existing"


@pytest.fixture
def job(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "train_exclude.local.yaml").write_text("data: {}\n")
    monkeypatch.setattr(batch, "env_record", lambda: {"cuda_available": True, "gpu": ["A100"]})
    monkeypatch.setattr(batch, "fetch_weights", lambda *_: tmp_path / "weights.pt")
    base_approval = tmp_path / "assembly.json"
    base_approval.write_text("{}")
    return {
        "work": tmp_path,
        "vm_root": tmp_path / "vm",
        "code_dir": Path.cwd(),
        "code_commit": COMMIT,
        "code_sha256": PIN,
        "inputs": inputs,
        "inputs_sha256": PIN,
        "base_subset": "e01",
        "base_approval": base_approval,
        "base_approval_sha256": batch.sha256_file(base_approval),
        "raw_dir": tmp_path / "raw",
        "campaign": CAMPAIGN,
        "arm": "pooled",
        "seed": 0,
        "phase": "prep_pilot",
    }


def test_prep_pilot_publishes_assembly_and_stops_at_one_round(job, monkeypatch):
    work = job["work"]
    calls = []

    def assemble(**kwargs):
        for tag, name in (("v2", batch.V2), ("r0", batch.R0)):
            root = kwargs[tag]
            root.mkdir(parents=True)
            (root / "COMPLETE").write_text(EXPECTED[name])
        return {
            tag: {"name": name, "complete": EXPECTED[name], "rows": 1}
            for tag, name in (("v2", batch.V2), ("r0", batch.R0))
        }

    def wait(root, expected, *, timeout_s):
        assert (root / "e02/status" / batch.ASSEMBLY_REPORT).is_file()
        assert expected == EXPECTED and timeout_s == 5400
        for key, value in expected.items():
            approval(root, key, value)
        return batch.wait_for_approvals(root, expected, timeout_s=0)

    real_wait = batch.wait_for_approvals

    def wait_mock(root, expected, *, timeout_s):
        if timeout_s == 0:
            return real_wait(root, expected, timeout_s=0)
        return wait(root, expected, timeout_s=timeout_s)

    def train(**kwargs):
        calls.append(kwargs["stop_after_round"])
        post_metric(work, 1)
        kwargs["on_round_commit"]()
        return {"status": "stopped", "rounds_done": 1, "gpu": ["A100"], "dry_run": {"round": 1}}

    monkeypatch.setattr(batch, "assemble", assemble)
    monkeypatch.setattr(batch, "wait_for_approvals", wait_mock)
    monkeypatch.setattr(batch, "run_entry", train)
    assert batch.run_job(**job)["status"] == "waiting_for_g3"
    assert calls == [1]
    pilot = json.loads((work / "e02/status" / batch.PILOT_REPORT).read_bytes())
    assert pilot["metrics"]["round"] == 1
    assert batch.run_job(**job)["status"] == "pilot_already_recorded"


def test_parallel_without_g3_cannot_prepare_or_train(job, monkeypatch):
    monkeypatch.setattr(batch, "fetch_weights", pytest.fail)
    monkeypatch.setattr(batch, "run_entry", pytest.fail)
    with pytest.raises(ValueError, match="G3 approval file is missing"):
        batch.run_job(**{**job, "phase": "parallel"})


def test_notebook_generator_sets_all_seven_jobs_and_preserves_mount(tmp_path):
    source = Path("training/colab/e02_batch_runner.ipynb")
    out = build_notebooks(
        source, tmp_path / "notebooks", {"code_commit": COMMIT, "code_sha256": PIN}
    )
    assert len(out) == 7
    for path, (name, phase, arm, seed) in zip(out, JOBS, strict=True):
        doc = json.loads(path.read_bytes())
        assert path.name == f"E02_{name}.ipynb"
        assert doc["metadata"]["accelerator"] == "GPU"
        assert doc["metadata"]["colab"]["gpuType"] == "A100"
        intro = "".join(doc["cells"][0]["source"])
        assert len(intro.splitlines()) == 3 and "‘CPU 로 연결’은 누르지 마세요" in intro
        assert not any(term in intro for term in ("G3", "R0", "arm"))
        assignment = ast.parse("".join(doc["cells"][1]["source"])).body[0]
        params = ast.literal_eval(assignment.value)
        assert (params["phase"], params["arm"], params["seed"]) == (phase, arm, seed)
        assert params["code_sha256"] == PIN
        mount = [
            "".join(cell["source"])
            for cell in doc["cells"]
            if cell["cell_type"] == "code" and "drive.mount(" in "".join(cell["source"])
        ]
        assert mount == ['from google.colab import drive\n\ndrive.mount("/content/drive")\n']


def test_install_cell_precedes_mount_and_runtime_check_and_matches_lock():
    doc = json.loads(Path("training/colab/e02_batch_runner.ipynb").read_bytes())
    cells = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
    (install,) = (i for i, code in enumerate(cells) if code.startswith("!pip install "))
    (mount,) = (i for i, code in enumerate(cells) if "drive.mount(" in code)
    (check,) = (i for i, code in enumerate(cells) if "actual = metadata.version(package)" in code)
    assert install < mount < check

    command = shlex.split(cells[install][1:])
    assert command[:3] == ["pip", "install", "-q"]
    packages = dict(requirement.split("==", 1) for requirement in command[3:])
    assert set(packages) == {
        "ultralytics",
        "flwr[simulation]",
        "pycocotools",
        "omegaconf",
        "pydantic",
    }
    pins = {name.split("[", 1)[0]: version for name, version in packages.items()}
    lock = tomllib.loads(Path("uv.lock").read_text())
    for name, version in pins.items():
        assert {p["version"] for p in lock["package"] if p["name"] == name} == {version}
    (declared,) = (
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(cells[check]).body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "required"
    )
    assert declared == {**pins, "ray": None}


@pytest.mark.parametrize("passes", [True, False])
def test_parallel_pooled_zero_resumes_only_after_epoch_20_passes(job, monkeypatch, passes):
    work = job["work"]
    directory = work / "approvals"
    directory.mkdir()
    (directory / batch.G3_GO).write_bytes(
        pretty_json_bytes({"campaign": CAMPAIGN, "code_commit": COMMIT})
    )
    for name, complete in EXPECTED.items():
        approval(work, name, complete)
        path = work / "subsets" / name
        path.mkdir(parents=True)
        (path / "COMPLETE").write_text(complete)
    report = {
        "code_commit": COMMIT,
        "inputs_sha256": PIN,
        "v2": {"name": batch.V2, "complete": EXPECTED[batch.V2]},
        "r0": {"name": batch.R0, "complete": EXPECTED[batch.R0]},
    }
    publish_bytes(
        pretty_json_bytes(report), work / "e02/status", batch.ASSEMBLY_REPORT, exclusive=True
    )
    calls = []

    def train(**kwargs):
        calls.append(kwargs["stop_after_round"])
        if kwargs["stop_after_round"] == 4:
            return {
                "status": "stopped" if passes else "stopped_epoch20",
                "epoch20_validation": {"passed": passes},
            }
        return {"status": "complete", "gpu": ["A100"], "rounds_done": 20}

    monkeypatch.setattr(batch, "run_entry", train)
    result = batch.run_job(**{**job, "phase": "parallel"})
    assert calls == ([4, None] if passes else [4])
    assert result["status"] == ("complete" if passes else "stopped_epoch20")

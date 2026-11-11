import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flwr.supercore.task_identity import TaskIdentity
from test_fl_strategy import _eval_reply, _train_reply
from train_fixtures import reseal

from fl.aggregate import fedavg
from fl.client_app import ClientEnv, client_train
from fl.server_app import run_server
from fl.strategy import StrictFedAvg
from training.checkpoint import (
    COUNTERS_SCHEMA,
    ResumeRefused,
    checkpoint_bytes,
    read_checkpoint,
)
from training.config import load_config
from training.data import data_inputs, load_index
from training.hashing import pretty_json_bytes, sha256_file
from training.run import run_training
from training.store import publish_bytes

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [ROOT / "configs/train/base.yaml", ROOT / "configs/train/smoke_synthetic.yaml"]


def _snapshot(root):
    return {
        str(filename.relative_to(root)): sha256_file(filename)
        for filename in root.rglob("*")
        if filename.is_file()
    }


def _mutate(root, change):
    if change.startswith("labels"):
        filename = root / "annotations.jsonl"
        annotations = [json.loads(line) for line in filename.read_text().splitlines()]
        annotations[0]["bbox_xywh"][0] += 0.125
        filename.write_text("".join(json.dumps(annotation) + "\n" for annotation in annotations))
    elif change == "classes":
        filename = root / "classes.yaml"
        filename.write_text(filename.read_text().replace("synthetic-cmap-v0", "synthetic-cmap-v1"))
    elif change == "assignments":
        filename = root / "subset_images.csv"
        with filename.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected = [
            next(
                row
                for row in rows
                if row["scheme"] == "noniid"
                and row["bucket"] == silo
                and row["split"] == "train"
                and row["category_ids"] != "101"
            )
            for silo in ("s1", "s2")
        ]
        selected[0]["bucket"], selected[1]["bucket"] = selected[1]["bucket"], selected[0]["bucket"]
        with filename.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if change != "labels_unsealed":
        reseal(root)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("change", ["labels_resealed", "labels_unsealed", "classes", "assignments"])
def test_resume_rejects_changed_data_before_model_or_publication(
    imported_subset, tmp_path, monkeypatch, mirror, change
):
    overrides = ["arm=local", "local_silo=s1"] if not mirror else ["arm=pooled"]
    cfg = load_config(CONFIGS, overrides)
    work = tmp_path / "work"
    mirror_root = tmp_path / "mirror" if mirror else None
    run_training(
        cfg,
        data_root=imported_subset.root,
        work=work,
        mirror=mirror_root,
        run_id="resume",
        stop_after_round=1,
    )
    _mutate(imported_subset.root, change)
    before = _snapshot(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("입력 불일치 뒤 모델 준비/복원이 실행됨")

    monkeypatch.setattr("training.run.prepare_init", forbidden)
    monkeypatch.setattr("training.run.build_model", forbidden)
    with pytest.raises(ResumeRefused, match="데이터 식별자"):
        run_training(
            cfg,
            data_root=imported_subset.root,
            work=tmp_path / "new-vm" if mirror else work,
            mirror=mirror_root,
            run_id="resume",
        )
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("missing", ["inputs", "counter_schema", "samples_updated"])
def test_legacy_checkpoint_is_refused_without_rewriting(imported_subset, tmp_path, missing):
    cfg = load_config(CONFIGS, ["arm=local", "local_silo=s1"])
    work = tmp_path / "work"
    run_training(
        cfg, data_root=imported_subset.root, work=work, run_id="legacy", stop_after_round=1
    )
    checkpoint_dir = work / "checkpoints/legacy"
    run_dir = work / "runs/legacy"
    payload = read_checkpoint(checkpoint_dir / "round_0001.pt")
    if missing == "samples_updated":
        payload["counters"]["engine"].pop(missing)
    else:
        payload.pop(missing)
    published = publish_bytes(checkpoint_bytes(payload), checkpoint_dir, "round_0001.pt")
    metrics = json.loads((run_dir / "metrics_round_0001.json").read_text())
    metrics["checkpoint"] = {"name": published.path.name, "sha256": published.sha256}
    publish_bytes(pretty_json_bytes(metrics), run_dir, "metrics_round_0001.json")
    before = _snapshot(work)
    with pytest.raises(ResumeRefused):
        run_training(cfg, data_root=imported_subset.root, work=work, run_id="legacy")
    assert _snapshot(work) == before


def _server_spec(root, work, stop=None):
    return {
        "configs": CONFIGS,
        "overrides": ["arm=fedavg"],
        "data_root": str(root),
        "work": str(work),
        "run_id": "server",
        "stop_after_round": stop,
    }


def _mock_rounds(self, *, initial_arrays, num_rounds, evaluate_fn, **kwargs):
    for server_round in range(1, num_rounds + 1):
        self.round_started = time.perf_counter()
        self.last_train = {
            "clients": [
                {
                    "partition_id": partition,
                    "samples_processed": count,
                    "samples_updated": count - 1,
                    "optimizer_steps": 1,
                    "skipped_steps": 1,
                    "train_seconds": 0.5,
                    "counter_schema": COUNTERS_SCHEMA,
                }
                for partition, count in self.expected_n_k.items()
            ],
            "down_bytes_calc": 0,
            "down_serialized_bytes": 0,
            "up_bytes_calc": 0,
            "up_serialized_bytes": 0,
        }
        self.last_eval = {"score": 0.25, "per_silo": {}}
        evaluate_fn(server_round, initial_arrays)


@pytest.mark.parametrize("change", ["labels_resealed", "classes", "assignments"])
def test_fedavg_server_resume_checks_data_before_model(
    imported_subset, tmp_path, monkeypatch, change
):
    monkeypatch.setattr(StrictFedAvg, "start", _mock_rounds)
    spec = _server_spec(imported_subset.root, tmp_path / "work", stop=1)
    run_server(None, spec, {})
    _mutate(imported_subset.root, change)
    before = _snapshot(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("서버의 입력 검증 전에 모델 준비가 실행됨")

    monkeypatch.setattr("fl.server_app.prepare_init", forbidden)
    spec["stop_after_round"] = None
    with pytest.raises(ResumeRefused, match="데이터 식별자"):
        run_server(None, spec, {})
    assert _snapshot(tmp_path) == before


def test_server_counters_and_frozen_inputs_survive_resume(imported_subset, tmp_path, monkeypatch):
    monkeypatch.setattr(StrictFedAvg, "start", _mock_rounds)
    spec = _server_spec(imported_subset.root, tmp_path / "work", stop=1)
    outcome = {}
    run_server(None, spec, outcome)
    assert outcome["rounds_done"] == 1
    spec["stop_after_round"] = None
    run_server(None, spec, outcome)
    result = json.loads(outcome["result_path"].read_text())
    expected_inputs = data_inputs(load_index(imported_subset.root, "noniid"))
    assert all(result["inputs"][key] == value for key, value in expected_inputs.items())
    assert result["budget"]["counter_schema"] == COUNTERS_SCHEMA
    for silo, count in result["budget"]["n_k"].items():
        assert result["budget"]["per_client"][silo]["samples_processed"] == 2 * count
        assert result["budget"]["per_client"][silo]["samples_updated"] == 2 * (count - 1)
    assert result["budget"]["samples_updated"] == result["budget"]["samples_processed"] - 6


def test_server_round_failure_publishes_no_checkpoint(imported_subset, tmp_path, monkeypatch):
    def fail_round(self, **kwargs):
        invalid = SimpleNamespace(
            has_error=lambda: False,
            content=SimpleNamespace(metric_records={"metrics": {"partition-id": 0.9}}),
        )
        self.aggregate_train(1, [invalid])

    monkeypatch.setattr(StrictFedAvg, "start", fail_round)
    spec = _server_spec(imported_subset.root, tmp_path / "work")
    outcome = {}
    run_server(None, spec, outcome)
    assert outcome["status"] == "aborted_round_failure"
    assert outcome["failed_path"].name == "round_0001.FAILED.json"
    assert not list((tmp_path / "work/checkpoints/server").glob("*"))
    assert not list((tmp_path / "work/runs/server").glob("metrics_round*"))


def test_fl_client_reports_updated_counter(imported_subset, tmp_path, monkeypatch):
    monkeypatch.setattr(StrictFedAvg, "start", _mock_rounds)
    spec = _server_spec(imported_subset.root, tmp_path / "work", stop=1)
    run_server(None, spec, {})
    payload = read_checkpoint(tmp_path / "work/checkpoints/server/round_0001.pt")
    init_path = next((tmp_path / "work/checkpoints/init").glob("*.pt"))
    state = {
        name: tensor.numpy()
        for name, tensor in payload["model_state"].items()
        if tensor.is_floating_point()
    }
    _, metrics, details = client_train(
        ClientEnv(spec), 0, 1, state, str(init_path), sha256_file(init_path)
    )
    assert metrics["samples-processed"] == metrics["samples-updated"] == metrics["num-examples"]
    assert details["counter-schema"] == COUNTERS_SCHEMA


@pytest.mark.parametrize("phase", ["train", "evaluate"])
@pytest.mark.parametrize(
    "alias,value", [("n-k", 16), ("partition_id", 0.9), ("samples_updated", 1.9)]
)
def test_server_metric_alias_failure_publishes_no_checkpoint(
    imported_subset, tmp_path, monkeypatch, phase, alias, value
):
    monkeypatch.setattr(TaskIdentity, "_run_id", 1)
    monkeypatch.setattr(TaskIdentity, "_node_id", 0)
    monkeypatch.setattr(TaskIdentity, "_task_id", 0)

    def fail_round(self, *, initial_arrays, **kwargs):
        arrays = {name: array.numpy() for name, array in initial_arrays.items()}
        replies = [
            _train_reply(partition, n=count, arrays=arrays)
            if phase == "train"
            else _eval_reply(partition, 0.25)
            for partition, count in self.expected_n_k.items()
        ]
        replies[0].content["metrics"][alias] = value
        getattr(self, f"aggregate_{phase}")(1, replies)

    monkeypatch.setattr(StrictFedAvg, "start", fail_round)
    spec = _server_spec(imported_subset.root, tmp_path / "work")
    outcome = {}
    run_server(None, spec, outcome)
    assert outcome["status"] == "aborted_round_failure"
    assert outcome["failed_path"].name == "round_0001.FAILED.json"
    failure = json.loads(outcome["failed_path"].read_text())
    assert failure["phase"] == phase
    assert any(alias in reason for reason in failure["reasons"])
    assert not list((tmp_path / "work/checkpoints/server").glob("*"))
    assert not list((tmp_path / "work/runs/server").glob("metrics_round*"))


@pytest.mark.parametrize(
    "weight", [1.9, 1.0, True, "1", [1], None, float("nan"), float("inf"), 0, -1]
)
def test_reference_fedavg_rejects_noninteger_weights(weight):
    with pytest.raises(ValueError, match="양의 정수"):
        fedavg([{"weight": np.zeros(1, dtype=np.float32)}], [weight])


def test_resume_preserves_skipped_update_counts(imported_subset, tmp_path, monkeypatch):
    cfg = load_config(CONFIGS, ["arm=local", "local_silo=s1"])
    original_clip = torch.nn.utils.clip_grad_norm_
    calls = []

    def skip_first(parameters, *args, **kwargs):
        calls.append(1)
        norm = original_clip(parameters, *args, **kwargs)
        return torch.tensor(float("inf")) if len(calls) == 1 else norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", skip_first)
    full = run_training(cfg, data_root=imported_subset.root, work=tmp_path / "full", run_id="skip")
    calls.clear()
    run_training(
        cfg,
        data_root=imported_subset.root,
        work=tmp_path / "resume",
        run_id="skip",
        stop_after_round=1,
    )
    resumed = run_training(
        cfg, data_root=imported_subset.root, work=tmp_path / "resume", run_id="skip"
    )
    assert full.final_model_state_sha256 == resumed.final_model_state_sha256
    for outcome in (full, resumed):
        budget = json.loads(outcome.result_path.read_text())["budget"]
        assert budget["samples_processed"] == 16
        assert budget["samples_updated"] == 12
        assert budget["optimizer_steps"] == 3
        assert budget["skipped_nonfinite_steps"] == 1

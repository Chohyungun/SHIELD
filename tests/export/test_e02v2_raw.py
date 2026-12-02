"""Offline stage-end publications. Every checkpoint and every input frame is synthetic."""

import os
import subprocess
import sys
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from export import demo_interim
from export import e02v2_raw as raw
from export.e01_common import digest, json_bytes, new_bytes, new_json, sha256_file, strict_json


@pytest.fixture(scope="module")
def training_repo(net_guard):
    # Other export tests deliberately activate an older, frozen B package.
    root = os.environ.get("E02V2_TRAINING_REPO") or os.environ.get("E01_TRAINING_REPO")
    root = root or str(Path(__file__).resolve().parents[2])

    def training_modules():
        return [k for k in sys.modules if k == "training" or k.startswith("training.")]

    saved = {k: sys.modules.pop(k) for k in training_modules()}
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(root)
        try:
            yield Path(root)
        finally:
            for key in training_modules():
                sys.modules.pop(key)
            sys.modules.update(saved)


def seal(path, data):
    sha = new_bytes(path, data)
    new_bytes(path.with_name(path.name + ".sha256"), f"{sha}  {path.name}\n".encode())
    new_json(
        path.with_name(path.name + ".complete.json"),
        {"name": path.name, "size": len(data), "sha256": sha},
    )
    return sha


@pytest.fixture
def make_case(training_repo, tmp_path, monkeypatch):
    raw.env.apply_offline_env()
    import torch
    from training import model
    from training.checkpoint import (
        CKPT_SCHEMA,
        METRICS_SCHEMA,
        RESULT_SCHEMA,
        checkpoint_bytes,
        model_state_sha256,
    )
    from training.config import TrainConfig, config_sha256, load_config
    from training.e02v2_policy import policy_identity

    def tiny(*args):
        net = torch.nn.Linear(2, 1)
        net.register_buffer("counter", torch.tensor(42))
        return net

    def make(
        *,
        phase=1,
        arm="fedavg-s1-s2",
        scope="stage",
        edit=lambda key, obj: None,
        mutate_state=None,
        mirror=False,
        full=False,
    ):
        cfg_root = training_repo / "configs/train"
        config = load_config(
            [cfg_root / "base.yaml", cfg_root / "e02_v1.yaml"],
            [
                "model.arch=yolo11s",
                "seed=1",
                "budget.rounds=40",
                f"arm={arm.split('-')[0]}",
                f"e02_augment.mosaic_off_scope={scope}",
            ]
            + ([f"local_silo={arm.split('-')[1]}"] if arm.startswith("local-") else []),
        )
        cfg = config.model_dump(mode="json")
        edit("cfg", cfg)
        cfg_sha = config_sha256(TrainConfig.model_validate(cfg))
        if not full:
            monkeypatch.setattr(model, "build_model", tiny)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(113)
            base = model.build_model("yolo11s", 2, config.loss, 200)
        state = dict(base.state_dict())
        # Equal structure, different values and different scores.
        ema = {k: v + 1 for k, v in state.items()}
        if mutate_state:
            mutate_state(state)
        state_sha = model_state_sha256(state)
        plan = {
            "campaign": "e02v2-20261129",
            "phase": "train",
            "code_commit": "c" * 40,
            "candidate": "11s-640",
            "include_11s_640": True,
            "policy": "whole",
            "precision": "fp32",
            "init_state_sha256_by_seed": {"1": "f" * 64},
            "subset_complete": "b" * 64,
            "noise_profile_sha256": "a" * 64,
            "training_policy": {"mosaic_off_scope": scope},
            "representative_weights": "raw",
        }
        inputs = {
            **policy_identity(plan),
            "arm": arm,
            "init_state_sha256": "f" * 64,
            **{
                k: plan[k]
                for k in (
                    "candidate",
                    "code_commit",
                    "policy",
                    "precision",
                    "subset_complete",
                    "noise_profile_sha256",
                )
            },
        }
        edit("plan", plan)
        run = f"e02v2-{arm}-seed1"
        work = tmp_path.resolve() / "synthetic"
        runs, checkpoints = (work / "e02v2" / d / run for d in ("runs", "checkpoints"))
        number = 20 * phase
        ck = checkpoints / f"round_{number:04d}.pt"
        extra = {
            "phase": phase,
            "representative_weights": "raw",
            "ema_sha256": model_state_sha256(ema),
            "val_by_weights": {"raw": {"score": 0.25}, "ema": {"score": 0.9}},
        }
        identity = {"run_id": run, "round": number, "epochs_done": 5 * number}
        payload = {
            "schema": CKPT_SCHEMA,
            **identity,
            "config_sha256": cfg_sha,
            "inputs": deepcopy(inputs),
            "model_state": state,
            "model_state_sha256": state_sha,
            "ema_state": {"shadow": ema},
            "extra": deepcopy(extra),
        }
        edit("payload", payload)
        if mirror:
            seal(ck, checkpoint_bytes({**payload, "model_state": ema}))
        ck_sha = seal(
            ck.with_name(f"{ck.stem}.attempt2.pt") if mirror else ck, checkpoint_bytes(payload)
        )
        ck_id = {"name": ck.name, "sha256": ck_sha}
        metric = {
            "schema": METRICS_SCHEMA,
            **identity,
            "extra": extra,
            "val": {"score": 0.25},
            "model_state_sha256": state_sha,
            "checkpoint": deepcopy(ck_id),
        }
        edit("metric", metric)
        plan_path = work / "approvals/e02v2_train_go_20261129.json"
        plan_sha = new_json(plan_path, plan)
        cfg_file = {"config": cfg, "config_sha256": cfg_sha}
        edit("config_pub", cfg_file)
        request = {
            "arm": arm,
            "seed": 1,
            "phase": phase,
            "round": number,
            "representative_weights": "raw",
            "checkpoint_sha256": ck_sha,
            "train_approval_sha256": plan_sha,
            "config_file_sha256": seal(runs / "config.json", json_bytes(cfg_file)),
            "metrics_sha256": seal(runs / f"metrics_round_{number:04d}.json", json_bytes(metric)),
        }
        if phase == 2:
            result = {
                "schema": RESULT_SCHEMA,
                "status": "complete",
                "arch": "yolo11s",
                "arm": arm,
                "seed": 1,
                "run_id": run,
                "inputs": inputs,
                "selection": {
                    "round": number,
                    "checkpoint": ck_id,
                    "representative_weights": "raw",
                },
            }
            edit("result", result)
            request["result_sha256"] = seal(runs / "result.json", json_bytes(result))
        edit("request", request)
        args = Namespace(
            work=work,
            out=tmp_path / "out",
            reference=work / "synthetic-val",
            approval=tmp_path / "roots.json",
            request=tmp_path / "request.json",
        )
        args.reference.mkdir()
        new_json(args.approval, {"approval": "unit test", "approved_roots": [str(work)]})
        args.request_sha256 = new_json(args.request, request)
        return args, state_sha, ck, runs

    return make


@pytest.mark.parametrize(
    ("phase", "scope", "arm"), [(1, "run", "local-s2"), (2, "stage", "fedavg-s1-s2")]
)
def test_loads_raw_despite_higher_ema_score_and_other_attempt(make_case, phase, scope, arm):
    from training.checkpoint import model_state_sha256

    args, expected, ck, _ = make_case(phase=phase, scope=scope, arm=arm, mirror=True)
    request = strict_json(args.request.read_bytes())
    model, src = raw.load_raw(args.work, request, args.request_sha256)
    assert model_state_sha256(model.state_dict()) == src["model_state_sha256"] == expected
    assert src["weight_key"] == "model_state" and src["representative_weights"] == "raw"
    assert src["mosaic_off_scope"] == scope and src["round"] == phase * 20
    assert src["checkpoint_sha256"] == sha256_file(ck.with_name(ck.stem + ".attempt2.pt"))
    assert sha256_file(ck) != src["checkpoint_sha256"]
    assert ("result_sha256" in src) == (phase == 2)


@pytest.mark.parametrize(
    ("where", "key", "value", "match"),
    [
        ("request", "round", 40, "export request"),
        ("request", "seed", 0, "no sealed"),
        ("request", "arm", "../pooled", "arm"),
        ("request", "metrics_sha256", "0" * 64, "no sealed"),
        ("request", "train_approval_sha256", "0" * 64, "approval digest"),
        ("request", "representative_weights", "ema", "export request"),
        ("plan", "representative_weights", None, "training approval"),
        ("metric", "checkpoint.name", "round_0040.pt", "do not pin"),
        ("metric", "checkpoint.sha256", "0" * 64, "do not pin"),
        ("metric", "run_id", "e02v2-fedavg-s1-s3-seed1", "run_id"),
        ("metric", "extra.phase", 2, "phase"),
        ("metric", "epochs_done", 200, "epochs_done"),
        ("metric", "model_state_sha256", "d" * 64, "raw identity"),
        ("config_pub", "config_sha256", "0" * 64, "config differs"),
        ("cfg", "model.arch", "yolo11m", "config differs"),
        ("cfg", "model.imgsz", [960, 960], "config differs"),
        ("cfg", "seed", 2, "config differs"),
        ("cfg", "data.det_classes", [303, 302], "config differs"),
        ("cfg", "e02_augment.mosaic_off_scope", "run", "config differs"),
        ("payload", "inputs.training_policy_sha256", "0" * 64, "training_policy_sha256"),
        ("payload", "inputs.arm", "fedavg-s2-s3", "checkpoint inputs"),
        ("payload", "extra.representative_weights", None, "representative_weights"),
        ("payload", "round", 40, "round"),
        ("payload", "config_sha256", "0" * 64, "config_sha256"),
        ("payload", "model_state", None, "missing raw"),
        ("payload", "model_state", "use_ema", "raw state digest"),
        ("result", "status", "aborted_safety", "status"),
        ("result", "seed", 2, "seed"),
        ("result", "selection.round", 20, "round"),
        ("result", "selection.representative_weights", "ema", "representative"),
        ("result", "selection.checkpoint.sha256", "d" * 64, "checkpoint"),
    ],
)
def test_refuses_inconsistent_publication(make_case, where, key, value, match):
    def change(section, doc):
        if section != where:
            return
        target = doc
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        if value is None:
            target.pop(parts[-1])
        else:
            target[parts[-1]] = doc["ema_state"]["shadow"] if value == "use_ema" else value

    args, *_ = make_case(phase=2 if where == "result" else 1, edit=change)
    with pytest.raises(ValueError, match=match):
        raw.convert(args)
    assert not args.out.exists()


@pytest.mark.parametrize(
    "defect", ["request", "bytes", "sha", "marker", "missing", "wrong_attempt", "final_missing"]
)
def test_requires_complete_approved_bytes(make_case, defect):
    args, _, ck, runs = make_case(phase=2, mirror=defect == "wrong_attempt")
    if defect == "request":
        args.request.write_bytes(args.request.read_bytes() + b" ")
    elif defect == "bytes":
        ck.write_bytes(ck.read_bytes() + b"!")
    elif defect == "sha":
        ck.with_name(ck.name + ".sha256").write_text(f"{sha256_file(ck)}  wrong.pt\n")
    elif defect == "marker":
        seal_path = ck.with_name(ck.name + ".complete.json")
        doc = strict_json(seal_path.read_bytes())
        seal_path.write_bytes(json_bytes({**doc, "size": 0}))
    elif defect == "missing":
        ck.with_name(ck.name + ".complete.json").unlink()
    elif defect == "wrong_attempt":
        ck.with_name(ck.stem + ".attempt2.pt.complete.json").unlink()
    else:
        (runs / "result.json.complete.json").unlink()
    with pytest.raises(ValueError):
        raw.convert(args)
    assert not args.out.exists()


@pytest.mark.parametrize("defect", ["key", "integer_buffer", "shape", "dtype", "nan", "inf"])
def test_strict_tensors_even_if_the_declared_hash_matches(make_case, defect):
    import torch

    def change(state):
        if defect == "key":
            state["other"] = state.pop("weight")
        elif defect == "integer_buffer":
            state["counter"] = state["counter"].float()
        elif defect == "shape":
            state["weight"] = state["weight"].flatten()
        elif defect == "dtype":
            state["weight"] = state["weight"].double()
        else:
            state["weight"] = torch.full_like(state["weight"], float(defect))

    args, *_ = make_case(mutate_state=change)
    with pytest.raises(ValueError, match="state keys|invalid checkpoint tensor"):
        raw.convert(args)
    assert not args.out.exists()


def synthetic_val(_root, hw):
    from export import synth

    # Two distinct generated frames repeated across 50 aliases; no dataset is opened.
    frames = [synth.make_inputs("pattern", 1, *hw, seed=i) for i in range(2)]
    hashes = [digest(x.tobytes()) for x in frames]
    for i in range(50):
        yield (
            f"test-{i:02d}",
            {"sha256": hashes[i % 2], "width": hw[1], "height": hw[0]},
            frames[i % 2],
        )


@pytest.mark.resource_heavy
def test_random_yolo_stage_end_through_real_fp16(make_case, monkeypatch):
    import torch

    torch.set_num_threads(1)
    args, expected, *_ = make_case(full=True)
    monkeypatch.setattr(demo_interim, "val50", synthetic_val)
    doc = raw.convert(args)
    assert doc["source"]["model_state_sha256"] == expected
    assert doc["reference_images"] == 50 and doc["source"]["representative_weights"] == "raw"
    assert (args.out / "embed/yolo11s_640_fp16.tflite").read_bytes()[4:8] == b"TFL3"
    assert (args.out / "COMPLETE.json").is_file()


@pytest.fixture
def runtimes(monkeypatch):
    """Keep both Python publication paths real; replace only the detector/compiled engines."""
    from export import cli, e01_checkpoint, e01_evaluate, manifest, runners, to_onnx, to_tflite

    state = {"bad_mobile": False}

    class Runner:
        input_dtype = np.dtype("float32")

        def __init__(self, *, pixels=False, mobile=False):
            self.pixels, self.mobile = pixels, mobile
            self.inp = {"shape": [1, 640, 640, 3], "quantization": (0.0, 0)}
            self.outs = [
                {"shape": np.array([1, 6, manifest.anchors(640, 640)]), "dtype": np.float32}
            ]

        def run(self, x):
            arr = np.zeros(self.outs[0]["shape"], np.float32)
            arr[0, :4, 0] = np.array([0.5, 0.5, 0.25, 0.25]) * (640 if self.pixels else 1)
            arr[0, 4, 0] = 0 if self.mobile and state["bad_mobile"] else 0.85
            return [arr]

    def onnx(model, hw, path, opset):
        path.write_bytes(json_bytes([cli.weights_sha256(model), hw, opset]))

    def tflite(path, dest, stem, precisions):
        assert precisions == ["fp16"]
        artifact = dest / f"{stem}_fp16.tflite"
        artifact.write_bytes(b"test-fp16 " + path.read_bytes())
        return {"artifacts": {"fp16": artifact}}

    monkeypatch.setattr(e01_checkpoint, "export_copy", lambda m, **kw: m)
    monkeypatch.setattr(e01_evaluate, "PytorchRunner", lambda m: Runner(pixels=True))
    monkeypatch.setattr(runners, "TorchRunner", lambda m: Runner())
    monkeypatch.setattr(runners, "OrtRunner", lambda path: Runner())
    monkeypatch.setattr(runners, "LiteRtRunner", lambda path: Runner(mobile=True))
    monkeypatch.setattr(to_onnx, "export_onnx", onnx)
    monkeypatch.setattr(to_tflite, "convert", tflite)
    monkeypatch.setattr(demo_interim, "val50", synthetic_val)
    return state


def test_failure_discards_partial_export_then_same_request_reuses_complete(
    make_case, runtimes, monkeypatch
):
    args, expected, *_ = make_case()
    runtimes["bad_mobile"] = True
    with pytest.raises(ValueError, match="numeric gate"):
        raw.convert(args)
    assert not args.out.exists() and not list(args.out.parent.glob(".e02v2-raw-*"))
    runtimes["bad_mobile"] = False
    doc = raw.convert(args)
    assert doc["source"]["model_state_sha256"] == expected
    assert doc["reference_images"] == 50
    monkeypatch.setattr(
        demo_interim, "export_loaded", lambda *a, **kw: pytest.fail("unexpected rebuild")
    )
    assert raw.convert(args) == doc
    # A newly pinned request has a different identity, even if it requests the same round.
    args.request.write_bytes(args.request.read_bytes() + b" ")
    args.request_sha256 = sha256_file(args.request)
    with pytest.raises(ValueError, match="source mismatch"):
        raw.convert(args)


@pytest.mark.parametrize(
    "path",
    [
        "export_manifest.json",
        "embed/yolo11s_640_fp16.json",
        "embed/yolo11s_640_fp16.tflite",
        "yolo11s_640.onnx",
        "comparisons.json",
        "reference_fp16.json",
        "COMPLETE.json",
    ],
)
def test_reuse_checks_all_output_bytes(make_case, runtimes, path):
    args, *_ = make_case()
    raw.convert(args)
    target = args.out / path
    if path == "COMPLETE.json":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" ")
    from export.manifest import ArtifactMismatch

    with pytest.raises((FileNotFoundError, ValueError, ArtifactMismatch)):
        raw.convert(args)


@pytest.mark.parametrize("selection", ["raw", "ema"])
def test_selected_interim_output_byte_equivalence(tmp_path, monkeypatch, runtimes, selection):
    """Run the pre-refactor producer and the new entry point on the same two-weight publication."""
    import torch
    from ultralytics.nn import tasks

    baseline = "7a14fa638db058db55cf67cf77ed256898664942"
    baseline_repo = os.environ.get("E02V2_BASELINE_REPO")
    if not baseline_repo:
        pytest.skip("E02V2_BASELINE_REPO requires a separately supplied historical checkout")
    old = ModuleType("interim_baseline")
    old.__file__ = demo_interim.__file__
    source = subprocess.check_output(
        ["git", "-C", baseline_repo, "show", f"{baseline}:export/demo_interim.py"]
    )
    exec(compile(source, old.__file__, "exec"), old.__dict__)  # noqa: S102 (pinned repository revision)
    monkeypatch.setattr(old, "val50", synthetic_val)
    monkeypatch.setattr(tasks, "DetectionModel", lambda *a, **kw: torch.nn.Linear(2, 1))
    entries = {}
    for weight, val in (("raw", 1.25), ("ema", 2.5)):
        ck = tmp_path / f"demo_last_{weight}.pt"
        torch.save({"weight": torch.full((1, 2), val), "bias": torch.tensor([val])}, ck)
        entries[weight] = {
            "path": ck.name,
            "sha256": sha256_file(ck),
            "nc": 2,
            "aihub_ids_in_output_order": [302, 303],
            "arch_yaml": "yolo11s.yaml",
            "input_wh": [640, 640],
        }
    selected = entries[selection]
    report = {
        "selected_checkpoint": selected["path"],
        "checkpoint": selected,
        "checkpoints": entries,
    }
    report_sha = seal(tmp_path / "val_report.json", json_bytes(report))
    approval = tmp_path / "roots.json"
    new_json(approval, {"approval": "unit test", "approved_roots": [str(tmp_path)]})

    def run(module, name):
        out = tmp_path / name
        module.convert(
            Namespace(
                candidate=None,
                checkpoint=tmp_path / selected["path"],
                checkpoint_sha256=selected["sha256"],
                val_report_sha256=report_sha,
                approval=approval,
                reference=tmp_path,
                out=out,
            )
        )
        return {
            p.relative_to(out).as_posix(): sha256_file(p) for p in out.rglob("*") if p.is_file()
        }

    previous = run(old, "baseline")
    assert len(previous) == 6
    assert run(demo_interim, "current") == previous
    assert (
        strict_json((tmp_path / "current/export_manifest.json").read_bytes())["source"]["sha256"]
        == selected["sha256"]
    )


def test_reads_b_run_recorder_publication(make_case):
    from training.checkpoint import RunRecorder, model_state_sha256, read_checkpoint
    from training.config import TrainConfig

    args, expected, ck, runs = make_case()
    payload = read_checkpoint(ck)
    cfg = TrainConfig.model_validate(strict_json((runs / "config.json").read_bytes())["config"])
    work = args.work / "mirror-fixture"
    recorder = RunRecorder(
        cfg, work=args.work / "vm", run_id=payload["run_id"], mirror=work / "e02v2"
    )
    recorder.begin(data_inputs=payload["inputs"])
    report = recorder.end_round(
        20,
        epochs_done=100,
        score=0.25,
        val={"score": 0.25},
        counters={},
        state_dict=payload["model_state"],
        ema_state=payload["ema_state"],
        extra=payload["extra"],
    )
    assert not recorder.sync_failures
    published_runs = recorder.mirror.dir("runs")
    approval = Path("approvals/e02v2_train_go_20261129.json")
    new_bytes(work / approval, (args.work / approval).read_bytes())
    request = strict_json(args.request.read_bytes())
    request.update(
        config_file_sha256=sha256_file(published_runs / "config.json"),
        metrics_sha256=sha256_file(published_runs / "metrics_round_0020.json"),
        checkpoint_sha256=report["checkpoint"]["sha256"],
    )
    model, source = raw.load_raw(work, request, digest(json_bytes(request)))
    assert model_state_sha256(model.state_dict()) == source["model_state_sha256"] == expected


def test_rejects_state_changed_by_model_load(make_case, monkeypatch):
    args, *_ = make_case()
    load = demo_interim.load_state

    def corrupt(model, state):
        load(model, state)
        model.counter.add_(1)

    monkeypatch.setattr(demo_interim, "load_state", corrupt)
    with pytest.raises(ValueError, match="loaded raw state digest"):
        raw.convert(args)
    assert not args.out.exists()

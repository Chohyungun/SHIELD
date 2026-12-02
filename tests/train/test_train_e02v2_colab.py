from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

import pytest

from training import e02v2_colab
from training.checkpoint import round_metrics_name
from training.config import config_sha256
from training.e02_batch import RoundStatus
from training.e02v2_benchmark import CANDIDATES, OVERLAY_SHA256, approved_candidates
from training.e02v2_colab import (
    CAMPAIGN,
    PILOT_APPROVAL,
    TRAIN_APPROVAL,
    data_identity,
    require_plan,
    selection_report,
)
from training.e02v2_eval import MACRO_F1_POINT, MACRO_F1_RULE
from training.e02v2_notebooks import build_notebooks
from training.e02v2_policy import DEFAULT_POLICY, policy_identity, training_policy, training_tuning
from training.e02v2_rounds import ARMS
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.store import publish_bytes

COMMIT = "1" * 40
DATA = "2" * 64


def _pin(work, name, content):
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pretty_json_bytes(content))
    return {"rel": name, "sha256": sha256_file(path)}


def _phone_gate(
    work, times=(60.0, 90.0, 95.0), name="status/phone_gate_20261201.json", *, include_640=False
):
    rows = {
        candidate: {
            "artifact_sha256": "a" * 64,
            "session_p50_ms": [ms, ms + 1, ms - 1],
            "p50_ms": ms,
            "tile_count": tiles,
        }
        for candidate, ms, tiles in zip(CANDIDATES, times, (6, 6, 2), strict=True)
    }
    if include_640:
        rows["11s-640"] = {
            "artifact_sha256": "b" * 64,
            "session_p50_ms": [24.0, 25.0, 26.0],
            "p50_ms": 25.0,
            "tile_count": 8,
        }
    gate = {
        "schema": "nova508.e02v2.phone-gate/v1",
        "limit_ms": 200,
        "delegate": "gpu",
        "precision": "fp16",
        "reference_image_size": [1080, 1920],
        "candidates": rows,
    }
    return _pin(work, name, gate)


def _approval(
    work,
    phase,
    gpu_class="a100",
    precision="fp32",
    policy=None,
    representative=None,
    *,
    include_640=False,
):
    gpu = {"h100": "NVIDIA H100 80GB HBM3", "a100": "NVIDIA A100-SXM4-40GB", "l4": "NVIDIA L4"}[
        gpu_class
    ]
    plan = {
        "campaign": CAMPAIGN,
        "code_commit": COMMIT,
        "phase": phase,
        "subset_complete": DATA,
        "gpu_class": gpu_class,
        "precision": precision,
        "noise_seed": 35,
        "arrivals": {"rel": "synthetic.json", "sha256": DATA},
    }
    if policy is not None:
        plan.update(training_policy=policy, noise_profile_sha256="4" * 64)
    if representative is not None:
        plan.update(representative_weights=representative, noise_profile_sha256="4" * 64)
    if include_640:
        plan["include_11s_640"] = True
    candidates = approved_candidates(plan)
    plan["benchmarks"] = {
        candidate: _pin(
            work,
            f"status/benchmark_{candidate}_{gpu_class}.json",
            {
                "candidate": candidate,
                "gpu": gpu,
                "gpu_class": gpu_class,
                "subset_complete": DATA,
                "assembly_input_overlay_sha256": OVERLAY_SHA256,
                "precision": "float32" if precision == "fp32" else precision,
                "workers": 0,
                "physical_batch": 8,
                **({"include_11s_640": True} if candidate == "11s-640" else {}),
                **({"mosaic": e02v2_colab.benchmark_mosaic(plan)} if policy is not None else {}),
            },
        )
        for candidate in candidates
    }
    if phase == "train":
        reports = {}
        values = {"11s-640": 0.95, "11s-960": 0.7, "11m-960": 0.8, "11m-1280": 0.9}
        for candidate in candidates:
            value = values[candidate]
            val = {"small_recall": value, "noise_recall": value, "fp_per_normal": 0.05}
            other = val | {"small_recall": 1.6 - value, "noise_recall": 1.6 - value}
            validations = {
                "ema": {"whole": val, "tiles": val | {"small_recall": value + 0.04}},
                "raw": {"whole": other, "tiles": other},
            }
            reports[candidate] = {
                **_pin(
                    work,
                    f"status/{candidate}.json",
                    {
                        "candidate": candidate,
                        "code_commit": COMMIT,
                        "gpu_class": gpu_class,
                        "benchmark_sha256": plan["benchmarks"][candidate]["sha256"],
                        "data": data_identity(plan),
                        "batch": 8,
                        "workers": 0,
                        "init_state_sha256": "3" * 64,
                        "noise_profile_sha256": "4" * 64,
                        "validation": validations[representative or "ema"],
                        **({"validation_by_weights": validations} if representative else {}),
                    },
                ),
                "seed0_finish": "2026-12-04T11:59:00+09:00",
            }
        plan.update(
            candidate="11s-640" if include_640 else "11m-1280",
            policy="tiles",
            pilot_reports=reports,
            phone_gate=_phone_gate(work, include_640=include_640),
        )
    return plan


def test_pilot_checks_identity_and_benchmark_gpu(tmp_path):
    with pytest.raises(PermissionError, match="Missing integrated pilot"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    plan = _approval(tmp_path, "pilot", "h100")
    no_gpu = {key: value for key, value in plan.items() if key != "gpu_class"}
    _pin(tmp_path, f"approvals/{PILOT_APPROVAL}", no_gpu)
    with pytest.raises(ValueError, match="must specify a measured GPU class"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    _pin(tmp_path, f"approvals/{PILOT_APPROVAL}", plan)
    with pytest.raises(PermissionError, match="different campaign"):
        require_plan(tmp_path, "9" * 40, "pilot", "11s-960")
    _, model, batch, workers, report = require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    assert (model, batch, workers, report["gpu_class"]) == ("11s-960", 8, 0, "h100")
    _pin(tmp_path, f"approvals/{PILOT_APPROVAL}", plan | {"gpu_class": "a100"})
    with pytest.raises(PermissionError, match="Benchmark result"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")


def test_train_go_binds_verified_candidate_and_val_inputs(tmp_path):
    plan = _approval(tmp_path, "train")
    with pytest.raises(PermissionError, match="Missing integrated train"):
        require_plan(tmp_path, COMMIT, "train")
    name = f"approvals/{TRAIN_APPROVAL}"
    _pin(tmp_path, name, plan)
    approved, candidate, *_ = require_plan(tmp_path, COMMIT, "train")
    assert candidate == "11m-1280"
    assert approved["precision"] == "fp32"
    assert approved["init_state_sha256_by_seed"] == {"0": "3" * 64}
    assert approved["noise_profile_sha256"] == "4" * 64
    _pin(tmp_path, name, plan | {"init_state_sha256_by_seed": {"0": "5" * 64}})
    with pytest.raises(PermissionError, match="selected pilot initialization"):
        require_plan(tmp_path, COMMIT, "train")
    _pin(tmp_path, name, plan | {"candidate": "11m-960"})
    with pytest.raises(PermissionError, match="inference policy"):
        require_plan(tmp_path, COMMIT, "train")
    _pin(tmp_path, name, plan | {"noise_seed": 1})
    with pytest.raises(PermissionError, match="frozen data"):
        require_plan(tmp_path, COMMIT, "train")


def test_candidate_640_requires_pinned_approvals_and_tagged_benchmark(tmp_path):
    plan = _approval(tmp_path, "pilot", include_640=True)
    name = f"approvals/{PILOT_APPROVAL}"
    for key in ({}, {"include_11s_640": False}):
        without_640 = {k: v for k, v in plan.items() if k != "include_11s_640"} | key
        _pin(tmp_path, name, without_640)
        with pytest.raises(PermissionError, match="Candidate is not enabled"):
            require_plan(tmp_path, COMMIT, "pilot", "11s-640")
    digest = _pin(tmp_path, name, plan)["sha256"]
    with pytest.raises(PermissionError, match="common approval checksum"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-640")
    assert (
        require_plan(tmp_path, COMMIT, "pilot", "11s-640", approval_sha256=digest)[1] == "11s-640"
    )

    bench_path = plan["benchmarks"]["11s-640"]["rel"]
    bench = json.loads((tmp_path / bench_path).read_bytes())
    for changes, message in [
        ({"include_11s_640": False}, "640 benchmark must record"),
        ({"mosaic": 0}, "Benchmark mosaic"),
    ]:
        plan["benchmarks"]["11s-640"] = _pin(tmp_path, bench_path, bench | changes)
        digest = _pin(tmp_path, name, plan)["sha256"]
        with pytest.raises(PermissionError, match=message):
            require_plan(tmp_path, COMMIT, "pilot", "11s-640", approval_sha256=digest)


def test_candidate_640_freezes_four_reports_and_selects_640_config(tmp_path):
    plan = _approval(tmp_path, "train", include_640=True)
    name = f"approvals/{TRAIN_APPROVAL}"
    digest = _pin(tmp_path, name, plan)["sha256"]
    with pytest.raises(PermissionError, match="common approval checksum"):
        require_plan(tmp_path, COMMIT, "train", approval_sha256="0" * 64)
    approved, candidate, batch, workers, _ = require_plan(
        tmp_path, COMMIT, "train", approval_sha256=digest
    )
    assert (candidate, approved["policy"], batch, workers) == ("11s-640", "tiles", 8, 0)
    assert approved["selection"]["phone_p50_ms"]["11s-640"] == 25
    assert data_identity(approved)["include_11s_640"] is True
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("{}")
    cfg = e02v2_colab._cfg(
        Path.cwd(), overlay, candidate, "fedavg", 0, "train", DATA, batch, workers, plan=approved
    )
    assert cfg.model.arch == "yolo11s" and tuple(cfg.model.imgsz) == (640, 640)
    for field in ("benchmarks", "pilot_reports"):
        for candidates in (
            {k: v for k, v in plan[field].items() if k != "11s-640"},
            plan[field] | {"unapproved": {}},
        ):
            with pytest.raises(PermissionError, match="exactly match the candidate list"):
                selection_report(tmp_path, plan | {field: candidates})
    pin = plan["pilot_reports"]["11m-960"]
    saved = json.loads((tmp_path / pin["rel"]).read_bytes())
    del saved["data"]["include_11s_640"]
    pin.update(_pin(tmp_path, pin["rel"], saved))
    with pytest.raises(PermissionError, match="different frozen data"):
        selection_report(tmp_path, plan)


def test_candidate_opt_in_omission_and_false_match_baseline(tmp_path):
    plan = _approval(tmp_path, "train")
    disabled = plan | {"include_11s_640": False}
    assert data_identity(disabled) == data_identity(plan)
    assert selection_report(tmp_path, disabled) == selection_report(tmp_path, plan)
    overlay = Path("configs/train/e02_v1.yaml")
    # SHA-256s of the baseline 8562f93 configurations for this fixture.
    expected = {
        "pilot": "8c025adc0cdad484c9fabf68cfd01c0f8d092b74255d186272b1c0df44d0482e",
        "pooled": "86964aeaa3c2056099fb574d93ffc21bec5c17385ed3936155c4b7ec96754775",
        "fedavg": "b6a6b3da185e4851c61b7c511f0db1c65401a39e7e7dec3e0c3d80f15cabdd5f",
        "local-s1": "b921d0cdd157b85b3c1b00d228fc477b5b4822cc855180e7d2af04ed7d0dbd47",
        "local-s2": "cfd4d1e01a7a1a4d6b4be563218d671aa2313ce54c8b32bff6374b8e2094cc05",
        "local-s3": "02429b472809dd10b5a9ee2204c7e88c0d4a86e7e5ddb04728fe68bc38cc684b",
    }
    for phase, arm in [("pilot", "pooled"), *(("train", arm) for arm in ARMS)]:
        key = "pilot" if phase == "pilot" else ("fedavg" if arm.startswith("fedavg") else arm)
        args = (Path.cwd(), overlay, "11s-960", arm, 0, phase, DATA, 8, 0)
        implicit = e02v2_colab._cfg(*args, plan=plan)
        explicit = e02v2_colab._cfg(*args, plan=disabled)
        assert implicit.model_dump(mode="json") == explicit.model_dump(mode="json")
        assert config_sha256(implicit) == config_sha256(explicit) == expected[key]


@pytest.mark.parametrize("rule", ["four_metric_mean", "diagnosis_first"])
def test_selection_rule_can_be_chosen_after_pilots_and_requires_the_train_pin(tmp_path, rule):
    plan = _approval(tmp_path, "train")
    legacy = selection_report(tmp_path, plan)
    for pin, score in zip(plan["pilot_reports"].values(), (0.96, 0.5, 0.3), strict=True):
        rel = pin["rel"]
        saved = json.loads((tmp_path / rel).read_bytes())
        for view in saved["validation"].values():
            view["selection_metrics"] = {
                "map50": score,
                "defect_photo_match": round(score * 100),
                "defect_photos": 100,
            }
        pin.update(_pin(tmp_path, rel, saved))
    assert selection_report(tmp_path, plan) == legacy
    assert selection_report(tmp_path, plan | {"selection_rule": "recall_v1"}) == legacy

    new_plan = plan | {"selection_rule": rule, "candidate": "11s-960", "policy": "whole"}
    assert data_identity(new_plan) == data_identity(plan)
    name = f"approvals/{TRAIN_APPROVAL}"
    digest = _pin(tmp_path, name, new_plan)["sha256"]
    with pytest.raises(PermissionError, match="common approval checksum"):
        require_plan(tmp_path, COMMIT, "train")
    approved, chosen, *_ = require_plan(tmp_path, COMMIT, "train", approval_sha256=digest)
    assert chosen == "11s-960" and approved["selection"]["selection_rule"] == rule
    assert set(approved["selection"]["candidate_scores"]) == set(CANDIDATES)
    assert set(approved["selection"]["view_scores"]) == {"whole", "tiles"}
    assert json.loads(json.dumps(approved["selection"])) == approved["selection"]

    _pin(tmp_path, name, new_plan | {"selection_rule": "unknown"})
    with pytest.raises(ValueError, match="Selection rule must be"):
        require_plan(tmp_path, COMMIT, "train")


def test_macro_f1_binds_pilot_raw_counts_and_both_approval_pins(tmp_path):
    pilot = _approval(tmp_path, "pilot", representative="raw") | {"selection_rule": MACRO_F1_RULE}
    pilot_file = f"approvals/{PILOT_APPROVAL}"
    digest = _pin(tmp_path, pilot_file, pilot)["sha256"]
    with pytest.raises(PermissionError, match="common approval checksum"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    assert require_plan(tmp_path, COMMIT, "pilot", "11s-960", approval_sha256=digest)[0] == pilot
    bad = _pin(tmp_path, pilot_file, pilot | {"representative_weights": "ema"})["sha256"]
    with pytest.raises(PermissionError, match="approved raw weights"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960", approval_sha256=bad)

    legacy = _approval(tmp_path, "train", representative="raw")
    plan = legacy | {"selection_rule": MACRO_F1_RULE, "candidate": "11m-960", "policy": "whole"}
    with pytest.raises(PermissionError, match="different frozen data"):
        selection_report(tmp_path, plan)
    for key, (candidate, pin) in enumerate(plan["pilot_reports"].items()):
        saved = json.loads((tmp_path / pin["rel"]).read_bytes())
        raw = saved["validation_by_weights"]["raw"]
        tp = (50, 90, 60)[key]
        panel = {
            "operating_point": MACRO_F1_POINT,
            "by_category": {
                name: {"tp": tp, "fp": 100 - tp, "fn": 100 - tp} for name in ("scratch", "flaking")
            },
            "macro_f1": 1.0 if candidate == "11s-960" else 0.0,
        }
        for view in raw.values():
            view["selection_metrics"] = {MACRO_F1_RULE: panel}
        saved.update(data=data_identity(plan), validation=raw)
        pin.update(_pin(tmp_path, pin["rel"], saved))
    train_file = f"approvals/{TRAIN_APPROVAL}"
    digest = _pin(tmp_path, train_file, plan)["sha256"]
    with pytest.raises(PermissionError, match="common approval checksum"):
        require_plan(tmp_path, COMMIT, "train")
    approved, candidate, *_ = require_plan(tmp_path, COMMIT, "train", approval_sha256=digest)
    assert candidate == "11m-960"
    assert approved["selection"]["candidate_scores"] == dict(
        zip(CANDIDATES, (0.5, 0.9, 0.6), strict=True)
    )
    assert approved["selection"]["view_scores"] == {"whole": 0.9, "tiles": 0.9}
    assert data_identity(approved)["selection_rule"] == MACRO_F1_RULE
    for arm in ARMS:
        args = (
            Path.cwd(),
            Path("configs/train/e02_v1.yaml"),
            candidate,
            arm,
            0,
            "train",
            DATA,
            8,
            0,
        )
        assert config_sha256(e02v2_colab._cfg(*args, plan=legacy)) == config_sha256(
            e02v2_colab._cfg(*args, plan=approved)
        )


def test_train_approval_must_pin_the_phone_measurement_used_for_selection(tmp_path):
    plan = _approval(tmp_path, "train")
    name = f"approvals/{TRAIN_APPROVAL}"
    gate = plan["phone_gate"]
    _pin(tmp_path, name, plan)
    resolved = require_plan(tmp_path, COMMIT, "train")
    approved, candidate, *_ = resolved
    # Canonical approval and report bytes from 1f4d5ff with the rule omitted.
    assert sha256_bytes(pretty_json_bytes(resolved)) == (
        "685ecbdd6cd4dcc5c3199b92ee49ecc4fa69c27311829804821f06855185ec62"
    )
    assert sha256_bytes(pretty_json_bytes(selection_report(tmp_path, plan))) == (
        "8ae33567e59374fc6cc50b10791ffa4f4d50e3c6427a4f7471d2cfb9e4bb506c"
    )
    assert candidate == "11m-1280"
    assert approved["selection"] == {
        "phone_condition": "met",
        "phone_p50_ms": {"11s-960": 60.0, "11m-960": 90.0, "11m-1280": 95.0},
        "phone_limit_ms": 200,
        "phone_gate_sha256": gate["sha256"],
        "tiles_excluded_by_phone": False,
    }
    assert selection_report(tmp_path, plan) == approved["selection"] | {
        "candidate": "11m-1280",
        "policy": "tiles",
    }

    _pin(tmp_path, name, {k: v for k, v in plan.items() if k != "phone_gate"})
    with pytest.raises(PermissionError, match="must pin the S22\\+ phone measurement"):
        require_plan(tmp_path, COMMIT, "train")
    _pin(tmp_path, name, plan | {"phone_gate": gate | {"sha256": "0" * 64}})
    with pytest.raises(PermissionError, match="checksum differs"):
        require_plan(tmp_path, COMMIT, "train")

    slow_tiles = _phone_gate(tmp_path, (60.0, 90.0, 150.0), "status/phone_gate_tiles.json")
    report = selection_report(tmp_path, plan | {"phone_gate": slow_tiles})
    assert (report["candidate"], report["policy"]) == ("11m-1280", "whole")
    assert report["tiles_excluded_by_phone"] is True and report["phone_condition"] == "met"
    _pin(tmp_path, name, plan | {"phone_gate": slow_tiles})
    with pytest.raises(PermissionError, match="inference policy"):
        require_plan(tmp_path, COMMIT, "train")
    _pin(tmp_path, name, plan | {"phone_gate": slow_tiles, "policy": "whole"})
    assert require_plan(tmp_path, COMMIT, "train")[1] == "11m-1280"

    too_slow = _phone_gate(tmp_path, (60.0, 30.0, 250.0), "status/phone_gate_slow.json")
    report = selection_report(tmp_path, plan | {"phone_gate": too_slow})
    assert (report["candidate"], report["policy"]) == ("11m-960", "tiles")
    assert report["phone_condition"] == "met" and report["tiles_excluded_by_phone"] is False
    all_slow = _phone_gate(tmp_path, (300.0, 260.0, 410.0), "status/phone_gate_unmet.json")
    report = selection_report(tmp_path, plan | {"phone_gate": all_slow})
    assert (report["candidate"], report["phone_condition"]) == ("11m-960", "unmet")
    assert report["policy"] == "whole" and report["tiles_excluded_by_phone"] is True


def test_precision_is_explicit_and_matches_measurement(tmp_path):
    plan = _approval(tmp_path, "pilot", "h100", "amp_bf16")
    name = f"approvals/{PILOT_APPROVAL}"
    _pin(tmp_path, name, {k: v for k, v in plan.items() if k != "precision"})
    with pytest.raises(ValueError, match="must specify fp32 or amp_bf16"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    _pin(tmp_path, name, plan | {"precision": "fp32"})
    with pytest.raises(PermissionError, match="Benchmark precision differs"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960")
    _pin(tmp_path, name, plan)
    assert require_plan(tmp_path, COMMIT, "pilot", "11s-960")[0]["precision"] == "amp_bf16"


def test_training_runtime_can_differ_from_the_pilot_measurement(monkeypatch):
    monkeypatch.setattr(e02v2_colab, "resolve_device", lambda _: "synthetic")
    monkeypatch.setattr(e02v2_colab.torch.cuda, "get_device_name", lambda _: "NVIDIA H100 PCIe")
    assert e02v2_colab._require_gpu() == ("synthetic", "NVIDIA H100 PCIe", "h100")
    with pytest.raises(ValueError, match="pilot measurement requires L4"):
        e02v2_colab._require_gpu("l4")


@pytest.mark.parametrize(("phase", "epochs", "off"), [("pilot", 10, 1), ("train", 200, 10)])
def test_mosaic_off_for_final_five_percent_rounded_up(phase, epochs, off, tmp_path):
    overlay = tmp_path / "overlay.json"
    overlay.write_text("{}")
    cfg = e02v2_colab._cfg(Path.cwd(), overlay, "11s-960", "pooled", 0, phase, DATA, 8, 0)
    assert cfg.budget.rounds * cfg.budget.local_epochs == epochs
    assert cfg.e02_augment.mosaic_off_epochs == off


@pytest.mark.parametrize(
    ("overrides", "pilot_off"),
    [
        ({"mosaic_off_epochs": 0}, 0),
        ({"mosaic": 0.5, "mosaic_off_epochs": 11, "ema_decay": 0.5}, 1),
        ({"mosaic_off_epochs": 21}, 2),
        ({"mosaic_off_epochs": 200}, 10),
        ({"mosaic_off_scope": "stage", "mosaic_off_epochs": 0}, 0),
        ({"mosaic_off_scope": "stage", "mosaic_off_epochs": 10}, 1),
        ({"mosaic_off_scope": "stage", "mosaic_off_epochs": 21}, 2),
        ({"mosaic_off_scope": "stage", "mosaic_off_epochs": 100}, 5),
    ],
)
def test_approved_policy_lands_identically_in_all_arms_and_scales_pilot(
    overrides, pilot_off, tmp_path
):
    plan = {"training_policy": overrides}
    policy = DEFAULT_POLICY | overrides
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("{}")
    for arm in ARMS:
        cfg = e02v2_colab._cfg(
            Path.cwd(), overlay, "11s-960", arm, 0, "train", DATA, 8, 0, plan=plan
        )
        assert cfg.e02_augment.mosaic == policy["mosaic"]
        assert cfg.e02_augment.mosaic_off_epochs == policy["mosaic_off_epochs"]
        assert cfg.e02_augment.mosaic_off_scope == policy.get("mosaic_off_scope", "run")
    pilot = e02v2_colab._cfg(
        Path.cwd(),
        overlay,
        "11s-960",
        "pooled",
        0,
        "pilot",
        DATA,
        8,
        0,
        plan=plan,
    )
    assert pilot.e02_augment.mosaic_off_epochs == pilot_off
    assert pilot.e02_augment.mosaic_off_scope == policy.get("mosaic_off_scope", "run")
    profile = e02v2_colab.approved_noise_profile(Path("configs/train/e02v2_noise.yaml"), plan)
    assert profile["ema_decay"] == policy["ema_decay"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"ema_decay": -0.1},
        {"ema_decay": 1},
        {"ema_decay": float("nan")},
        {"ema_decay": True},
        {"mosaic": float("inf")},
        {"mosaic": -0.5},
        {"mosaic_off_epochs": 201},
        {"mosaic_off_scope": "stage", "mosaic_off_epochs": 101},
        {"mosaic_off_scope": "global"},
        {"mosaik": 0.5},
        {"loss_box": 0},
        {"loss_box": float("inf")},
        {"loss_box": True},
        {"scale_min": 0},
        {"scale_min": 1.501},
        {"scale_min": float("nan")},
    ],
)
def test_policy_rejects_invalid_approval_values(overrides):
    with pytest.raises(ValueError):
        training_policy({"training_policy": overrides})


def test_default_policy_preserves_legacy_config_hash_and_identity(tmp_path):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("{}")
    plan = {"training_policy": DEFAULT_POLICY | {"mosaic_off_scope": "run"}}
    assert policy_identity(plan) == {} and data_identity(plan) == data_identity({})
    for phase in ("pilot", "train"):
        args = (Path.cwd(), overlay, "11s-960", "pooled", 0, phase, DATA, 8, 0)
        legacy = e02v2_colab._cfg(*args)
        explicit = e02v2_colab._cfg(*args, plan=plan)
        staged = e02v2_colab._cfg(*args, plan={"training_policy": {"mosaic_off_scope": "stage"}})
        assert config_sha256(legacy) == config_sha256(explicit) != config_sha256(staged)
        assert "mosaic_off_scope" not in explicit.model_dump(mode="json")["e02_augment"]
        assert staged.model_dump(mode="json")["e02_augment"]["mosaic_off_scope"] == "stage"


def test_tuned_values_reach_the_pilot_and_all_eight_arms(tmp_path):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("{}")
    values = {
        "loss_box": 10,
        "scale_min": 0.75,
        "mosaic_off_epochs": 60,
        "mosaic_off_scope": "stage",
    }
    plan = {"training_policy": values, "include_11s_640": True}
    assert policy_identity(plan)["training_policy"] == DEFAULT_POLICY | values
    for phase, arm in [("pilot", "pooled"), *(("train", arm) for arm in ARMS)]:
        args = (Path.cwd(), overlay, "11s-640", arm, 0, phase, DATA, 8, 0)
        cfg = e02v2_colab._cfg(*args, plan=plan)
        assert cfg.loss.box == 10.0 and cfg.loss.cls == 0.5 and cfg.loss.dfl == 1.5
        assert (cfg.augment.scale_min, cfg.augment.scale_max) == (0.75, 1.5)
        assert (cfg.e02_augment.mosaic_off_scope, cfg.e02_augment.mosaic_off_epochs) == (
            "stage",
            3 if phase == "pilot" else 60,
        )
        assert tuple(cfg.model.imgsz) == (640, 640)
        legacy = e02v2_colab._cfg(*args, plan={"include_11s_640": True})
        assert (legacy.loss.box, legacy.augment.scale_min) == (7.5, 0.5)
        assert config_sha256(legacy) != config_sha256(cfg)


def test_new_tuning_requires_same_benchmark_proof_and_same_pilot_policy(tmp_path):
    tuning = {"loss_box": 10.0, "scale_min": 0.75}
    for phase, file in (("pilot", PILOT_APPROVAL), ("train", TRAIN_APPROVAL)):
        plan = _approval(tmp_path, phase, policy=tuning)
        candidate = "11s-960" if phase == "pilot" else plan["candidate"]
        filename = f"approvals/{file}"
        digest = _pin(tmp_path, filename, plan)["sha256"]
        with pytest.raises(PermissionError, match="Benchmark training settings"):
            require_plan(tmp_path, COMMIT, phase, candidate, approval_sha256=digest)
        for name, pin in plan["benchmarks"].items():
            saved = json.loads((tmp_path / pin["rel"]).read_bytes())
            pin.update(_pin(tmp_path, pin["rel"], saved | {"training_tuning": tuning}))
            if phase == "train":
                trial = plan["pilot_reports"][name]
                approved_trial = json.loads((tmp_path / trial["rel"]).read_bytes())
                trial.update(
                    _pin(
                        tmp_path, trial["rel"], approved_trial | {"benchmark_sha256": pin["sha256"]}
                    )
                )
        digest = _pin(tmp_path, filename, plan)["sha256"]
        assert (
            require_plan(tmp_path, COMMIT, phase, candidate, approval_sha256=digest)[1] == candidate
        )
        assert training_tuning(training_policy(plan)) == tuning
        if phase == "train":
            trial = next(iter(plan["pilot_reports"].values()))
            approved_trial = json.loads((tmp_path / trial["rel"]).read_bytes())
            wrong_plan = plan | {"training_policy": tuning | {"scale_min": 0.65}}
            trial.update(
                _pin(tmp_path, trial["rel"], approved_trial | {"data": data_identity(wrong_plan)})
            )
            digest = _pin(tmp_path, filename, plan)["sha256"]
            with pytest.raises(PermissionError, match="different frozen data"):
                require_plan(tmp_path, COMMIT, phase, candidate, approval_sha256=digest)


def test_benchmark_matches_mosaic_in_the_first_pilot_stage():
    run = {"mosaic": 0.5, "mosaic_off_epochs": 100}
    stage = run | {"mosaic_off_scope": "stage"}
    assert e02v2_colab.benchmark_mosaic({"training_policy": run}) == 0.5
    assert e02v2_colab.benchmark_mosaic({"training_policy": stage}) == 0
    assert (
        e02v2_colab.benchmark_mosaic({"training_policy": stage | {"mosaic_off_epochs": 80}}) == 0.5
    )


def test_nondefault_policy_requires_pin_and_all_pilot_policies_and_profiles_match(tmp_path):
    policy = {"mosaic": 0.5, "mosaic_off_epochs": 0, "ema_decay": 0.5}
    plan = _approval(tmp_path, "train", policy=policy)
    file = f"approvals/{TRAIN_APPROVAL}"
    digest = _pin(tmp_path, file, plan)["sha256"]
    for wrong in (None, "0" * 64):
        with pytest.raises(PermissionError, match="common approval checksum"):
            require_plan(tmp_path, COMMIT, "train", approval_sha256=wrong)
    assert require_plan(tmp_path, COMMIT, "train", approval_sha256=digest)[1] == "11m-1280"
    # Even an unselected pilot must carry the common profile and policy.
    pinned = plan["pilot_reports"]["11s-960"]
    rel = pinned["rel"]
    clean = json.loads((tmp_path / rel).read_bytes())
    for changed in (
        {"data": data_identity(plan | {"training_policy": {"mosaic": 0.1}})},
        {"noise_profile_sha256": "5" * 64},
    ):
        pinned.update(_pin(tmp_path, rel, clean | changed))
        digest = _pin(tmp_path, file, plan)["sha256"]
        with pytest.raises(PermissionError, match="Candidate trial"):
            require_plan(tmp_path, COMMIT, "train", approval_sha256=digest)


def test_nondefault_mosaic_requires_matched_benchmark_and_keeps_trial_identity(tmp_path):
    plan = _approval(tmp_path, "pilot", policy={"mosaic": 0.5})
    pin = plan["benchmarks"]["11s-960"]
    report = json.loads((tmp_path / pin["rel"]).read_bytes())
    digest = _pin(tmp_path, f"approvals/{PILOT_APPROVAL}", plan)["sha256"]
    assert (
        require_plan(tmp_path, COMMIT, "pilot", "11s-960", approval_sha256=digest)[4]["mosaic"]
        == 0.5
    )
    pin.update(_pin(tmp_path, pin["rel"], report | {"mosaic": 1.0}))
    digest = _pin(tmp_path, f"approvals/{PILOT_APPROVAL}", plan)["sha256"]
    with pytest.raises(PermissionError, match="Benchmark mosaic"):
        require_plan(tmp_path, COMMIT, "pilot", "11s-960", approval_sha256=digest)


@pytest.mark.parametrize(("basis", "candidate"), [("raw", "11s-960"), ("ema", "11m-1280")])
def test_pilot_selection_uses_the_same_approved_weights_across_candidates(
    tmp_path, basis, candidate
):
    plan = _approval(tmp_path, "train", representative=basis)
    assert selection_report(tmp_path, plan)["candidate"] == candidate
    pin = plan["pilot_reports"]["11m-960"]
    path = tmp_path / pin["rel"]
    saved = json.loads(path.read_bytes())
    other = "raw" if basis == "ema" else "ema"
    pin.update(
        _pin(tmp_path, pin["rel"], saved | {"validation": saved["validation_by_weights"][other]})
    )
    with pytest.raises(PermissionError, match="approved representative weights"):
        selection_report(tmp_path, plan)


def test_generated_pilots_and_seed0_notebooks_keep_install_mount_approval_order(tmp_path):
    template = Path("training/colab/e02v2_runner.ipynb")
    paths = build_notebooks(
        template,
        tmp_path / "notebooks",
        {
            "code_commit": COMMIT,
            "code_sha256": DATA,
            "pilot_approval_sha256": "3" * 64,
            "train_approval_sha256": "4" * 64,
        },
    )
    assert len(paths) == 11
    lock = tomllib.loads(Path("uv.lock").read_text())
    pinned = {row["name"]: row["version"] for row in lock["package"]}
    pilots, arms = set(), set()
    for path in paths:
        doc = json.loads(path.read_bytes())
        assert (
            doc["metadata"]["accelerator"] == "GPU"
            and doc["metadata"]["colab"]["gpuType"] == "A100"
        )
        cells = ["".join(c["source"]) for c in doc["cells"]]
        fixed = ast.literal_eval(ast.parse(cells[1]).body[0].value)
        assert (
            fixed["code_commit"] == COMMIT and fixed["code_sha256"] == DATA and fixed["seed"] == 0
        )
        if fixed["phase"] == "pilot":
            assert fixed["approval_sha256"] == "3" * 64
            pilots.add(fixed["candidate"])
        else:
            assert fixed["approval_sha256"] == "4" * 64
            arms.add(fixed["arm"])
            assert fixed["candidate"] is None
        assert cells[2].startswith("!pip install ")
        for pkg in ("ultralytics", "flwr", "pycocotools", "omegaconf", "pydantic"):
            pin = pinned[pkg]
            assert f"=={pin}" in cells[2] and f'"{pkg}": "{pin}"' in cells[4]
        assert "torch==" not in cells[2]
        assert "drive.mount" in cells[3] and "extract_code" in cells[4]
        assert '"plan"' in cells[5] and '"training.e02v2_weights", "fetch"' in cells[6]
        assert '"--approval-sha256"' in cells[5]
        assert '"run"' in cells[7]
        assert all(not c["outputs"] and c["execution_count"] is None for c in doc["cells"][1:])
    assert pilots == set(CANDIDATES) and arms == set(ARMS)
    later = build_notebooks(
        template,
        tmp_path / "seed2",
        {"code_commit": COMMIT, "code_sha256": DATA},
        seed=2,
        include_pilots=False,
        gpu_type="H100",
    )
    assert len(later) == 8 and all(p.stem.endswith("_seed2") for p in later)
    assert all(json.loads(p.read_bytes())["metadata"]["colab"]["gpuType"] == "H100" for p in later)


def test_pilot_generator_adds_640_only_from_the_pinned_approval(tmp_path):
    template = Path("training/colab/e02v2_runner.ipynb")
    parameters = {"code_commit": COMMIT, "code_sha256": DATA}
    base = build_notebooks(template, tmp_path / "legacy", parameters)
    plan = {"phase": "pilot", "code_commit": COMMIT}
    rel = "approvals/pilot.json"
    for enabled in (False, True):
        digest = _pin(tmp_path, rel, plan | {"include_11s_640": enabled})["sha256"]
        pinned = parameters | {"pilot_approval_sha256": digest}
        paths = build_notebooks(
            template, tmp_path / str(enabled), pinned, pilot_approval=tmp_path / rel
        )
        extra = {"E02v2_pilot_11s-640.ipynb"} if enabled else set()
        assert {p.name for p in paths} == {p.name for p in base} | extra
        if enabled:
            cell = json.loads(paths[0].read_bytes())["cells"][1]
            fixed = ast.literal_eval(ast.parse("".join(cell["source"])).body[0].value)
            assert fixed["candidate"] == "11s-640" and fixed["approval_sha256"] == digest
    with pytest.raises(PermissionError, match="notebook checksum"):
        build_notebooks(template, tmp_path / "unpinned", parameters, pilot_approval=tmp_path / rel)


def test_status_reaches_round_21_and_resumes_in_integrated_namespace(tmp_path):
    run = "e02v2-pooled-seed0"
    directory = tmp_path / "e02v2/runs" / run
    for r in range(1, 22):
        publish_bytes(
            pretty_json_bytes(
                {
                    "run_id": run,
                    "round": r,
                    "epochs_done": 5 * r,
                    "time_utc": "synthetic",
                    "peak_memory": {"device_allocated_peak_bytes": 16},
                    "val": {"score": 0.6},
                    "extra": {
                        "round_optimizer_steps": 3,
                        "logical_model_bytes": 0,
                        "gpu": "NVIDIA L4",
                        "gpu_class": "l4",
                    },
                }
            ),
            directory,
            round_metrics_name(r),
        )
    args = (tmp_path, run, CAMPAIGN, COMMIT, "train", "NVIDIA L4")
    options = {"namespace": "e02v2", "rounds": 40, "gpu_class": "l4"}
    status = RoundStatus(*args, **options)
    status.sync()
    assert status.round == 21
    state = json.loads(status.path.read_bytes())
    assert (state["epoch"], state["gpu_class"], state["optimizer_steps"]) == (105, "l4", 3)
    assert status.path == tmp_path / "e02v2/status" / f"{run}.json"
    assert RoundStatus(*args, **options).round == 21
    later = RoundStatus(*args[:-1], "NVIDIA H100 PCIe", **(options | {"gpu_class": "h100"}))
    assert later.round == 21
    assert later.values["gpu_class"] == "l4" and later.values["runtime_gpu_class"] == "h100"
    with pytest.raises(ValueError, match="Status belongs"):
        RoundStatus(tmp_path, run, CAMPAIGN, "other", "train", "NVIDIA L4", **options)

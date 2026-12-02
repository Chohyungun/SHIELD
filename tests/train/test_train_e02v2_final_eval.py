from __future__ import annotations

import csv
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training import e02v2_eval as ev
from training import e02v2_final_eval as final
from training.checkpoint import (
    checkpoint_bytes,
    model_state_sha256,
    round_ckpt_name,
    round_metrics_name,
)
from training.colab_entry import code_dir_files
from training.config import config_sha256
from training.e02_subset import BASE_REFS
from training.e02v2_arrivals import SILOS
from training.e02v2_colab import CAMPAIGN, data_identity
from training.e02v2_eval import DuplicateFinalEval
from training.e02v2_rounds import ARMS
from training.e02v2_stage import stage_splits
from training.evaluate import read_access_log, read_ledger
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.store import publish_bytes

CODE = Path.cwd()
COMMIT = "a" * 40
EVAL_COMMIT = "e" * 40
CHANGED_CODE = "training/e02v2_final_eval.py"


def _weights(amount):
    return {"weight": torch.tensor(amount, dtype=torch.float64)}


def _json(directory, name, data):
    return publish_bytes(pretty_json_bytes(data), directory, name, exclusive=True)


def _seal_code(work, commit):
    directory = work / "code"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"{commit}.tar"
    files = {name: (CODE / name).read_bytes() for name in code_dir_files(CODE)}
    files[CHANGED_CODE] += b"\n# Synthetic training version\n"
    manifest = {
        "commit": commit,
        "files": {name: sha256_bytes(data) for name, data in files.items()},
    }
    with tarfile.open(path, "w:") as tar:
        for name, data in {"SNAPSHOT.json": pretty_json_bytes(manifest), **files}.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return sha256_file(path)


@pytest.fixture
def frozen(tmp_path, monkeypatch, request):
    work = tmp_path / "work"
    vm = tmp_path / "vm"
    vm.mkdir()
    overlay = tmp_path / "overlay.json"
    overlay.write_text("{}")
    monkeypatch.setattr(final, "OVERLAY_SHA256", sha256_file(overlay))
    train = {
        "policy": "whole",
        "candidate": "11s-960",
        "subset_complete": "1" * 64,
        "noise_seed": 1,
        "precision": "fp32",
        "noise_profile_sha256": sha256_file(CODE / "configs/train/e02v2_noise.yaml"),
        "init_state_sha256_by_seed": {"0": model_state_sha256(_weights(0.03))},
    }
    options = getattr(request, "param", None) or {}
    policy = {
        k: v
        for k, v in options.items()
        if k not in ("representative_weights", "selection_rule", "include_11s_640")
    }
    representative = options.get("representative_weights")
    selection_rule = options.get("selection_rule")
    include_640 = options.get("include_11s_640", False)
    if policy:
        train["training_policy"] = policy
    if representative:
        train["representative_weights"] = representative
    if selection_rule:
        train.update(selection_rule=selection_rule, selection={"selection_rule": selection_rule})
    if include_640:
        train.update(include_11s_640=True, candidate="11s-640")
    weight = "a" * 64
    monkeypatch.setattr(
        final,
        "require_plan",
        lambda *_, **_kw: (train, train["candidate"], 2, 0, {"weight_sha256": weight}),
    )
    approval = {
        "campaign": CAMPAIGN,
        "code_commit": COMMIT,
        "train_code_sha256": _seal_code(work, COMMIT),
        "code_changes": {CHANGED_CODE: "reviewed evaluation additions"},
        "eval_code_commit": EVAL_COMMIT,
        "seed": 0,
        "holdout": False,
        "policy": "whole",
        "operating_point": final.OPERATING_POINT,
        "aihub_complete": train["subset_complete"],
        "runs": {},
    }
    if policy:
        approval.update(training_policy=policy, train_approval_sha256="f" * 64)
    if representative:
        approval.update(representative_weights=representative, train_approval_sha256="f" * 64)
    if selection_rule or include_640:
        approval["train_approval_sha256"] = "f" * 64
    for j, arm in enumerate(ARMS):
        run = f"e02v2-{arm}-seed0"
        runs = work / "e02v2/runs" / run
        ckpts = work / "e02v2/checkpoints" / run
        pin = {"checkpoints": {}, "metrics": {}}
        settings = final._cfg(
            CODE, overlay, train["candidate"], arm, 0, "train", weight, 2, 0, plan=train
        )
        raw_val = {"per_silo": {s: {"map50": 0.4 + j / 100, "recall_macro": 0.5} for s in SILOS}}
        ema_val = {"per_silo": {s: {"map50": 0.4 - j / 100, "recall_macro": 0.5} for s in SILOS}}
        val = raw_val if representative in (None, "raw") else ema_val
        val_extra = (
            {
                "representative_weights": representative,
                "val_by_weights": {"raw": raw_val, "ema": ema_val},
                "val_seconds_by_weights": {"raw": 1, "ema": 2},
            }
            if representative
            else {}
        )
        for r in (20, 40) if arm in final.INTERIM_ARMS else (40,):
            raw, ema = _weights(r / 100 + j / 1000), _weights(r / 100 + j / 1000 + 0.1)
            if policy.get("ema_decay") == 0:
                ema = raw
            ckpt = {
                "round": r,
                "run_id": run,
                "epochs_done": 5 * r,
                "config_sha256": config_sha256(settings),
                "model_state": raw,
                "model_state_sha256": model_state_sha256(raw),
                "ema_state": {"round": r, "shadow": ema},
                "inputs": data_identity(train)
                | {
                    "arm": arm,
                    "code_commit": COMMIT,
                    "candidate": train["candidate"],
                    "policy": train["policy"],
                    "noise_profile_sha256": train["noise_profile_sha256"],
                    "weight_sha256": weight,
                    "init_state_sha256": train["init_state_sha256_by_seed"]["0"],
                    **({"selection": train["selection"]} if selection_rule else {}),
                },
            }
            artifact = publish_bytes(checkpoint_bytes(ckpt), ckpts, round_ckpt_name(r))
            metric = {
                "round": r,
                "run_id": run,
                "epochs_done": 5 * r,
                "model_state_sha256": ckpt["model_state_sha256"],
                "checkpoint": {"name": artifact.path.name, "sha256": artifact.sha256},
                "extra": {"ema_sha256": model_state_sha256(ema), **val_extra},
                "val": val,
            }
            seal = _json(runs, round_metrics_name(r), metric)
            pin["checkpoints"][str(r)] = artifact.sha256
            pin["metrics"][str(r)] = seal.sha256
        for number in range(1, 41):
            if str(number) not in pin["metrics"]:
                summary = {
                    "round": number,
                    "run_id": run,
                    "epochs_done": number * 5,
                    "val": val,
                    **({"extra": val_extra} if representative else {}),
                }
                pin["metrics"][str(number)] = _json(
                    runs, round_metrics_name(number), summary
                ).sha256
        pin["result_sha256"] = _json(
            runs,
            "result.json",
            {
                "run_id": run,
                "arm": arm,
                "status": "complete",
                "seed": 0,
                "arch": "yolo11s",
                "selection": {
                    "checkpoint": metric["checkpoint"],
                    "ema_sha256": metric["extra"]["ema_sha256"],
                    **({"representative_weights": representative} if representative else {}),
                },
            },
        ).sha256
        approval["runs"][run] = pin
    approval["initial_sha256"] = publish_bytes(
        checkpoint_bytes(_weights(0.03)),
        work / "e02v2/checkpoints/e02v2-pooled-seed0",
        "initial.pt",
    ).sha256
    return work, vm, overlay, approval


def _approve(work, doc):
    folder = work / "approvals"
    folder.mkdir(exist_ok=True)
    (folder / final.APPROVAL).write_bytes(pretty_json_bytes(doc))


@pytest.fixture
def ready(frozen, monkeypatch):
    work, vm, overlay, approval = frozen
    _approve(work, approval)
    ledger = work / "e02v2/final_eval/access_seed0.jsonl"
    monkeypatch.setattr(final, "_prepare", lambda *a: (None, {}, {}))
    monkeypatch.setattr(final, "_require_gpu", lambda: (torch.device("cpu"), "synthetic", None))

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    monkeypatch.setattr(final, "build_model", lambda *a, **k: Detector())

    def personalize(model, source, silo, *_):
        basis = source["inputs"].get("representative_weights")
        parent = ev.checkpoint_weights(source, basis or "raw")
        amount = parent["weight"].item() + 0.45 + SILOS.index(silo) / 100
        model.load_state_dict(_weights(amount))
        return {
            "source_model_state_sha256": model_state_sha256(parent),
            **({"source_basis": basis} if basis else {}),
        }

    monkeypatch.setattr(final, "personalize_model", personalize)
    opened = []

    def load_tests(*a):
        assert read_access_log(ledger)[-1]["event"] == "claim"
        opened.append("test")
        return {f"aihub-{s}": None for s in SILOS}, {}

    monkeypatch.setattr(final, "_test_cases", load_tests)

    def infer(model, _cfg, cases, *_a, **_k):
        value = model.weight.item()
        common = {
            "map50": value,
            "recall_macro": value,
            "fp_per_normal_image": 0,
            "groups": 2,
            "map50_per_class": [value, None],
            "recall_per_class": [value, None],
            "precision_per_class": [value, None],
            "photo": {"counts": {"photos": 2}, "action_match_rate": value, "per_category": {}},
            "size_640": {"all": {"small": {"recall": value}}},
        }
        return {key: {"clean": common, "noisy": common} for key in cases}

    monkeypatch.setattr(final, "score_test_cases", infer)
    return work, vm, overlay, opened, infer


def test_final_run_publishes_once_and_scores_all_canonical_variants(ready):
    work, vm, overlay, opened, _ = ready
    ledger = work / "e02v2/final_eval/access_seed0.jsonl"
    pub = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    report = json.loads(pub.path.read_bytes())
    assert opened == ["test"]
    claims = [r["model_id"] for r in read_access_log(ledger) if r["event"] == "claim"]
    assert len(claims) == len(set(claims)) == len(report["models"]) == 27
    assert {
        "e02v2-fedavg-seed0-r20-raw",
        "e02v2-fedavg-seed0-r20-ema",
        "e02v2-personalized-s1-seed0-r20-raw",
        "e02v2-initial-seed0",
    } <= set(claims)
    assert report["shapley"]["efficiency_error"] == pytest.approx(0)
    assert sum(report["shapley"]["phi"].values()) == pytest.approx(
        report["shapley"]["full_minus_initial"]
    )
    assert report["participation"]["personalization_raw"]["40"]["label"] == "raw 기준"
    assert [p["round"] for p in report["participation"]["val_curve"]["s1"]] == list(range(1, 41))
    assert (report["code_commit"], report["eval_code_commit"]) == (COMMIT, EVAL_COMMIT)
    assert report["code_changes"] == {CHANGED_CODE: "reviewed evaluation additions"}
    assert report["resume"]["count"] == 0
    assert report["resume"]["ledger_tail_sha256"] == read_ledger(ledger)[-1][1]
    csv_path = pub.path.with_suffix(".csv")
    assert sha256_file(csv_path) == report["csv_sha256"] and "raw 기준" in csv_path.read_text()
    assert "precision/scratch" in csv_path.read_text()
    assert "photo/action_match_rate" in csv_path.read_text()
    with pytest.raises(DuplicateFinalEval):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert opened == ["test"]


@pytest.mark.parametrize(
    "change",
    [
        "holdout",
        "checkpoint",
        "protocol",
        "early_val",
        "eval_commit",
        "code_missing",
        "code_extra",
        "code_blank",
        "code_hash",
        "config",
    ],
)
def test_final_preflight_never_opens_test_for_mismatched_approval(frozen, monkeypatch, change):
    work, vm, overlay, approval = frozen
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    if change == "holdout":
        approval["holdout"] = True
    if change == "checkpoint":
        approval["runs"]["e02v2-pooled-seed0"]["checkpoints"]["40"] = "0" * 64
    if change == "protocol":
        approval["operating_point"] = {"conf": 0.3, "iou": 0.5}
    if change == "early_val":
        approval["runs"]["e02v2-pooled-seed0"]["metrics"]["10"] = "0" * 64
    if change == "eval_commit":
        approval["eval_code_commit"] = "b" * 40
    if change == "code_missing":
        approval["code_changes"].clear()
    if change == "code_extra":
        approval["code_changes"]["training/config.py"] = "an unrelated file"
    if change == "code_blank":
        approval["code_changes"][CHANGED_CODE] = "  "
    if change == "code_hash":
        approval["train_code_sha256"] = "invalid"
    if change == "config":
        monkeypatch.setattr(final, "config_sha256", lambda cfg: "4" * 64)
    _approve(work, approval)
    with pytest.raises(PermissionError):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert not (work / "e02v2/final_eval").exists()


def test_training_commit_must_match_checkpoints(frozen, monkeypatch):
    work, vm, overlay, approval = frozen
    approval["code_commit"] = "b" * 40
    approval["train_code_sha256"] = _seal_code(work, approval["code_commit"])
    _approve(work, approval)
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    with pytest.raises(ValueError, match="comparison inputs disagree"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)


def test_failure_before_marker_can_retry_without_approval(ready, monkeypatch):
    work, vm, overlay, opened, _ = ready
    original = final._frozen_personalization

    def fail(*_):
        raise RuntimeError("personalization failed")

    monkeypatch.setattr(final, "_frozen_personalization", fail)
    with pytest.raises(RuntimeError, match="personalization failed"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert not (work / "e02v2/final_eval/started_seed0.json").exists() and not opened
    monkeypatch.setattr(final, "_frozen_personalization", original)
    assert final.run_final(work, vm, CODE, EVAL_COMMIT, overlay).path.exists()


def test_resume_requires_new_approval_and_reuses_finished_model(ready, monkeypatch):
    work, vm, overlay, opened, infer = ready
    ledger = work / "e02v2/final_eval/access_seed0.jsonl"
    marker = work / "e02v2/final_eval/started_seed0.json"
    seen = []

    def fail_second(model, *args, **kwargs):
        seen.append(model.weight.item())
        if len(seen) == 2:
            raise RuntimeError("second inference interrupted")
        return infer(model, *args, **kwargs)

    monkeypatch.setattr(final, "score_test_cases", fail_second)
    with pytest.raises(RuntimeError, match="interrupted"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert marker.exists() and opened == ["test"]
    with pytest.raises(DuplicateFinalEval, match="requires e02v2_final_eval_resume_1"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    rows = read_ledger(ledger)
    stopped, tail = rows[-1]
    resume = work / "approvals/e02v2_final_eval_resume_1.json"
    grant = {
        "started_sha256": sha256_file(marker),
        "ledger_tail_sha256": tail,
        "claims": {stopped["model_id"]: tail},
    }
    resume.write_bytes(pretty_json_bytes(grant | {"claims": {}}))
    with pytest.raises(PermissionError, match="interrupted claims"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    resume.write_bytes(pretty_json_bytes(grant))
    prepare = final._prepare

    def fail_preflight(*_):
        raise OSError("prep interrupted before test")

    monkeypatch.setattr(final, "_prepare", fail_preflight)
    with pytest.raises(OSError, match="prep interrupted before test"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert read_ledger(ledger) == rows
    monkeypatch.setattr(final, "_prepare", prepare)
    monkeypatch.setattr(final, "_frozen_personalization", pytest.fail)
    pub = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert json.loads(pub.path.read_bytes())["resume"]["reinferred_models"] == [stopped["model_id"]]
    assert seen.count(seen[0]) == 1 and seen.count(seen[1]) == 2
    claims = [r for r in read_access_log(ledger) if r["event"] == "claim"]
    assert len(claims) == 28 and [r["reopened_from"] for r in claims if "reopened_from" in r] == [
        tail
    ]


def test_resume_adopts_published_score_without_inference(ready, monkeypatch):
    work, vm, overlay, _, infer = ready
    evaluation = work / "e02v2/final_eval"
    ledger = evaluation / "access_seed0.jsonl"
    append = ev.append_access_row
    seen = []

    def fail_complete(path, row, **kwargs):
        if row["event"] == "complete":
            raise RuntimeError("stopped after score publication")
        return append(path, row, **kwargs)

    def count(model, *args, **kwargs):
        seen.append(model.weight.item())
        return infer(model, *args, **kwargs)

    monkeypatch.setattr(ev, "append_access_row", fail_complete)
    monkeypatch.setattr(final, "score_test_cases", count)
    with pytest.raises(RuntimeError, match="after score publication"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    claim, tail = read_ledger(ledger)[-1]
    name = claim["model_id"]
    score_file = evaluation / "scores" / f"{name}.json"
    assert score_file.is_file() and len(seen) == 1
    original = score_file.read_bytes()
    (work / "approvals/e02v2_final_eval_resume_1.json").write_bytes(
        pretty_json_bytes(
            {
                "started_sha256": sha256_file(evaluation / "started_seed0.json"),
                "ledger_tail_sha256": tail,
                "claims": {name: tail},
            }
        )
    )
    score_file.write_bytes(pretty_json_bytes(json.loads(original) | {"model_id": "wrong"}))
    monkeypatch.setattr(ev, "append_access_row", append)
    with pytest.raises(PermissionError, match="score file exists"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert read_ledger(ledger)[-1][1] == tail and len(seen) == 1
    score_file.write_bytes(original)
    result = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    resume = json.loads(result.path.read_bytes())["resume"]
    assert resume["count"] == 1 and resume["adopted_models"] == [name]
    assert resume["reinferred_models"] == [] and len(seen) == 27
    assert seen.count(seen[0]) == 1 and score_file.read_bytes() == original


@pytest.mark.parametrize("final_present", [False, True])
@pytest.mark.parametrize(
    "frozen",
    [
        None,
        {"mosaic": 0.5, "ema_decay": 0.5, "mosaic_off_scope": "stage"},
        {"selection_rule": "diagnosis_first"},
    ],
    indirect=True,
)
def test_rehearsal_uses_only_its_own_approval_and_three_validation_cohorts(
    ready,
    frozen,
    monkeypatch,
    final_present,
):
    work, vm, overlay, _, infer = ready
    approval = frozen[3]
    final_path = work / "approvals" / final.APPROVAL
    if final_present:
        final_path.write_text("The rehearsal must not parse or read this file")
    else:
        final_path.unlink()
    grant = work / "approvals/e02v2_rehearsal_trial1.json"
    grant.write_bytes(
        pretty_json_bytes(approval | {"rehearsal": "trial1", "r0_complete": "ignored"})
    )
    read_bytes = Path.read_bytes

    def read_without_final(path):
        assert path != final_path
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_without_final)
    validation = {s: (vm, [SimpleNamespace(split="val")]) for s in SILOS}
    monkeypatch.setattr(final, "_prepare", lambda *a: (None, validation, {}))
    monkeypatch.setattr(final, "_test_cases", pytest.fail)

    def val_only(model, cfg, cases, device, **kwargs):
        assert kwargs["split"] == "val"
        assert cases == {f"aihub-{s}": validation[s] for s in SILOS}
        return infer(model, cfg, cases, device, **kwargs)

    monkeypatch.setattr(final, "score_test_cases", val_only)
    pub = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="trial1")
    root = work / "e02v2/status/rehearsal/trial1"
    assert pub.path == root / "rehearsal_final_eval_seed0.json"
    assert {"access_seed0.jsonl", "started_seed0.json", "scores", "checkpoints"} <= {
        path.name for path in root.iterdir()
    }
    assert not (work / "e02v2/final_eval").exists()
    report = json.loads(pub.path.read_bytes())
    assert report["split"] == "val" and report["rehearsal"] == "trial1"
    assert report["approval_sha256"] == sha256_file(grant)
    assert report["use_for_final_results"] is False
    if "training_policy" in approval:
        assert report["training_policy"]["mosaic"] == 0.5
        assert report["training_policy"]["mosaic_off_scope"] == "stage"
    else:
        assert "training_policy" not in report
    if "training_policy" not in approval and "train_approval_sha256" in approval:
        assert report["model_selection"] == {"selection_rule": "diagnosis_first"}
    else:
        assert "model_selection" not in report
    assert "val_rehearsal_ema" in report["participation"]


def test_final_macro_rule_is_taken_from_the_pinned_training_plan():
    plan = {
        "representative_weights": "raw",
        "selection_rule": final.MACRO_F1_RULE,
        "policy": "whole",
        "subset_complete": "d" * 64,
    }
    approval = {
        "representative_weights": "raw",
        "policy": "whole",
        "aihub_complete": "d" * 64,
        "operating_point": final.OPERATING_POINT,
        "initial_sha256": "e" * 64,
        "runs": {f"e02v2-{arm}-seed0": {} for arm in final.ARMS},
    }
    final._check_approval(approval, plan, rehearsal="trial1")
    final._check_approval(approval | {"selection_rule": final.MACRO_F1_RULE}, plan)
    with pytest.raises(PermissionError, match="approved Macro F1 rule"):
        final._check_approval(approval | {"selection_rule": "recall_v1"}, plan)


@pytest.mark.parametrize("frozen", [{"include_11s_640": True}], indirect=True)
def test_rehearsal_resolves_640_from_pinned_training_without_a_second_opt_in(
    ready, frozen, monkeypatch
):
    work, vm, overlay, _, _ = ready
    approval = frozen[3] | {"rehearsal": "val1"}
    grant = work / "approvals/e02v2_rehearsal_val1.json"
    pinned_plan = final.require_plan
    validated = []

    def require_plan(*args, **kwargs):
        assert kwargs["approval_sha256"] == approval["train_approval_sha256"]
        return pinned_plan(*args, **kwargs)

    def prepare(_work, _vm, train, cfg, _profile):
        assert train["include_11s_640"] is True
        validated.append((cfg.model.arch, tuple(cfg.model.imgsz)))
        return None, {s: (vm, [SimpleNamespace(split="val")]) for s in SILOS}, {}

    monkeypatch.setattr(final, "require_plan", require_plan)
    monkeypatch.setattr(final, "_prepare", prepare)
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    grant.write_bytes(pretty_json_bytes(approval | {"include_11s_640": False}))
    with pytest.raises(PermissionError, match="approved candidate list"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="val1")
    assert not validated
    grant.write_bytes(pretty_json_bytes(approval))
    pub = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="val1")
    assert validated == [("yolo11s", (640, 640))]
    assert json.loads(pub.path.read_bytes())["include_11s_640"] is True


@pytest.mark.parametrize("frozen", [{"mosaic": 0.5, "mosaic_off_scope": "stage"}], indirect=True)
def test_rehearsal_refuses_a_different_arm_config_hash(frozen, monkeypatch):
    work, vm, overlay, approval = frozen
    folder = work / "approvals"
    folder.mkdir()
    (folder / "e02v2_rehearsal_val1.json").write_bytes(
        pretty_json_bytes(approval | {"rehearsal": "val1"})
    )
    original = final._cfg

    def wrong_config(*args, plan):
        if args[3] == "local-s1":
            plan = plan | {"training_policy": plan["training_policy"] | {"mosaic_off_scope": "run"}}
        return original(*args, plan=plan)

    monkeypatch.setattr(final, "_cfg", wrong_config)
    monkeypatch.setattr(final, "_prepare", pytest.fail)
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    with pytest.raises(PermissionError, match="local-s1 checkpoint"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="val1")


@pytest.mark.parametrize(
    "frozen",
    [
        {"representative_weights": "ema"},
        {"representative_weights": "raw"},
        {"representative_weights": "raw", "ema_decay": 0},
    ],
    indirect=True,
)
def test_rehearsal_reports_both_bases_and_uses_one_approved_personalization_parent(
    ready,
    frozen,
    monkeypatch,
):
    work, vm, overlay, _, infer = ready
    approval = frozen[3]
    basis = approval["representative_weights"]
    grant = work / "approvals/e02v2_rehearsal_val1.json"
    grant.write_bytes(pretty_json_bytes(approval | {"rehearsal": "val1"}))
    validation = {s: (vm, [SimpleNamespace(split="val")]) for s in SILOS}
    monkeypatch.setattr(final, "_prepare", lambda *a: (None, validation, {}))
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    seen = []

    def val_only(model, cfg, cases, device, **kwargs):
        assert kwargs["split"] == "val"
        seen.append(model.weight.item())
        return infer(model, cfg, cases, device, **kwargs)

    monkeypatch.setattr(final, "score_test_cases", val_only)
    result = final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="val1")
    report = json.loads(result.path.read_bytes())
    assert not (work / "e02v2/final_eval").exists()
    assert report["representative_weights"] == basis
    assert report["shapley"] == report["shapley_by_weights"][basis]
    assert (
        report["participation"]["val_curve"]
        == report["participation"]["val_curve_by_weights"][basis]
    )
    assert set(report["participation"]["val_rehearsal_by_weights"]) == {"ema", "raw"}
    assert report["participation"]["personalization"]["20"]["weight_basis"] == basis
    source = report["personalization_sources"]["20"]["s1"]
    assert source["source_basis"] == basis
    model_id = f"e02v2-fedavg-seed0-r20-{basis}"
    parent = report["models"][model_id]["aihub-s1"]["clean"]["map50"]
    assert source["source_model_state_sha256"] == model_state_sha256(_weights(parent))
    assert report["participation"]["personalization"]["20"]["per_silo"]["s1"][
        "personalized_minus_global"
    ]["ap50"] == pytest.approx(0.45)
    assert len(report["models"]) == 31
    aliases = report["score_aliases"]
    expect_aliases = approval.get("training_policy", {}).get("ema_decay") == 0
    assert len(aliases) == (12 if expect_aliases else 0)
    rows = read_access_log(result.path.parent / "access_seed0.jsonl")
    assert len(seen) == len([r for r in rows if r["event"] == "claim"]) == 31 - len(aliases)
    for name, alias in aliases.items():
        assert report["models"][alias["canonical_model_id"]] == report["models"][name]


@pytest.mark.parametrize("value", ["trial1", None])
def test_final_rejects_a_rehearsal_approval_at_the_final_path(frozen, monkeypatch, value):
    work, vm, overlay, approval = frozen
    _approve(work, approval | {"rehearsal": value})
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    with pytest.raises(PermissionError, match="rejects a rehearsal approval"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay)
    assert not (work / "e02v2/final_eval").exists()


@pytest.mark.parametrize("content", [{"rehearsal": "another"}, {}])
def test_rehearsal_rejects_a_missing_or_different_approval_tag(frozen, monkeypatch, content):
    work, vm, overlay, approval = frozen
    directory = work / "approvals"
    directory.mkdir()
    (directory / "e02v2_rehearsal_trial1.json").write_bytes(pretty_json_bytes(approval | content))
    monkeypatch.setattr(final, "_prepare", pytest.fail)
    monkeypatch.setattr(final, "_test_cases", pytest.fail)
    with pytest.raises(PermissionError, match="tag differs from the requested tag"):
        final.run_final(work, vm, CODE, EVAL_COMMIT, overlay, rehearsal="trial1")
    assert not (work / "e02v2/status/rehearsal/trial1").exists()


@pytest.mark.parametrize("base_ref", [False, True])
def test_selective_staging_skips_holdout_members_in_shared_shard(tmp_path, monkeypatch, base_ref):
    work = tmp_path / "work"
    source = work / "subsets" / "synthetic"
    source.mkdir(parents=True)
    rows, boxes = [], []
    with tarfile.open(source / "mixed.tar", "w:") as archive:
        for split in ("train", "val", "test", "holdout"):
            blob = split.encode()
            rel = f"images/{split}.jpg"
            entry = tarfile.TarInfo(rel)
            entry.size = len(blob)
            archive.addfile(entry, io.BytesIO(blob))
            rows.append(
                {
                    "image_key": split,
                    "split": split,
                    "scheme": "noniid",
                    "tar_shard": "mixed.tar",
                    "tar_member": rel,
                    "image_sha256": sha256_bytes(blob),
                }
            )
            boxes.append(pretty_json_bytes({"image_key": split}).replace(b"\n", b""))
    with (source / "subset_images.csv").open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    (source / "annotations.jsonl").write_bytes(b"\n".join(boxes) + b"\n")
    (source / "classes.yaml").write_text("{}")
    (source / "meta.json").write_text("{}")
    if base_ref:
        base = source.parent / "base"
        base.mkdir()
        for p in source.iterdir():
            (base / p.name).write_bytes(p.read_bytes())
        base_sums = "".join(
            f"{sha256_file(p)}  {p.name}\n" for p in sorted(base.iterdir())
        ).encode()
        (base / "SHA256SUMS").write_bytes(base_sums)
        (base / "COMPLETE").write_text(sha256_bytes(base_sums))
        (source / BASE_REFS).write_bytes(
            pretty_json_bytes(
                {
                    "subset_id": "base",
                    "complete_sha256": sha256_bytes(base_sums),
                    "shards": ["mixed.tar"],
                }
            )
        )
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(source.iterdir())).encode()
    if base_ref:
        (source / "mixed.tar").unlink()
    (source / "SHA256SUMS").write_bytes(sums)
    complete = sha256_bytes(sums)
    (source / "COMPLETE").write_text(complete)
    approval = tmp_path / "approval.json"
    approval.write_bytes(
        pretty_json_bytes(
            {
                "subset_id": "synthetic",
                "complete_sha256": complete,
                "approved_by": "fixture",
                "approved_at": "fixture",
                "ref": "fixture",
            }
        )
    )
    extractfile = tarfile.TarFile.extractfile
    opened = []

    def spy(self, member):
        opened.append(member.name)
        return extractfile(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", spy)
    training = stage_splits(
        work, tmp_path / "vm", source.name, approval, complete, ("train", "val")
    )
    assert opened == ["images/train.jpg", "images/val.jpg"]
    assert "test" not in (training / "annotations.jsonl").read_text()
    assert (
        stage_splits(
            work, tmp_path / "vm", source.name, approval, complete, ("train", "val"), reuse=True
        )
        == training
    )
    assert len(opened) == 2
    validation = stage_splits(work, tmp_path / "vm", source.name, approval, complete, ("val",))
    assert opened[-1] == "images/val.jpg" and len(opened) == 3
    assert {p.name for p in (validation / "images").iterdir()} == {"val.jpg"}
    assert (validation / "annotations.jsonl").read_text().count("\n") == 1
    testing = stage_splits(work, tmp_path / "vm", source.name, approval, complete, ("test",))
    assert opened[-1] == "images/test.jpg" and len(opened) == 4
    assert "holdout" not in (testing / "annotations.jsonl").read_text()
    (training / "images/train.jpg").write_bytes(b"corrupt VM image")
    recovered = stage_splits(
        work, tmp_path / "vm", source.name, approval, complete, ("train", "val"), reuse=True
    )
    assert recovered != training and recovered != testing
    assert opened[-2:] == ["images/train.jpg", "images/val.jpg"]
    with pytest.raises(ValueError, match="Unexpected split"):
        stage_splits(work, tmp_path / "vm", source.name, approval, complete, ("holdout",))

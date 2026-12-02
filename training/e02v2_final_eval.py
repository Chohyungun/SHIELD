"""Run the frozen, one-use E02 v2 seed-0 final evaluation."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from training.checkpoint import (
    checkpoint_bytes,
    model_state_sha256,
    now_utc,
    read_checkpoint,
    round_ckpt_name,
    round_metrics_name,
)
from training.colab_entry import CodeIntegrityError, code_dir_files, snapshot_manifest
from training.config import config_sha256
from training.data import load_index, select
from training.e02_colab import redact_mount
from training.e02v2_arrivals import SILOS
from training.e02v2_benchmark import (
    ALL_CANDIDATES,
    CANDIDATE_OPT_IN,
    OVERLAY_SHA256,
    check_precision_device,
    includes_640,
)
from training.e02v2_colab import (
    AIHUB_APPROVAL,
    CAMPAIGN,
    SUBSET_ID,
    _cfg,
    _field_cohort,
    _prepare,
    _require_gpu,
    approved_noise_profile,
    data_identity,
    pinned_json,
    require_plan,
    under,
)
from training.e02v2_eval import (
    DEFAULT_SELECTION_RULE,
    MACRO_F1_RULE,
    DuplicateFinalEval,
    approved_selection_rule,
    checkpoint_weights,
    diagnostic_rows,
    participation,
    participation_curve,
    personalize_model,
    score_once,
    score_raw_personalization,
    score_test_cases,
    shapley,
    shapley_utility,
)
from training.e02v2_policy import WEIGHT_BASES, policy_identity, representative_weights
from training.e02v2_rounds import ARMS
from training.e02v2_stage import stage_splits
from training.evaluate import append_access_row, read_ledger
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.model import build_model
from training.seed import configure_determinism
from training.store import find_by_sha, find_complete, publish_bytes

APPROVAL = "e02v2_final_eval_20261129.json"
R0_SUBSET = "e02_r0_20261129a"
R0_APPROVAL = "e02v2_r0_20261129.json"
OPERATING_POINT = {"conf": 0.25, "iou": 0.5}
INTERIM_ARMS = ("fedavg", *(f"local-{s}" for s in SILOS))


@dataclass(frozen=True)
class FrozenRound:
    path: Path
    checkpoint: dict
    metrics: dict


@dataclass(frozen=True)
class ResumePlan:
    completed: dict
    reopening: dict
    tail: str | None
    approval_sha256: str


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _read_approval(work, commit, *, rehearsal=None):
    name = APPROVAL if rehearsal is None else f"e02v2_rehearsal_{rehearsal}.json"
    path = work / "approvals" / name
    blob = path.read_bytes()
    doc = json.loads(blob)
    if not isinstance(doc, dict):
        raise PermissionError("Evaluation approval must be a JSON object")
    if rehearsal is None:
        if "rehearsal" in doc:
            raise PermissionError("Final evaluation rejects a rehearsal approval")
    elif doc.get("rehearsal") != rehearsal:
        raise PermissionError("Rehearsal approval tag differs from the requested tag")
    if (doc.get("campaign"), doc.get("eval_code_commit"), doc.get("seed")) != (CAMPAIGN, commit, 0):
        raise PermissionError(
            "Final approval does not identify this seed-0 campaign and evaluation code"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", doc.get("code_commit", "")):
        raise PermissionError("Final approval must pin the training commit")
    if doc.get("holdout") is not False:
        raise PermissionError("Final approval must explicitly exclude holdout")
    return doc, sha256_bytes(blob)


def _check_approval(doc, train, *, rehearsal=None):
    if policy_identity(doc) != policy_identity(train):
        raise PermissionError("Evaluation approval differs from the common training policy")
    if CANDIDATE_OPT_IN in doc and includes_640(doc) != includes_640(train):
        raise PermissionError("Evaluation approval differs from the approved candidate list")
    if (
        "selection_rule" in doc
        and MACRO_F1_RULE in (doc["selection_rule"], train.get("selection_rule"))
        and doc["selection_rule"] != train.get("selection_rule")
    ):
        raise PermissionError("Evaluation approval differs from the approved Macro F1 rule")
    if doc.get("policy") != train["policy"] or doc.get("operating_point") != OPERATING_POINT:
        raise PermissionError("Final approval differs from the frozen test protocol")
    if doc.get("aihub_complete") != train["subset_complete"]:
        raise PermissionError("Final approval differs from the frozen AI Hub dataset")
    if set(doc.get("runs", {})) != {f"e02v2-{arm}-seed0" for arm in ARMS}:
        raise PermissionError("Final approval must identify all eight seed-0 comparison runs")
    if not _sha(doc.get("initial_sha256")):
        raise ValueError("Approval must pin the shared initial checkpoint")
    if rehearsal is None and doc.get("r0_complete") is not None and not _sha(doc["r0_complete"]):
        raise ValueError("Invalid R0 COMPLETE pin")


def _check_code(work, code, approval):
    digest, changes = approval.get("train_code_sha256"), approval.get("code_changes")
    if (
        not _sha(digest)
        or not isinstance(changes, dict)
        or any(not isinstance(reason, str) or not reason.strip() for reason in changes.values())
    ):
        raise PermissionError(
            "Final approval must pin the training snapshot and explain code changes"
        )
    commit = approval["code_commit"]
    try:
        manifest = snapshot_manifest(work / "code" / f"{commit}.tar", digest)
    except (OSError, CodeIntegrityError) as exc:
        raise PermissionError("Training snapshot differs from final approval") from exc
    if manifest["commit"] != commit:
        raise PermissionError("Training snapshot identifies another commit")
    original, current = manifest["files"], code_dir_files(code)
    differences = {
        name for name in original.keys() | current.keys() if original.get(name) != current.get(name)
    }
    if differences != changes.keys():
        raise PermissionError("Code changes differ from final approval")
    return changes


def _artifact(directory, name, digest):
    if not _sha(digest):
        raise PermissionError(f"Missing approved SHA-256 for {name}")
    pub = find_by_sha(directory, name, digest)
    if pub is None:
        raise PermissionError(f"Sealed artifact differs from final approval: {name}")
    return pub


def _frozen_runs(work, approval, train, arch, public_weight_sha, configs):
    root = work / "e02v2"
    rounds, history = {}, {}
    representative = representative_weights(train)
    expected = data_identity(train) | {
        "code_commit": approval["code_commit"],
        "candidate": train["candidate"],
        "policy": train["policy"],
        "noise_profile_sha256": train["noise_profile_sha256"],
        "init_state_sha256": train["init_state_sha256_by_seed"]["0"],
        "weight_sha256": public_weight_sha,
    }
    if approved_selection_rule(train) != DEFAULT_SELECTION_RULE:
        expected["selection"] = train["selection"]
    for arm in ARMS:
        run_id = f"e02v2-{arm}-seed0"
        pin = approval["runs"][run_id]
        metrics_root = root / "runs" / run_id
        ckpt_root = root / "checkpoints" / run_id
        result = _artifact(metrics_root, "result.json", pin["result_sha256"])
        outcome = json.loads(result.path.read_bytes())
        if (
            outcome["run_id"],
            outcome["arm"],
            outcome["status"],
            outcome["seed"],
            outcome["arch"],
        ) != (run_id, arm, "complete", 0, arch):
            raise ValueError("An approved comparison run is incomplete or has a different identity")
        rounds[arm] = {}
        pins = pin["metrics"]
        if set(pins) != {str(number) for number in range(1, 41)}:
            raise PermissionError("Final approval must pin all 40 validation reports for every run")
        history[arm] = {}
        for number in range(1, 41):
            status = _artifact(metrics_root, round_metrics_name(number), pins[str(number)])
            report = json.loads(status.path.read_bytes())
            if (report["run_id"], report["round"], report["epochs_done"]) != (
                run_id,
                number,
                number * 5,
            ):
                raise ValueError("Sealed validation report identifies another run or round")
            if representative:
                extra = report.get("extra", {})
                by_weights = extra.get("val_by_weights", {})
                if (
                    extra.get("representative_weights") != representative
                    or set(by_weights) != set(WEIGHT_BASES)
                    or set(extra.get("val_seconds_by_weights", {})) != set(WEIGHT_BASES)
                    or report["val"] != by_weights[representative]
                ):
                    raise PermissionError(
                        "Round validation differs from approved representative weights"
                    )
            history[arm][number] = report
        for number in (20, 40) if arm in INTERIM_ARMS else (40,):
            key = str(number)
            ckpt = _artifact(ckpt_root, round_ckpt_name(number), pin["checkpoints"].get(key))
            report = history[arm][number]
            payload = read_checkpoint(ckpt.path)
            if payload.get("config_sha256") != configs[arm]:
                raise PermissionError(f"Evaluation config differs from the {arm} checkpoint")
            if (
                report["checkpoint"]["sha256"] != ckpt.sha256
                or (payload["run_id"], payload["round"], payload["epochs_done"])
                != (run_id, number, number * 5)
                or payload["inputs"].get("arm") != arm
                or any(payload["inputs"].get(k) != v for k, v in expected.items())
                or payload["model_state_sha256"] != report["model_state_sha256"]
                or model_state_sha256(payload["model_state"]) != report["model_state_sha256"]
                or payload["ema_state"]["round"] != number
                or model_state_sha256(payload["ema_state"]["shadow"])
                != report["extra"]["ema_sha256"]
            ):
                raise ValueError("Sealed round, checkpoint or comparison inputs disagree")
            rounds[arm][number] = FrozenRound(ckpt.path, payload, report)
        final = rounds[arm][40].metrics
        if (
            outcome["selection"]["checkpoint"] != final["checkpoint"]
            or outcome["selection"]["ema_sha256"] != final["extra"]["ema_sha256"]
            or outcome["selection"].get("representative_weights") != representative
        ):
            raise ValueError("Run result does not pin its approved last checkpoint")
    initial = _artifact(
        root / "checkpoints/e02v2-pooled-seed0", "initial.pt", approval["initial_sha256"]
    )
    state = read_checkpoint(initial.path)
    if model_state_sha256(state) != expected["init_state_sha256"]:
        raise ValueError("Initial checkpoint differs from the common seed-0 initialization")
    return rounds, history, initial.path, state


def _test_cases(work, vm, cfg, approval, train):
    ai = stage_splits(
        work,
        vm,
        SUBSET_ID,
        work / "approvals" / AIHUB_APPROVAL,
        approval["aihub_complete"],
        ("test",),
    )
    index = load_index(ai, cfg.data.scheme, cfg.data.det_classes)
    cases = {f"aihub-{s}": (ai, select(index, "test", (s,), allow_eval_assets=True)) for s in SILOS}
    field_ship_groups = {}
    if approval.get("r0_complete"):
        root = stage_splits(
            work, vm, R0_SUBSET, work / "approvals" / R0_APPROVAL, approval["r0_complete"], ("r0",)
        )
        cases["r0"] = (root, load_index(root, cfg.data.scheme, cfg.data.det_classes).items)
    if approval.get("field_test"):
        spec = approval["field_test"]
        root = under(work, spec["image_root_rel"])
        rows = pinned_json(work, spec)
        arrivals = pinned_json(work, train["arrivals"])
        earlier = {r["group_id"] for r in arrivals["field"]}
        previous_images = {r["image_sha256"] for r in arrivals["field"]}
        known_ships = {r["target"] for r in arrivals["field"] if r["kind"] == "ship"}
        if train.get("field_val"):
            validation = pinned_json(work, train["field_val"])
            earlier.update(it.group_id for it in _field_cohort(validation, "val", earlier)[0])
            previous_images.update(r["image_sha256"] for r in validation)
            known_ships.update(r["target"] for r in validation if r["kind"] == "ship")
        items, kinds = _field_cohort(rows, "test", earlier)
        for row in rows:
            digest = row["image_sha256"]
            if digest in previous_images or sha256_file(under(root, row["rel_path"])) != digest:
                raise ValueError("Field test image changed or overlaps an earlier split")
            previous_images.add(digest)
        for kind in ("ship", "classroom"):
            cohort = [it for it in items if kinds[it.image_key][0] == kind]
            if cohort:
                cases[f"field-{kind}"] = (root, cohort)
        field_ship_groups = {
            it.group_id: "same_ship_different_day"
            if kinds[it.image_key][1] in known_ships
            else "unseen_ship"
            for it in items
            if kinds[it.image_key][0] == "ship"
        }
    return cases, field_ship_groups


def _frozen_personalization(model, rounds, sets, cfg, device, dst):
    branches = {}
    for number in (20, 40):
        parent = rounds["fedavg"][number].checkpoint
        branches[number] = {}
        for silo in SILOS:
            fit = personalize_model(model, parent, silo, sets, cfg, device)
            raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            branch = {
                "round": number,
                "model_state": raw,
                "model_state_sha256": model_state_sha256(raw),
                "inputs": {
                    "arm": f"personalized-{silo}",
                    "source_model_state_sha256": fit["source_model_state_sha256"],
                    "source_checkpoint_sha256": rounds["fedavg"][number].metrics["checkpoint"][
                        "sha256"
                    ],
                    **({"source_basis": fit["source_basis"]} if "source_basis" in fit else {}),
                },
                "fit": fit,
            }
            name = f"e02v2-personalized-{silo}-seed0-r{number}-raw"
            blob = checkpoint_bytes(branch)
            published = publish_bytes(blob, dst, f"{name}_{sha256_bytes(blob)}.pt", exclusive=True)
            branches[number][silo] = (published, branch)
    return branches


def _start_marker(marker, identity, branches):
    pins = {
        str(number): {
            s: {
                "name": item.path.name,
                "sha256": item.sha256,
                **(
                    {
                        key: branch["inputs"][key]
                        for key in (
                            "source_basis",
                            "source_checkpoint_sha256",
                            "source_model_state_sha256",
                        )
                    }
                    if "source_basis" in branch["inputs"]
                    else {}
                ),
            }
            for s, (item, branch) in group.items()
        }
        for number, group in branches.items()
    }
    try:
        with marker.open("xb") as file:
            file.write(pretty_json_bytes({"identities": identity, "branches": pins}))
    except FileExistsError as exc:
        raise DuplicateFinalEval("Seed-0 final evaluation was already started") from exc


def _restore_branches(evaluation, record, rounds):
    branches = {}
    for number in (20, 40):
        group = record["branches"][str(number)]
        if set(group) != set(SILOS):
            raise ValueError("Started evaluation lacks a complete personalized group")
        parent = rounds["fedavg"][number]
        representative = representative_weights(parent.checkpoint["inputs"])
        parent_sha = model_state_sha256(
            checkpoint_weights(parent.checkpoint, representative or "raw")
        )
        branches[number] = {}
        for silo in SILOS:
            pin = group[silo]
            name = pin["name"]
            if Path(name).name != name:
                raise ValueError("Invalid personalized checkpoint name")
            item = _artifact(evaluation / "checkpoints", name, pin["sha256"])
            branch = read_checkpoint(item.path)
            source = branch["inputs"]
            if (
                branch["round"] != number
                or source["arm"] != f"personalized-{silo}"
                or source["source_checkpoint_sha256"] != parent.metrics["checkpoint"]["sha256"]
                or source["source_model_state_sha256"] != parent_sha
                or source.get("source_basis") != representative
                or (
                    representative
                    and (
                        pin.get("source_basis") != representative
                        or pin.get("source_checkpoint_sha256") != source["source_checkpoint_sha256"]
                        or pin.get("source_model_state_sha256") != parent_sha
                    )
                )
                or model_state_sha256(branch["model_state"]) != branch["model_state_sha256"]
            ):
                raise ValueError("Started personalization differs from its pinned parent or state")
            branches[number][silo] = item, branch
    return branches


def _resume_approval(work, ledger, marker_sha, scores, rehearsal=None):
    rows = read_ledger(ledger)
    claims, completed = {}, {}
    for row, digest in rows:
        if row["event"] == "claim":
            claims.setdefault(row["model_id"], []).append(digest)
        elif row["event"] == "complete":
            name = row["model_id"]
            if name in completed or claims.get(name, [None])[-1] != row["claim_sha256"]:
                raise PermissionError("Evaluation ledger completion differs from its claim")
            completed[name] = row["result_sha256"]
    interrupted = {name: ids for name, ids in claims.items() if name not in completed}
    if any(
        len(ids) > 2 or (len(ids) == 2 and not (scores / f"{name}.json").is_file())
        for name, ids in interrupted.items()
    ):
        raise DuplicateFinalEval("An interrupted model has already used its one permitted reopen")
    reopening = {name: ids[-1] for name, ids in interrupted.items()}
    n = 1 + sum(row["event"] == "resume" for row, _ in rows)
    prefix = "e02v2_final_eval" if rehearsal is None else f"e02v2_rehearsal_{rehearsal}"
    path = work / "approvals" / f"{prefix}_resume_{n}.json"
    if not path.is_file():
        raise DuplicateFinalEval(f"Started evaluation requires {path.name}")
    blob = path.read_bytes()
    approved = json.loads(blob)
    tail = rows[-1][1] if rows else None
    if (
        approved.get("started_sha256"),
        approved.get("ledger_tail_sha256"),
        approved.get("claims"),
    ) != (marker_sha, tail, reopening):
        raise PermissionError(
            "Resume approval differs from the marker, ledger or interrupted claims"
        )

    return ResumePlan(completed, reopening, tail, sha256_bytes(blob))


def _record_resume(ledger, plan):
    def unchanged(current):
        if (current[-1][1] if current else None) != plan.tail:
            raise DuplicateFinalEval("Evaluation ledger advanced after the resume was approved")

    append_access_row(
        ledger,
        {"event": "resume", "time_utc": now_utc(), "approval_sha256": plan.approval_sha256},
        check=unchanged,
    )


def _resume_report(ledger):
    rows = read_ledger(ledger)
    return {
        "count": sum(row["event"] == "resume" for row, _ in rows),
        "reinferred_models": [row["model_id"] for row, _ in rows if "reopened_from" in row],
        "adopted_models": [row["model_id"] for row, _ in rows if row.get("adopted") is True],
        "ledger_tail_sha256": rows[-1][1] if rows else None,
    }


def _silo_metrics(result):
    return {s: result[f"aihub-{s}"]["clean"] for s in SILOS}


def _model_id(arm, number, basis):
    return f"e02v2-{arm}-seed0-r{number}-{basis}"


def _scoring_pins(rounds, approval, initial_state, branches, *, representative=None):
    pins = {
        "e02v2-initial-seed0": {
            "checkpoint_sha256": approval["initial_sha256"],
            "model_state_sha256": model_state_sha256(initial_state),
        }
    }
    for arm, entries in rounds.items():
        for number, entry in entries.items():
            checkpoint_sha = entry.metrics["checkpoint"]["sha256"]
            pins[_model_id(arm, number, "ema")] = {
                "checkpoint_sha256": checkpoint_sha,
                "model_state_sha256": entry.metrics["extra"]["ema_sha256"],
            }
            if representative or arm in INTERIM_ARMS:
                pins[_model_id(arm, number, "raw")] = {
                    "checkpoint_sha256": checkpoint_sha,
                    "model_state_sha256": entry.metrics["model_state_sha256"],
                }
    for number, group in branches.items():
        for silo, (published, branch) in group.items():
            pins[_model_id(f"personalized-{silo}", number, "raw")] = {
                "checkpoint_sha256": published.sha256,
                "model_state_sha256": branch["model_state_sha256"],
            }
    return pins


def _score_suite(rounds, history, initial, branches, score, *, representative=None):
    """Execute canonical IDs once and derive the participation and contribution tables."""
    results = {}
    bases = WEIGHT_BASES if representative else ("ema",)
    for basis in bases:
        for arm, entries in rounds.items():
            for number, entry in entries.items():
                name = _model_id(arm, number, basis)
                results[name] = score(name, entry.path, checkpoint_weights(entry.checkpoint, basis))

    initial_path, initial_state = initial
    initial_id = "e02v2-initial-seed0"
    results[initial_id] = score(initial_id, initial_path, initial_state)
    local_ids = {s: f"local-{s}" for s in SILOS}
    local_histories = {s: history[arm].values() for s, arm in local_ids.items()}

    def benefit(basis):
        return {
            str(number): participation(
                _silo_metrics(results[_model_id("fedavg", number, basis)]),
                {
                    s: _silo_metrics(results[_model_id(arm, number, basis)])[s]
                    for s, arm in local_ids.items()
                },
            )
            for number in (20, 40)
        }

    def contributions(basis):
        utility = {
            (): shapley_utility(results[initial_id]),
            SILOS: shapley_utility(results[_model_id("fedavg", 40, basis)]),
        }
        for arm, group in ARMS.items():
            if arm not in ("pooled", "fedavg"):
                utility[group] = shapley_utility(results[_model_id(arm, 40, basis)])
        return {
            "utility": {"|".join(k) if k else "initial": v for k, v in utility.items()},
            **shapley(utility),
        }

    personalized = {}
    for number in (20, 40):
        global_round = rounds["fedavg"][number]
        local = {s: rounds[arm][number] for s, arm in local_ids.items()}
        paths = {
            "fedavg": global_round.path,
            **{local_ids[s]: entry.path for s, entry in local.items()},
        }
        paths.update({f"personalized-{s}": entry[0].path for s, entry in branches[number].items()})

        def score_branch(checkpoint, state, *, number=number, paths=paths):
            arm = checkpoint["inputs"]["arm"]
            basis = "raw" if arm.startswith("personalized-") else representative or "raw"
            name = _model_id(arm, number, basis)
            if name not in results:
                results[name] = score(name, paths[arm], state)
            return _silo_metrics(results[name])

        personalized[str(number)] = score_raw_personalization(
            global_round.checkpoint,
            {s: item.checkpoint for s, item in local.items()},
            {s: entry[1] for s, entry in branches[number].items()},
            score_branch,
            representative=representative,
        )

    val_curve = participation_curve(history["fedavg"].values(), local_histories)
    if representative is None:
        return {
            "models": results,
            "participation": {
                "val_curve": val_curve,
                "test_ema": benefit("ema"),
                "personalization_raw": personalized,
            },
            "shapley": contributions("ema"),
        }

    by_weights = {basis: contributions(basis) for basis in bases}
    return {
        "models": results,
        "participation": {
            "val_curve": val_curve,
            "val_curve_by_weights": {
                basis: participation_curve(history["fedavg"].values(), local_histories, basis=basis)
                for basis in bases
            },
            "test_by_weights": {basis: benefit(basis) for basis in bases},
            "personalization": personalized,
        },
        "shapley": by_weights[representative],
        "shapley_by_weights": by_weights,
    }


def _csv_report(report):
    output = io.StringIO()
    table = csv.writer(output)
    table.writerow(("section", "model_or_round", "cohort", "metric", "value"))
    resume = report["resume"]
    for key in ("count", "ledger_tail_sha256"):
        table.writerow(("resume", "", "", key, resume[key]))
    for key in ("reinferred_models", "adopted_models"):
        for name in resume[key]:
            table.writerow(("resume", name, "", key, True))
    for model, cohorts in report["models"].items():
        for cohort, modes in cohorts.items():
            for mode in ("clean", "noisy"):
                row = modes[mode]
                for metric in ("map50", "recall_macro", "fp_per_normal_image", "groups"):
                    table.writerow((mode, model, cohort, metric, row[metric]))
                for i, cls in enumerate(("scratch", "flaking")):
                    table.writerow((mode, model, cohort, f"ap50/{cls}", row["map50_per_class"][i]))
                    table.writerow(
                        (mode, model, cohort, f"recall/{cls}", row["recall_per_class"][i])
                    )
                for metric, value in diagnostic_rows(row):
                    table.writerow((mode, model, cohort, metric, value))
                for size, values in row["size_640"]["all"].items():
                    table.writerow((mode, model, cohort, f"recall_640/{size}", values["recall"]))
    participation_rows = report["participation"]
    if representative_weights(report):
        table.writerow(
            ("policy", "", "", "representative_weights", report["representative_weights"])
        )
        val_curves = {
            f"participation_val_{basis}": curve
            for basis, curve in participation_rows["val_curve_by_weights"].items()
        }
        key = "val_rehearsal_by_weights" if report["rehearsal"] is not None else "test_by_weights"
        tests = {f"participation_{basis}": rows for basis, rows in participation_rows[key].items()}
        personalizations = participation_rows["personalization"]
        contributions = {
            f"shapley_{basis}": value for basis, value in report["shapley_by_weights"].items()
        }
        for name, alias in report["score_aliases"].items():
            table.writerow(("alias", name, "", "canonical_model_id", alias["canonical_model_id"]))
    else:
        val_curves = {"participation_val": participation_rows["val_curve"]}
        key = "val_rehearsal_ema" if report["rehearsal"] is not None else "test_ema"
        tests = {"participation_ema": participation_rows[key]}
        personalizations = participation_rows["personalization_raw"]
        contributions = {"shapley": report["shapley"]}
    for name, curve in val_curves.items():
        for silo, points in curve.items():
            for point in points:
                for metric, value in point["global_minus_local"].items():
                    table.writerow((name, point["round"], silo, metric, value))
    for name, groups in tests.items():
        for number, cohorts in groups.items():
            for silo, comparisons in cohorts.items():
                for comparison, values in comparisons.items():
                    for metric, value in values.items():
                        table.writerow((name, number, silo, f"{comparison}/{metric}", value))
    for number, entry in personalizations.items():
        for silo, comparisons in entry["per_silo"].items():
            for comparison, values in comparisons.items():
                for metric, value in values.items():
                    table.writerow((entry["label"], number, silo, f"{comparison}/{metric}", value))
    for name, entry in contributions.items():
        for silo, value in entry["phi"].items():
            table.writerow((name, 40, silo, "phi", value))
    return output.getvalue().encode("utf-8")


def run_final(work, vm, code, commit, overlay, *, rehearsal=None):
    if rehearsal is not None and re.fullmatch("[a-z0-9]+", rehearsal) is None:
        raise ValueError("Rehearsal tag must contain only lowercase ASCII letters and digits")
    if sha256_file(overlay) != OVERLAY_SHA256:
        raise PermissionError("The approved W1 training exclusions are required")
    approval, approval_sha = _read_approval(work, commit, rehearsal=rehearsal)
    train, candidate, batch, workers, bench = require_plan(
        work,
        approval["code_commit"],
        "train",
        approval_sha256=approval.get("train_approval_sha256"),
    )
    _check_approval(approval, train, rehearsal=rehearsal)
    representative = representative_weights(train)
    code_changes = _check_code(work, code, approval)
    status = work / "e02v2/status"
    evaluation = work / "e02v2/final_eval"
    split, name_prefix = "test", "final_eval_seed0"
    if rehearsal is not None:
        status /= Path("rehearsal") / rehearsal
        evaluation = status
        split, name_prefix = "val", "rehearsal_final_eval_seed0"
    ledger = evaluation / "access_seed0.jsonl"
    marker = evaluation / "started_seed0.json"
    scores = evaluation / "scores"
    if find_complete(status, f"{name_prefix}.json") is not None:
        raise DuplicateFinalEval("Seed-0 final evaluation already has a final report")
    identity = {
        "campaign": CAMPAIGN,
        "code_commit": approval["code_commit"],
        "eval_code_commit": commit,
        "holdout": False,
        "approval_sha256": approval_sha,
        "rehearsal": rehearsal,
        "split": split,
        **policy_identity(train),
    }
    if includes_640(train):
        identity[CANDIDATE_OPT_IN] = True
    if approved_selection_rule(train) != DEFAULT_SELECTION_RULE:
        identity["model_selection"] = train["selection"]
    marker_blob = marker.read_bytes() if marker.is_file() else None
    if marker_blob is None and (ledger.exists() or (status / f"{name_prefix}.csv").exists()):
        raise PermissionError("Evaluation artifacts exist without their start marker")
    started = json.loads(marker_blob) if marker_blob is not None else None
    if started is not None and started["identities"] != identity:
        raise PermissionError("Started evaluation has a different approval or code identity")
    resume = (
        _resume_approval(work, ledger, sha256_bytes(marker_blob), scores, rehearsal)
        if started is not None
        else None
    )
    completed = resume.completed if resume else {}
    reopening = resume.reopening if resume else {}

    arch, _ = ALL_CANDIDATES[candidate]
    configs = {
        arm: _cfg(
            code,
            overlay,
            candidate,
            arm,
            0,
            "train",
            bench["weight_sha256"],
            batch,
            workers,
            plan=train,
        )
        for arm in ARMS
    }
    rounds, history, initial_path, initial_state = _frozen_runs(
        work,
        approval,
        train,
        arch,
        bench["weight_sha256"],
        {arm: config_sha256(cfg) for arm, cfg in configs.items()},
    )
    cfg = configs["pooled"]
    if {"conf": cfg.eval.conf_deploy, "iou": cfg.eval.match_iou} != OPERATING_POINT:
        raise ValueError("Selected config does not match the approved operating point")
    profile_path = code / "configs/train/e02v2_noise.yaml"
    if sha256_file(profile_path) != train["noise_profile_sha256"]:
        raise PermissionError(
            "Evaluation noise settings differ from the approved training settings"
        )
    profile = approved_noise_profile(profile_path, train)
    device, _, _ = _require_gpu()
    check_precision_device(train["precision"], device)
    branches = _restore_branches(evaluation, started, rounds) if started is not None else None
    sets, validation, calibration = _prepare(work, vm, train, cfg, profile)
    model = build_model(arch, 2, cfg.loss, total_epochs=200).to(device)
    cases = {f"aihub-{s}": validation[s] for s in SILOS} if split == "val" else None
    cohort_record = find_complete(evaluation, "cohorts_seed0.json")
    field_ship_groups = json.loads(cohort_record.path.read_bytes()) if cohort_record else {}
    resume_written = False
    aliases, canonical, scored = {}, {}, {}

    def before_ledger_write():
        nonlocal resume_written
        if resume is not None and not resume_written:
            _record_resume(ledger, resume)
            resume_written = True

    with TemporaryDirectory(dir=vm, prefix="final-eval-") as scratch:
        old = configure_determinism(cfg.runtime.deterministic)
        old_tf32 = torch_tf32(False)
        try:
            if branches is None:
                branches = _frozen_personalization(
                    model, rounds, sets, configs["fedavg"], device, evaluation / "checkpoints"
                )
            pins = _scoring_pins(
                rounds, approval, initial_state, branches, representative=representative
            )
            if not (completed.keys() | reopening.keys()) <= pins.keys():
                raise PermissionError("Evaluation ledger names an unapproved model")
            scoring_scope = {"identities": identity, "models": pins}
            marker_written = started is not None

            def score_unique(name, checkpoint, state):
                nonlocal marker_written
                if name in completed:
                    published = _artifact(scores, f"{name}.json", completed[name])
                    saved = json.loads(published.path.read_bytes())
                    if (saved.get("model_id"), saved.get("identities")) != (name, identity) or any(
                        saved.get(k) != v for k, v in pins[name].items()
                    ):
                        raise PermissionError(
                            "Completed evaluation score differs from its approved model"
                        )
                    return saved["metrics"]

                def infer(approved_state):
                    nonlocal cases, field_ship_groups
                    if cases is None:
                        cases, field_ship_groups = _test_cases(
                            work, Path(scratch), cfg, approval, train
                        )
                        publish_bytes(
                            pretty_json_bytes(field_ship_groups),
                            evaluation,
                            "cohorts_seed0.json",
                            exclusive=True,
                        )
                    model.load_state_dict(approved_state, strict=True)
                    return score_test_cases(
                        model,
                        cfg,
                        cases,
                        device,
                        policy=approval["policy"],
                        noise=(profile, calibration, train["noise_seed"]),
                        split=split,
                    )

                if not marker_written:
                    _start_marker(marker, identity, branches)
                    marker_written = True
                pub = score_once(
                    ledger,
                    scores,
                    scoring_scope,
                    name,
                    checkpoint,
                    state,
                    identity,
                    infer,
                    resume_claim=reopening.get(name),
                    before_write=before_ledger_write,
                )
                return json.loads(pub.path.read_bytes())["metrics"]

            def score(name, checkpoint, state):
                if representative is None:
                    return score_unique(name, checkpoint, state)
                pin = pins[name]
                original = canonical.setdefault(pin["model_state_sha256"], name)
                if original != name:
                    if (
                        name in completed
                        or name in reopening
                        or sha256_file(checkpoint) != pin["checkpoint_sha256"]
                        or model_state_sha256(state) != pin["model_state_sha256"]
                    ):
                        raise PermissionError(
                            "Evaluation alias differs from its frozen score identity"
                        )
                    aliases[name] = pin | {"canonical_model_id": original}
                    return scored[original]
                scored[name] = score_unique(name, checkpoint, state)
                return scored[name]

            report = _score_suite(
                rounds,
                history,
                (initial_path, initial_state),
                branches,
                score,
                representative=representative,
            )
        finally:
            torch_tf32(*old_tf32)
            configure_determinism(old)
    before_ledger_write()
    if rehearsal is not None:
        tag = "by_weights" if representative else "ema"
        report["participation"][f"val_rehearsal_{tag}"] = report["participation"].pop(f"test_{tag}")
    if representative:
        report["score_aliases"] = aliases
        report["personalization_sources"] = {
            str(number): {s: branch["inputs"] for s, (_, branch) in group.items()}
            for number, group in branches.items()
        }
    report.update(
        identity,
        schema="nova508.e02v2.final_eval/v1" if rehearsal is None else "nova508.e02v2.rehearsal/v1",
        use_for_final_results=rehearsal is None,
        policy=approval["policy"],
        operating_point=OPERATING_POINT,
        field_ship_groups=field_ship_groups,
        code_changes=code_changes,
        resume=_resume_report(ledger),
    )
    csv_pub = publish_bytes(
        _csv_report(report), status, f"{name_prefix}.csv", exclusive=started is None
    )
    report.update(csv_sha256=csv_pub.sha256, csv_name=csv_pub.path.name)
    return publish_bytes(
        pretty_json_bytes(report), status, f"{name_prefix}.json", exclusive=started is None
    )


def torch_tf32(matmul, cudnn=None):
    import torch

    prior = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = matmul if cudnn is None else cudnn
    return prior


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vm", "code", "overlay"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--rehearsal")
    args = parser.parse_args(argv)
    try:
        result = run_final(
            args.work, args.vm, args.code, args.commit, args.overlay, rehearsal=args.rehearsal
        )
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")
    print(result.path.name, result.sha256)


if __name__ == "__main__":
    main()

"""Approved Colab entry points for the integrated candidate and comparison runs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import torch

from training.checkpoint import (
    RunAlreadyComplete,
    model_state_sha256,
    read_checkpoint,
    round_ckpt_name,
    round_metrics_name,
)
from training.config import load_config
from training.data import Item, load_index, select
from training.device import resolve_device
from training.e02_augment import local_cache_dir
from training.e02_batch import RoundStatus
from training.e02_colab import redact_mount
from training.e02_subset import require_training_subset
from training.e02v2_arrivals import (
    FIELD_CUTOFF,
    SILOS,
    _field_image,
    _group,
    _time,
    field_train_items,
)
from training.e02v2_benchmark import (
    ALL_CANDIDATES,
    CANDIDATE_OPT_IN,
    CANDIDATES,
    GPU_TYPES,
    OVERLAY_SHA256,
    PRECISIONS,
    approved_candidates,
    benchmark_gpu_class,
    check_precision_device,
    includes_640,
)
from training.e02v2_cache import RGBCache
from training.e02v2_eval import (
    DEFAULT_SELECTION_RULE,
    MACRO_F1_RULE,
    PHONE_LIMIT_MS,
    approved_selection_rule,
    check_phone_gate,
    checkpoint_weights,
    choose_candidate,
    choose_view,
    diagnostic_rows,
    score_validation,
    view_by_validation,
    view_selection_scores,
)
from training.e02v2_noise import calibration_from_sessions, load_noise_profile
from training.e02v2_policy import (
    PILOT_ROUNDS,
    TRAIN_ROUNDS,
    WEIGHT_BASES,
    benchmark_mosaic,
    mosaic_off_epochs,
    policy_identity,
    representative_weights,
    training_policy,
    training_tuning,
    training_tuning_overrides,
)
from training.e02v2_rounds import ARMS, StageTrainSets, run_rounds
from training.e02v2_stage import stage_splits
from training.e02v2_weights import require_pin
from training.hashing import canonical_json, pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import _read_rows
from training.model import build_model, transfer_backbone
from training.paths import load_approval
from training.run import default_evaluator
from training.seed import seed_everything
from training.store import find_by_sha, find_complete, publish_bytes

CAMPAIGN = "e02v2-20261129"
PILOT_APPROVAL = "e02v2_pilot_20261129.json"
TRAIN_APPROVAL = "e02v2_train_go_20261129.json"
AIHUB_APPROVAL = "e02v2_aihub_v2_20261129.json"
SUBSET_ID = "e02_v2_20261129a"


def under(root, name):
    rel = Path(name)
    out = (root / rel).resolve()
    if (
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or not out.is_relative_to(root.resolve())
    ):
        raise ValueError("Integrated artifact must use an approved relative path")
    return out


def pinned_json(work, pin):
    path = under(work, pin["rel"])
    data = path.read_bytes()
    if sha256_bytes(data) != pin["sha256"]:
        raise PermissionError("Integrated artifact checksum differs from its approval")
    return json.loads(data)


def data_identity(plan):
    return (
        {
            k: plan.get(k)
            for k in (
                "subset_complete",
                "arrivals",
                "field_train_rel",
                "field_val",
                "field_stats",
                "noise_seed",
                "precision",
            )
        }
        | policy_identity(plan)
        | ({CANDIDATE_OPT_IN: True} if includes_640(plan) else {})
        | ({"selection_rule": MACRO_F1_RULE} if plan.get("selection_rule") == MACRO_F1_RULE else {})
    )


def _selection_rule_for_plan(plan):
    rule = approved_selection_rule(plan)
    if rule == MACRO_F1_RULE and representative_weights(plan) != "raw":
        raise PermissionError("Macro F1 requires the same approved raw weights in pilot and train")
    return rule


def require_plan(work, code_commit, phase, candidate=None, *, approval_sha256=None):
    names = {"pilot": PILOT_APPROVAL, "train": TRAIN_APPROVAL}
    path = work / "approvals" / names[phase]
    if not path.is_file():
        raise PermissionError(f"Missing integrated {phase} approval: {path.name}")
    blob = path.read_bytes()
    plan = json.loads(blob)
    candidates = approved_candidates(plan)
    extended = includes_640(plan)
    protocol = policy_identity(plan)
    rule = _selection_rule_for_plan(plan)
    needs_pin = (
        extended
        or protocol
        or rule == MACRO_F1_RULE
        or (phase == "train" and rule != DEFAULT_SELECTION_RULE)
    )
    if (needs_pin or approval_sha256 is not None) and approval_sha256 != sha256_bytes(blob):
        raise PermissionError("Integrated approval differs from the common approval checksum")
    if protocol and not re.fullmatch(r"[0-9a-f]{64}", plan.get("noise_profile_sha256", "")):
        raise PermissionError("Training policy requires an approved noise profile checksum")
    if (plan.get("campaign"), plan.get("code_commit"), plan.get("phase")) != (
        CAMPAIGN,
        code_commit,
        phase,
    ):
        raise PermissionError("Integrated approval has a different campaign, code or phase")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", plan["subset_complete"])
        or type(plan["noise_seed"]) is not int
        or plan["noise_seed"] < 0
    ):
        raise ValueError("The approval needs a sealed subset and a frozen noise seed")
    if plan.get("gpu_class") not in {name.lower() for name in GPU_TYPES}:
        raise ValueError("The approval must specify a measured GPU class")
    if plan.get("precision") not in PRECISIONS:
        raise ValueError("The approval must specify fp32 or amp_bf16 precision")
    if phase == "train":
        chosen, policy, trial, selection = verify_selection(work, plan)
        if (plan["candidate"], plan["policy"]) != (chosen, policy):
            raise PermissionError(
                "Approved candidate or inference policy differs from the sealed val results"
            )
        candidate = chosen
        plan["selection"] = selection
    if candidate not in candidates:
        raise PermissionError("Candidate is not enabled by the integrated approval")
    settings = plan["benchmarks"][candidate]
    report = pinned_json(work, settings)
    if candidate not in CANDIDATES and report.get(CANDIDATE_OPT_IN) is not True:
        raise PermissionError("The 640 benchmark must record the candidate approval")
    measured_precision = report.get("precision")
    if measured_precision == "float32":  # G-01c used this spelling for FP32.
        measured_precision = "fp32"
    if measured_precision != plan["precision"]:
        raise PermissionError("Benchmark precision differs from the approval")
    if (extended or protocol) and report.get("mosaic", 1.0) != benchmark_mosaic(plan):
        raise PermissionError("Benchmark mosaic differs from the approved first pilot epoch")
    tuning = training_tuning(protocol.get("training_policy", {}))
    if canonical_json(report.get("training_tuning", {})) != canonical_json(tuning):
        raise PermissionError("Benchmark training settings differ from the approved policy")
    if (
        report.get("candidate") != candidate
        or report.get("subset_complete") != plan["subset_complete"]
        or report.get("assembly_input_overlay_sha256") != OVERLAY_SHA256
        or benchmark_gpu_class(report.get("gpu", "")) != plan["gpu_class"]
        or report.get("gpu_class", plan["gpu_class"]) != plan["gpu_class"]
    ):
        raise PermissionError("Benchmark result does not match the selected dataset and candidate")
    measured = report["physical_batch"]
    batch = settings.get("batch", measured)
    workers = settings.get("workers", report["workers"])
    if type(batch) is not int or not 1 <= batch <= measured or workers not in (0, 2, 4, 8):
        raise ValueError("Batch or loader workers exceed the validated configuration")
    if phase == "train" and (trial["batch"], trial["workers"]) != (batch, workers):
        raise PermissionError("Training loader settings differ from the selected pilot")
    if phase == "train":
        initial = trial.get("init_state_sha256", "")
        profile = trial.get("noise_profile_sha256", "")
        if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in (initial, profile)):
            raise PermissionError(
                "The selected pilot must seal the initialization and noise profile"
            )
        by_seed = plan.get("init_state_sha256_by_seed", {})
        if (
            by_seed.get("0", initial) != initial
            or plan.get("noise_profile_sha256", profile) != profile
        ):
            raise PermissionError(
                "Training approval differs from the selected pilot initialization or noise profile"
            )
        plan["init_state_sha256_by_seed"] = {**by_seed, "0": initial}
        plan["noise_profile_sha256"] = profile
    return plan, candidate, batch, workers, report


def verify_selection(work, plan):
    rows, reports = {}, {}
    protocol = policy_identity(plan)
    representative = representative_weights(plan)
    rule = _selection_rule_for_plan(plan)
    candidates = approved_candidates(plan)
    if plan["pilot_reports"].keys() != candidates.keys():
        raise PermissionError("The approved candidate trials must exactly match the candidate list")
    if includes_640(plan) and plan["benchmarks"].keys() != candidates.keys():
        raise PermissionError("The approved benchmarks must exactly match the candidate list")
    if "phone_gate" not in plan:
        raise PermissionError("The train approval must pin the S22+ phone measurement")
    phone = check_phone_gate(pinned_json(work, plan["phone_gate"]), candidates=candidates)
    for candidate, pin in plan["pilot_reports"].items():
        val = pinned_json(work, pin)
        if (
            val.get("candidate") != candidate
            or val.get("code_commit") != plan["code_commit"]
            or val.get("data") != data_identity(plan)
            or val.get("gpu_class") != plan["gpu_class"]
            or val.get("benchmark_sha256") != plan["benchmarks"][candidate]["sha256"]
            or val.get("batch") != plan["benchmarks"][candidate].get("batch", val.get("batch"))
            or (protocol and val.get("noise_profile_sha256") != plan.get("noise_profile_sha256"))
        ):
            raise PermissionError("Candidate trial has different frozen data, code or batch")
        if representative:
            by_weights = val.get("validation_by_weights", {})
            if (
                set(by_weights) != set(WEIGHT_BASES)
                or val["validation"] != by_weights[representative]
            ):
                raise PermissionError(
                    "Candidate trial does not use the approved representative weights"
                )
        reports[candidate] = val
        rows[candidate] = val["validation"]["whole"] | {"seed0_finish": pin["seed0_finish"]}
    selected = choose_candidate(rows, phone, selection_rule=rule, candidates=candidates)
    chosen = selected["candidate"]
    trial = reports[chosen]
    policy = choose_view(trial["validation"], phone[chosen], selection_rule=rule)
    record = {
        "phone_condition": selected["phone_condition"],
        "phone_p50_ms": selected["phone_p50_ms"],
        "phone_limit_ms": PHONE_LIMIT_MS,
        "phone_gate_sha256": plan["phone_gate"]["sha256"],
        "tiles_excluded_by_phone": policy == "whole"
        and view_by_validation(trial["validation"], selection_rule=rule) == "tiles",
    }
    if rule != DEFAULT_SELECTION_RULE:
        record.update(
            selection_rule=rule,
            candidate_scores=selected["scores"],
            view_scores=view_selection_scores(trial["validation"], rule),
        )
    return chosen, policy, trial, record


def selection_report(work, plan):
    """What a train approval has to name: the candidate, the inference policy and the reason."""
    chosen, policy, _, record = verify_selection(work, plan)
    return {"candidate": chosen, "policy": policy, **record}


def _cfg(code, overlay, candidate, arm, seed, phase, digest, batch, workers, *, plan=None):
    plan = plan or {}
    arch, size = approved_candidates(plan)[candidate]
    overrides = [
        f"arm={arm.split('-')[0]}",
        f"model.arch={arch}",
        f"model.imgsz=[{size},{size}]",
        f"model.init_file_sha256={json.dumps(digest)}",
        "data.max_normal_fraction=1.0",
        f"seed={seed}",
        f"budget.batch_size={batch}",
        f"runtime.num_workers={workers}",
        "eval.report_checkpoint=last",
    ]
    if arm.startswith("local-"):
        overrides.append(f"local_silo={arm.removeprefix('local-')}")
    rounds = PILOT_ROUNDS if phase == "pilot" else TRAIN_ROUNDS
    overrides.append(f"budget.rounds={rounds}")
    policy = policy_identity(plan)
    if phase == "pilot" or policy:
        overrides.append(f"e02_augment.mosaic_off_epochs={mosaic_off_epochs(plan, phase)}")
    if policy:
        settings = training_policy(plan)
        overrides.append(f"e02_augment.mosaic={settings['mosaic']}")
        if "mosaic_off_scope" in settings:
            overrides.append(f"e02_augment.mosaic_off_scope={settings['mosaic_off_scope']}")
        overrides.extend(training_tuning_overrides(training_tuning(settings)))
    root = code / "configs/train"
    return load_config([root / "base.yaml", root / "e02_v1.yaml", overlay], overrides)


def _field_cohort(rows, split, known_groups):
    items, kinds = [], {}
    for row in rows:
        if (
            row["split"] != split
            or not row.get("reviewed_at")
            or _time(row["reviewed_at"]) > FIELD_CUTOFF
        ):
            raise ValueError("Field cohort has an unreviewed label or a different split")
        group = "field-" + sha256_bytes(canonical_json(_group(row)).encode())[:16]
        if group in known_groups:
            raise ValueError("A field cohort overlaps an earlier split")
        r = _field_image(row, "field", group)
        it = Item(
            r["image_key"],
            r["rel_path"],
            r["width"],
            r["height"],
            r["bucket"],
            r["split"],
            r["group_id"],
            r["is_normal"],
            tuple(map(tuple, r["boxes"])),
        )
        kinds[it.image_key] = (r["kind"], r["target"])
        items.append(it)
    if len(kinds) != len(items) or len({i.rel_path for i in items}) != len(items):
        raise ValueError("Duplicate image key or path in field cohort")
    return items, kinds


def _copy_field_train(root, target, row):
    src = under(root, row["rel_path"])
    dst = under(target, row["rel_path"])
    if not dst.is_file():
        blob = src.read_bytes()
        if sha256_bytes(blob) != row["image_sha256"]:
            raise ValueError("Reviewed field training image changed")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as file:
            file.write(blob)
    elif sha256_file(dst) != row["image_sha256"]:
        raise ValueError("VM cache has a different reviewed field image")
    return dst


def _prepare(work, vm, plan, cfg, profile):
    cache_dir = local_cache_dir(vm, True)
    arrivals = pinned_json(work, plan["arrivals"])
    if (
        arrivals["aihub_complete"] != plan["subset_complete"]
        or arrivals["train_exclusions_sha256"] != OVERLAY_SHA256
    ):
        raise PermissionError("Arrivals differ from the approved subset or W1 exclusions")
    approval = work / "approvals" / AIHUB_APPROVAL
    granted = load_approval(approval)
    if (granted.subset_id, granted.complete_sha256) != (SUBSET_ID, plan["subset_complete"]):
        raise PermissionError("AI Hub training approval does not match the campaign")
    root = stage_splits(
        work, vm / "subsets", SUBSET_ID, approval, plan["subset_complete"], ("train", "val")
    )
    require_training_subset(root, cfg, "approved")
    index = load_index(root, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude)
    train = select(index, "train", SILOS)
    fingerprints = {
        row["tar_member"]: row["image_sha256"]
        for row in _read_rows(root / "subset_images.csv")
        if row["split"] == "train"
    }
    field = field_train_items(arrivals)
    field_roots = {}
    if field:
        field_src = under(work, plan["field_train_rel"])
        local = vm / "field" / plan["arrivals"]["sha256"]
        rows = {r["image_key"]: r for r in arrivals["field"]}
        for it in field:
            source = _copy_field_train(field_src, local, rows[it.image_key])
            relative = str(Path("e02v2-field") / it.rel_path)
            if relative in fingerprints:
                raise ValueError("Field training file keys collide")
            field_roots[relative] = source
            fingerprints[relative] = rows[it.image_key]["image_sha256"]
            train.append(replace(it, rel_path=relative))
    stats = pinned_json(work, plan["field_stats"]) if plan.get("field_stats") else []
    calibration = calibration_from_sessions(stats, profile)
    cache = RGBCache(root, cfg.model.imgsz, fingerprints, cache_dir, sources=field_roots)
    sets = StageTrainSets(arrivals, train, cfg, cache, profile, calibration)
    val = {s: (index.root, select(index, "val", (s,))) for s in SILOS}
    if plan.get("field_val"):
        spec = plan["field_val"]
        rows = pinned_json(work, spec)
        root = under(work, spec["image_root_rel"])
        items, _ = _field_cohort(rows, "val", {i.group_id for i in field})
        for row in rows:
            if sha256_file(under(root, row["rel_path"])) != row["image_sha256"]:
                raise ValueError("Reviewed field validation image changed")
        val["field"] = (root, items)
    return sets, val, calibration


def _run_status(work, run_id, code_commit, phase, cfg, device, gpu_class):
    status = RoundStatus(
        work,
        run_id,
        CAMPAIGN,
        code_commit,
        phase,
        torch.cuda.get_device_name(device),
        namespace="e02v2",
        rounds=cfg.budget.rounds,
        gpu_class=gpu_class,
    )
    status.sync(strict=False)
    status.write("running")
    return status


def _require_gpu(measured_class=None):
    device = resolve_device("cuda")
    gpu = torch.cuda.get_device_name(device)
    gpu_class = benchmark_gpu_class(gpu)
    if measured_class is not None and gpu_class != measured_class:
        raise ValueError(f"The pilot measurement requires {measured_class.upper()}")
    return device, gpu, gpu_class


def approved_noise_profile(path, plan):
    profile = load_noise_profile(path)
    if policy_identity(plan):
        profile["ema_decay"] = training_policy(plan)["ema_decay"]
    return profile


def launch(work, vm, code, commit, phase, arm, seed, candidate, overlay, *, approval_sha256=None):
    plan, candidate, batch, workers, bench = require_plan(
        work, commit, phase, candidate, approval_sha256=approval_sha256
    )
    if (
        arm not in ARMS
        or seed not in (0, 1, 2)
        or (phase == "pilot" and (arm, seed) != ("pooled", 0))
    ):
        raise ValueError("The notebook targets a different fixed arm or seed")
    if sha256_file(overlay) != OVERLAY_SHA256:
        raise PermissionError("The approved W1 training exclusions are required")
    device, gpu, gpu_class = _require_gpu(plan["gpu_class"] if phase == "pilot" else None)
    check_precision_device(plan["precision"], device)
    arch, _ = ALL_CANDIDATES[candidate]
    weights = vm / "weights" / f"{arch}.pt"
    pin = require_pin(work, weights, arch)
    if (bench["weight_sha256"], bench["weight_bytes"]) != pin:
        raise PermissionError("The VM weights differ from the benchmark's approved initialization")
    cfg = _cfg(code, overlay, candidate, arm, seed, phase, pin[0], batch, workers, plan=plan)
    profile_path = code / "configs/train/e02v2_noise.yaml"
    profile_sha = sha256_file(profile_path)
    if (phase == "train" or policy_identity(plan)) and profile_sha != plan["noise_profile_sha256"]:
        raise PermissionError("Noise profile differs from the selected pilot")
    profile = approved_noise_profile(profile_path, plan)
    seed_everything(seed)
    model = build_model(arch, 2, cfg.loss, cfg.budget.rounds * cfg.budget.local_epochs)
    transfer_backbone(model, weights, pin[0], approved_asset=(arch, pin[1]))
    initial_sha = model_state_sha256(model.state_dict())
    if phase == "train" and initial_sha != plan["init_state_sha256_by_seed"].get(str(seed)):
        raise PermissionError("Model initialization differs from the common approved seed state")
    sets, val, calibration = _prepare(work, vm, plan, cfg, profile)
    run_id = f"e02v2-pilot-{candidate}" if phase == "pilot" else f"e02v2-{arm}-seed{seed}"
    identity = data_identity(plan) | {
        "candidate": candidate,
        "code_commit": commit,
        "benchmark_gpu_class": plan["gpu_class"],
        "weight_sha256": pin[0],
        "init_state_sha256": initial_sha,
        "noise_profile_sha256": profile_sha,
        "benchmark_sha256": plan["benchmarks"][candidate]["sha256"],
        "policy": plan.get("policy"),
        "selection": plan.get("selection"),
    }
    val_sets = {s: val[s][1] for s in SILOS}
    evaluate = default_evaluator(cfg, val["s1"][0], val_sets, device)
    status = _run_status(work, run_id, commit, phase, cfg, device, gpu_class)
    mirror = work / "e02v2"
    try:
        try:
            final = run_rounds(
                cfg,
                arm,
                model,
                sets,
                evaluate,
                work=vm,
                run_id=run_id,
                identities=identity,
                profile=profile,
                mirror=mirror,
                on_round=lambda _r: status.sync(),
                precision=plan["precision"],
            )
        except RunAlreadyComplete:
            pub = find_complete(mirror / "runs" / run_id, round_metrics_name(cfg.budget.rounds))
            if pub is None:
                raise
            final = json.loads(pub.path.read_bytes())
        posted = find_by_sha(
            mirror / "checkpoints" / run_id,
            round_ckpt_name(cfg.budget.rounds),
            final["checkpoint"]["sha256"],
        )
        if posted is None:
            raise ValueError("Last round was not sealed to Drive")
        checkpoint = read_checkpoint(posted.path)
        if any(checkpoint["inputs"].get(k) != v for k, v in identity.items()):
            raise PermissionError("Existing run belongs to other approved inputs")
        if phase == "pilot":
            representative = representative_weights(plan)
            selection_opts = (
                {"selection_rule": MACRO_F1_RULE}
                if plan.get("selection_rule") == MACRO_F1_RULE
                else {}
            )
            validation_by_weights, val_seconds = {}, {}
            for basis in WEIGHT_BASES if representative else ("ema",):
                model.load_state_dict(checkpoint_weights(checkpoint, basis), strict=True)
                model.to(device)
                started = time.perf_counter()
                validation_by_weights[basis] = score_validation(
                    model,
                    cfg,
                    val,
                    device,
                    (profile, calibration, plan["noise_seed"]),
                    **selection_opts,
                )
                val_seconds[basis] = time.perf_counter() - started
            validation = validation_by_weights[representative or "ema"]
            name = f"pilot_{candidate}.json"
            phase_measurements = []
            for number in (1, 2):
                metrics = find_complete(mirror / "runs" / run_id, round_metrics_name(number))
                if metrics is None:
                    raise ValueError("Pilot phase metrics were not sealed to Drive")
                phase_measurements.append(json.loads(metrics.path.read_bytes())["extra"])
            payload = {
                "run_id": run_id,
                "candidate": candidate,
                "code_commit": commit,
                "data": data_identity(plan),
                "gpu": gpu,
                "gpu_class": gpu_class,
                "precision": plan["precision"],
                "benchmark_sha256": identity["benchmark_sha256"],
                "batch": batch,
                "workers": workers,
                "validation": validation,
                "calibration": calibration,
                "init_state_sha256": initial_sha,
                "noise_profile_sha256": profile_sha,
                "checkpoint": posted.sha256,
                "phase_measurements": phase_measurements,
            }
            if representative:
                payload["validation_by_weights"] = validation_by_weights
                payload["val_seconds_by_weights"] = val_seconds
            output = io.StringIO()
            table = csv.writer(output)
            header = ("policy", "cohort", "mode", "metric", "value")
            table.writerow(("weights", *header) if representative else header)
            for basis, comparison in validation_by_weights.items():
                prefix = (basis,) if representative else ()
                for view, summary in comparison.items():
                    for cohort, modes in summary["cohorts"].items():
                        for mode, metrics in modes.items():
                            for metric, value in diagnostic_rows(metrics):
                                table.writerow((*prefix, view, cohort, mode, metric, value))
                    for metric, value in summary["selection_metrics"].items():
                        encoded = canonical_json(value) if metric == MACRO_F1_RULE else value
                        table.writerow((*prefix, view, "pooled", "clean", metric, encoded))
            destination = work / "e02v2" / "status"
            csv_pub = publish_bytes(
                output.getvalue().encode(), destination, f"pilot_{candidate}.csv", exclusive=True
            )
            payload.update(csv_name=csv_pub.path.name, csv_sha256=csv_pub.sha256)
            publish_bytes(pretty_json_bytes(payload), destination, name, exclusive=True)
        status.sync()
        status.write("complete")
    except Exception as exc:
        status.write("stopped", error=type(exc).__name__)
        raise
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    for k in ("work", "vm", "code", "overlay"):
        parser.add_argument(f"--{k}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--phase", choices=("pilot", "train"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--candidate", choices=ALL_CANDIDATES)
    parser.add_argument("--approval-sha256")
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            plan, candidate, _, _, _ = require_plan(
                args.work,
                args.commit,
                args.phase,
                args.candidate,
                approval_sha256=args.approval_sha256,
            )
            device, _, _ = _require_gpu(plan["gpu_class"] if args.phase == "pilot" else None)
            check_precision_device(plan["precision"], device)
            print(ALL_CANDIDATES[candidate][0])
        else:
            launch(
                args.work,
                args.vm,
                args.code,
                args.commit,
                args.phase,
                args.arm,
                args.seed,
                args.candidate,
                args.overlay,
                approval_sha256=args.approval_sha256,
            )
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")


if __name__ == "__main__":
    main()

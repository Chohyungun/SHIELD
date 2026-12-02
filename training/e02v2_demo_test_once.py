"""Score the frozen demo models once on silo test and the common holdout after approval."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from training import e02v2_demo as demo
from training.checkpoint import model_state_sha256, now_utc
from training.config import load_config
from training.data import load_index, select
from training.e02_augment import local_cache_dir
from training.e02_colab import redact_mount
from training.e02v2_colab import _require_gpu
from training.e02v2_demo_diagnosis import (
    _read_local_artifact,
    box_level,
    read_run_report,
    validation_runtime,
)
from training.e02v2_eval import _score_once, photo_level
from training.e02v2_stage import _stage_splits
from training.evaluate import DuplicateFinalEval, append_access_row, coco_map, predict, read_ledger
from training.hashing import canonical_json, pretty_json_bytes, sha256_bytes
from training.model import build_model
from training.postprocess import PostCfg
from training.store import publish_bytes

BASE = "e02v2_demo_test_once_20261130"
FOLDER = "e02v2/test_once_20261130"
SCHEMA = "nova508.e02v2.demo-test-once/v1"
CONTRACT_SHA = "ad133fd1fb6318af7f5e5c79c7c64e4d3d2f00c4de5ec01408d25e6310ae0770"
TABLE_SHA = "05143662b692a7ccbc9caea5ab7c4fed18f4945f8dab0ccea0feebf3c42e4597"
OPERATING = {"weights": "raw", "conf": 0.25, "match_iou": 0.5, "nms_iou": 0.70, "class_aware": True}
EXPECTED = {"test": 594, "holdout": 447}
SILOS = demo.SILOS
RESUME_REASONS = ("connection_lost", "artifact_unavailable", "storage_unavailable")
RAW_NAME = "demo_last_raw.pt"
NOTE = "val 로 고른 설정, 시험셋 1회 채점"
METRICS = (
    "images",
    "tp",
    "fp",
    "fn",
    "recall",
    "precision",
    "f1",
    "map50",
    "map50_95",
    "photo_matches",
    "photo_match_rate",
    "normal_photos",
    "normal_alarms",
    "normal_alarm_rate",
)


@dataclass(frozen=True)
class Model:
    group: str
    tag: str
    seed: int
    commit: str

    @property
    def key(self):
        return f"e02v2-n31-{self.group}-{self.tag.replace('_', '-')}"

    @property
    def family(self):
        return {
            "fedavg": "demo_interim_fedavg",
            "pooled": "demo_interim",
            "local": demo.LOCAL_FAMILY,
        }[self.group]


MODELS = (
    Model("fedavg", "g", 0, "e935789f62fbf837848fb5133e31be2bb6fa8185"),
    Model("fedavg", "gseed1", 1, "1f4d5ffc92ac909b8019fef69a1511820c050baa"),
    Model("fedavg", "gseed2", 2, "1f4d5ffc92ac909b8019fef69a1511820c050baa"),
    Model("pooled", "g", 0, "b62de00c148f7fbb17e46587382a51200e08aa34"),
    *(Model("local", f"local_{s}", 0, "68e1a8e6d1c5a8629cab995e2bbc803139d1de6f") for s in SILOS),
)


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _pinned_json(path, expected_sha):
    if not _is_sha(expected_sha):
        raise PermissionError("A reviewed SHA-256 is required")
    payload = _read_local_artifact(path)
    if sha256_bytes(payload) != expected_sha:
        raise PermissionError(f"SHA-256 differs: {path.name}")
    return json.loads(payload)


def _receipt(path, data):
    marker_path = path.with_name(path.name + ".complete.json")
    digest = sha256_bytes(data)
    if json.loads(_read_local_artifact(marker_path)) != {
        "name": path.name,
        "sha256": digest,
        "size": len(data),
    }:
        raise PermissionError(f"Completion marker differs: {path.name}")
    return digest


def _approval_scope(commit):
    if not isinstance(commit, str) or re.fullmatch("[a-f0-9]{40}", commit) is None:
        raise ValueError("The N31 evaluation commit must be a full git SHA")
    return {
        "schema": SCHEMA,
        "code_commit": commit,
        "contract_sha256": CONTRACT_SHA,
        "subset_id": demo.SUBSET,
        "complete_sha256": demo.COMPLETE,
        "subset_images_sha256": TABLE_SHA,
        "allowed_splits": ["test", "holdout"],
        "image_counts": EXPECTED,
        "operating_point": OPERATING,
    }


def _authority(document):
    if document.get("authorization") != "APPROVED" or any(
        not isinstance(document.get(k), str) or not document[k].strip()
        for k in ("approved_by", "approved_at", "ref")
    ):
        raise PermissionError("An explicit N31 approval from the lead is required")


def _read_approval(work, commit, digest):
    path = work / "approvals" / (BASE + ".json")
    document = _pinned_json(path, digest)
    _authority(document)
    if any(
        canonical_json(document.get(key)) != canonical_json(value)
        for key, value in _approval_scope(commit).items()
    ):
        raise PermissionError("N31 approval differs from the frozen code, data or operating point")
    models = document.get("models")
    if (
        not isinstance(models, dict)
        or models.keys() != {model.key for model in MODELS}
        or any(
            not isinstance(pins, dict)
            or pins.keys() != {"raw_sha256", "val_report_sha256"}
            or not all(map(_is_sha, pins.values()))
            for pins in models.values()
        )
    ):
        raise PermissionError("Approval must pin the seven named raw and validation artifacts")
    return path, document


def _report_pins(work, model):
    output, blob, report = read_run_report(work, model.family, model.tag)
    val_sha = _receipt(output / "val_report.json", blob)
    expected = {
        "run_tag": model.tag,
        "code_commit": model.commit,
        "arch": "yolo11s",
        "input_wh": [640, 640],
        "mosaic": 1.0,
        "mosaic_off_epochs": 40,
        "subset_complete": demo.COMPLETE,
        "val_images": 691,
    }
    expected.update(
        {"epochs_planned": 100, "epochs_done": 100}
        if model.group == "pooled"
        else {"rounds_planned": 20, "rounds_done": 20, "local_epochs": 5}
    )
    if (
        any(report.get(k) != v for k, v in expected.items())
        or report.get("seed", 0) != model.seed
        or report.get("precision_arg", report.get("precision")) != "amp_bf16"
        or not _is_sha(report.get("pretrained_sha256"))
    ):
        raise PermissionError(f"Unexpected completed training identity for {model.key}")
    weights = report["checkpoints"]["raw"]
    if (
        weights.get("path"),
        weights.get("arch_yaml"),
        weights.get("nc"),
        weights.get("input_wh"),
        weights.get("aihub_ids_in_output_order"),
    ) != (
        RAW_NAME,
        "yolo11s.yaml",
        len(demo.CLASSES),
        [640, 640],
        list(demo.CLASSES),
    ) or not _is_sha(weights.get("sha256")):
        raise PermissionError(f"Unexpected last raw identity for {model.key}")
    return (
        output / RAW_NAME,
        {"raw_sha256": weights["sha256"], "val_report_sha256": val_sha},
        report["pretrained_sha256"],
    )


def draft(work, commit):
    """Read completed val reports; the output deliberately has no authority."""
    return _approval_scope(commit) | {
        "authorization": "DRAFT",
        "approved_by": "",
        "approved_at": "",
        "ref": "",
        "models": {model.key: _report_pins(work, model)[1] for model in MODELS},
    }


def _load_frozen_models(work, approval, network):
    paths, scope, states = {}, {}, {}
    pretrained = set()
    for model in MODELS:
        key = model.key
        path, pins, init = _report_pins(work, model)
        if pins != approval["models"][key]:
            raise PermissionError(f"Validation receipt differs from N31 approval for {key}")
        data = _read_local_artifact(path)
        if _receipt(path, data) != pins["raw_sha256"]:
            raise PermissionError(f"Raw checkpoint differs from N31 approval for {key}")
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        network.load_state_dict(state, strict=True)
        scope[key] = {
            "checkpoint_sha256": pins["raw_sha256"],
            "model_state_sha256": model_state_sha256(state),
        }
        paths[key], states[key] = path, state
        pretrained.add(init)
    if len(pretrained) != 1 or len({p["model_state_sha256"] for p in scope.values()}) != len(
        MODELS
    ):
        raise PermissionError(
            "The seven models must be distinct and start from the same weight pin"
        )
    return paths, states, scope


def _validate_operating(cfg):
    actual = {
        "weights": "raw",
        "conf": cfg.eval.conf_deploy,
        "match_iou": cfg.eval.match_iou,
        "nms_iou": cfg.eval.nms_iou,
        "class_aware": type(PostCfg.eval_mode(cfg.eval)) is PostCfg,
    }
    if actual != OPERATING:
        raise PermissionError("Live scorer operating point differs from N31 approval")


def _check_source_rows(listed, rows):
    groups = Counter((row["split"], row["bucket"]) for row in rows)
    if (
        listed.get("subset_images.csv") != TABLE_SHA
        or set(groups) != {*(("test", s) for s in SILOS), ("holdout", "holdout")}
        or {split: sum(n for (kind, _), n in groups.items() if kind == split) for split in EXPECTED}
        != EXPECTED
        or len({row["image_key"] for row in rows}) != sum(EXPECTED.values())
        or any(str(row["task_det"]) != "1" or row.get("quarantine") for row in rows)
    ):
        raise PermissionError("Sealed test/holdout index differs from N31 approval")


def _frozen_cases(work, scratch, cfg, approval):
    root = _stage_splits(
        work,
        scratch,
        demo.SUBSET,
        approval,
        demo.COMPLETE,
        tuple(EXPECTED),
        verify_rows=_check_source_rows,
    )
    index = load_index(root, cfg.data.scheme, demo.CLASSES)
    test = select(index, "test", SILOS, allow_eval_assets=True)
    holdout = select(index, "holdout", SILOS, allow_eval_assets=True)
    if (
        (len(test), len(holdout)) != tuple(EXPECTED.values())
        or any(row.split != "holdout" for row in holdout)
        or {row.bucket for row in test} != set(SILOS)
    ):
        raise PermissionError("Scoring census differs from N31 approval")
    return root, test, holdout


def _metrics(items, predictions, cfg):
    boxes = box_level(items, predictions, OPERATING["conf"], OPERATING["match_iou"])
    photos = photo_level(items, predictions, OPERATING["conf"], tuple(range(len(demo.CLASSES))))
    ap = coco_map(items, predictions, len(demo.CLASSES), cfg.eval.max_det_eval)
    tp, fp, fn = (boxes[k] for k in ("tp", "fp", "fn"))
    total = 2 * tp + fp + fn
    return {
        "images": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": boxes["recall"],
        "precision": boxes["precision"],
        "f1": 2 * tp / total if total else None,
        **ap,
        "photo_matches": photos["counts"].get("match", 0),
        "photo_match_rate": photos["action_match_rate"],
        "normal_photos": photos["counts"].get("normal_photos", 0),
        "normal_alarms": photos["counts"].get("normal_alarm", 0),
        "normal_alarm_rate": photos["normal_photo_alarm_rate"],
        "photo_counts": photos["counts"],
    }


def _score_cohorts(test, holdout, predictions, cfg, local_silo=None):
    cohorts = {
        "test": test,
        "holdout": holdout,
        **{s: [it for it in test if it.bucket == s] for s in SILOS},
        "combined_supplement": test + holdout,
    }
    if local_silo is not None:
        cohorts["own_test"] = cohorts[local_silo]
        cohorts["other_test"] = [it for it in test if it.bucket != local_silo]
    return {
        name: _metrics(items, {item.image_key: predictions[item.image_key] for item in items}, cfg)
        for name, items in cohorts.items()
    }


def _csv(scores):
    buffer = io.StringIO(newline="")
    table = csv.DictWriter(
        buffer, ["group", "model", "seed", "cohort", "stat", "defined", *METRICS]
    )
    table.writeheader()
    for model in MODELS:
        for cohort, metrics in scores[model.key].items():
            table.writerow(
                {
                    "group": model.group,
                    "model": model.tag,
                    "seed": model.seed,
                    "cohort": cohort,
                    "stat": "score",
                    "defined": 1,
                    **{key: metrics[key] for key in METRICS},
                }
            )
    federated = [scores[model.key] for model in MODELS if model.group == "fedavg"]
    for cohort in federated[0]:
        by_metric = {key: [run[cohort][key] for run in federated] for key in METRICS}
        for label, reduce in (("mean", mean), ("min", min), ("max", max)):
            summary = {
                key: reduce(values) if None not in values else None
                for key, values in by_metric.items()
            }
            table.writerow(
                {
                    "group": "fedavg",
                    "model": "g/gseed1/gseed2",
                    "cohort": cohort,
                    "stat": label,
                    "defined": len(federated),
                    **summary,
                }
            )
    return buffer.getvalue().encode()


def _output_dir(work):
    directory = work / FOLDER
    if any(p.is_symlink() for p in (directory, directory.parent)):
        raise PermissionError("N31 result path must not be a symbolic link")
    for child in (
        "started.json",
        "access.jsonl",
        "claims",
        "scores",
        "summary.csv",
        "COMPLETE.json",
        "COMPLETE.json.complete.json",
    ):
        if (directory / child).is_symlink():
            raise PermissionError(f"N31 result entry must not be a symbolic link: {child}")
    return directory


def _create_marker(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as file:
            file.write(pretty_json_bytes(value))
            file.flush()
            os.fsync(file.fileno())
    except FileExistsError as exc:
        raise DuplicateFinalEval(f"N31 marker already exists: {path.name}") from exc


def _read_started(directory):
    path = directory / "started.json"
    try:
        blob = _read_local_artifact(path)
    except FileNotFoundError:
        return None, None
    return json.loads(blob), sha256_bytes(blob)


def _claim_marker(directory, claim, digest):
    attempt = 2 if "reopened_from" in claim else 1
    _create_marker(
        directory / "claims" / f"{claim['model_id']}.{attempt}.json",
        {"claim_sha256": digest, "model_id": claim["model_id"], "attempt": attempt},
    )


@dataclass
class Access:
    claims: dict
    completed: dict
    tail: str | None
    last_score: str | None
    resumes: int

    @property
    def pending(self):
        return {key: hashes[-1] for key, hashes in self.claims.items() if key not in self.completed}


def _access(directory, pins):
    claims, completed = defaultdict(list), {}
    names, last_score, resumes = set(), None, 0
    rows = read_ledger(directory / "access.jsonl")
    for row, digest in rows:
        event = row.get("event")
        if event == "resume":
            if not _is_sha(row.get("approval_sha256")) or row.get("reason") not in RESUME_REASONS:
                raise PermissionError("Invalid N31 resume event")
            resumes += 1
            continue
        key = row.get("model_id")
        if key not in pins or key in completed:
            raise PermissionError("N31 ledger names an unapproved or completed model")
        previous = claims[key]
        if event == "complete":
            if (
                not previous
                or row.get("claim_sha256") != previous[-1]
                or not _is_sha(row.get("result_sha256"))
            ):
                raise PermissionError("N31 completion differs from its claim")
            completed[key] = row["result_sha256"]
            last_score = digest
            continue
        if (
            event != "claim"
            or len(previous) >= 2
            or row.get("reopened_from") != (previous[-1] if previous else None)
            or any(row.get(k) != v for k, v in pins[key].items())
        ):
            raise PermissionError("N31 claim differs from the frozen model")
        path = directory / "claims" / f"{key}.{len(previous) + 1}.json"
        if json.loads(_read_local_artifact(path)) != {
            "claim_sha256": digest,
            "model_id": key,
            "attempt": len(previous) + 1,
        }:
            raise PermissionError("N31 claim marker differs from the ledger")
        names.add(path.name)
        previous.append(digest)
    if {p.name for p in (directory / "claims").glob("*.json")} != names:
        raise PermissionError("N31 claim marker is missing from the ledger")
    result_dir = directory / "scores"
    paths = {p.stem for p in result_dir.glob("*.json") if not p.name.endswith(".complete.json")}
    if not set(completed) <= paths <= set(claims):
        raise PermissionError("N31 score files differ from the ledger claims")
    return Access(dict(claims), completed, rows[-1][1] if rows else None, last_score, resumes)


def _resume_scope(started_sha, access):
    return {
        "schema": SCHEMA + "/resume",
        "started_sha256": started_sha,
        "ledger_tail_sha256": access.tail,
        "claims": access.pending,
        "resume_number": access.resumes + 1,
    }


def resume_draft(work, commit, approval_sha):
    _read_approval(work, commit, approval_sha)
    output = _output_dir(work)
    started, started_sha = _read_started(output)
    if not started or started["identities"]["approval_sha256"] != approval_sha:
        raise PermissionError("N31 start marker and base approval are required")
    if (output / "COMPLETE.json.complete.json").exists():
        raise DuplicateFinalEval("N31 already has a completed score")
    scope = _resume_scope(started_sha, _access(output, started["models"]))
    return scope | {
        "authorization": "DRAFT",
        "approved_by": "",
        "approved_at": "",
        "ref": "",
        "reason": "",
    }


def _read_resume(work, started_sha, state, digest, scores):
    scope = _resume_scope(started_sha, state)
    name = f"{BASE}_resume_{scope['resume_number']}.json"
    if not digest:
        raise DuplicateFinalEval(f"Started N31 evaluation requires a reviewed {name}")
    approval = _pinned_json(work / "approvals" / name, digest)
    _authority(approval)
    if approval.get("reason") not in RESUME_REASONS or any(
        canonical_json(approval.get(k)) != canonical_json(v) for k, v in scope.items()
    ):
        raise PermissionError("N31 resume differs from reviewed start, ledger, claims or reason")
    for key in state.pending:
        if len(state.claims[key]) == 2 and not (scores / f"{key}.json").is_file():
            raise DuplicateFinalEval(
                "The interrupted model already used its one infrastructure retry"
            )
    return approval["reason"]


def _record_resume(ledger, expected_tail, digest, reason):
    def unchanged(rows):
        if (rows[-1][1] if rows else None) != expected_tail:
            raise DuplicateFinalEval("N31 ledger advanced after resume approval")

    append_access_row(
        ledger,
        {"event": "resume", "time_utc": now_utc(), "approval_sha256": digest, "reason": reason},
        check=unchanged,
    )


def _completed_score(directory, key, identities, pins, digest):
    path = directory / f"{key}.json"
    blob = _read_local_artifact(path)
    if _receipt(path, blob) != digest:
        raise PermissionError("N31 completed result differs from its ledger digest")
    result = json.loads(blob)
    if (
        result.get("model_id") != key
        or result.get("identities") != identities
        or any(result.get(k) != v for k, v in pins.items())
    ):
        raise PermissionError("N31 completed result differs from its frozen model")
    return result["metrics"]


def run(work, vm, code, commit, approval_sha, *, resume_sha=None):
    approved_path, approval = _read_approval(work, commit, approval_sha)
    local_cache_dir(vm, True)
    vm.mkdir(parents=True, exist_ok=True)
    with (vm / ".n31_eval.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DuplicateFinalEval("N31 evaluation is still running in this VM") from exc
        return _run_locked(
            work, vm, code, commit, approval_sha, approved_path, approval, resume_sha
        )


def _run_locked(work, vm, code, commit, approval_sha, approved_path, approval, resume_sha):
    output = _output_dir(work)
    scores_dir, ledger = output / "scores", output / "access.jsonl"
    if (output / "COMPLETE.json.complete.json").exists():
        raise DuplicateFinalEval("N31 already has a completed score")
    started, started_sha = _read_started(output)
    if started is None:
        if resume_sha or (output.exists() and any(output.iterdir())):
            raise PermissionError("N31 artifacts or resume exist without a start marker")
    elif not resume_sha:
        raise DuplicateFinalEval("N31 was already started and requires a reviewed resume SHA")
    cfg = load_config(
        [code / path for path in demo.DEMO_CONFIG_FILES],
        ["model.arch=yolo11s", "model.imgsz=[640,640]", "data.max_normal_fraction=1.0"],
    )
    _validate_operating(cfg)
    device, gpu, _ = _require_gpu()
    network = build_model("yolo11s", len(demo.CLASSES), cfg.loss, total_epochs=100)
    paths, states, pins = _load_frozen_models(work, approval, network)
    identities = _approval_scope(commit) | {"approval_sha256": approval_sha}
    scope = {"identities": identities, "models": pins}
    if started is None:
        _create_marker(output / "started.json", scope)
        state = Access({}, {}, None, None, 0)
    else:
        if started != scope:
            raise PermissionError("N31 was opened under a different approval or model identity")
        state = _access(output, pins)
        reason = _read_resume(work, started_sha, state, resume_sha, scores_dir)
        _record_resume(ledger, state.tail, resume_sha, reason)

    print(f"N31_STARTED {commit} {gpu}", flush=True)
    network.to(device)
    with (
        TemporaryDirectory(dir=vm, prefix="n31-test-") as scratch,
        validation_runtime(cfg),
        torch.inference_mode(),
    ):
        frozen = None
        scored = {}
        for model in MODELS:
            key = model.key
            if key in state.completed:
                scored[key] = _completed_score(
                    scores_dir, key, identities, pins[key], state.completed[key]
                )
                continue

            def infer(weights, model=model):
                nonlocal frozen
                if frozen is None:
                    frozen = _frozen_cases(work, Path(scratch), cfg, approved_path)
                root, test, holdout = frozen
                network.load_state_dict(weights, strict=True)
                (predictions,) = predict(
                    network,
                    test + holdout,
                    root=root,
                    imgsz=tuple(cfg.model.imgsz),
                    posts=[PostCfg.eval_mode(cfg.eval)],
                    device=device,
                    batch_size=cfg.budget.batch_size,
                )
                silo = model.tag.removeprefix("local_") if model.group == "local" else None
                return _score_cohorts(test, holdout, predictions, cfg, silo)

            publication = _score_once(
                ledger,
                scores_dir,
                scope,
                key,
                paths[key],
                states[key],
                identities,
                infer,
                resume_claim=state.pending.get(key),
                on_claim=lambda claim, digest: _claim_marker(output, claim, digest),
                allow_holdout=True,
            )
            scored[key] = _completed_score(
                scores_dir, key, identities, pins[key], publication.sha256
            )
            print(f"N31_MODEL_DONE {key} {publication.sha256}", flush=True)

    finished = _access(output, pins)
    if finished.completed.keys() != pins.keys():
        raise PermissionError("N31 must complete all seven approved scores")
    csv_pub = publish_bytes(_csv(scored), output, "summary.csv", exclusive=True)
    result = {
        "schema": SCHEMA,
        "label": NOTE,
        "identities": identities,
        "scores": finished.completed,
        "last_score_entry_sha256": finished.last_score,
        "summary_csv_sha256": csv_pub.sha256,
        "comparison_note": "val FP 흔들림 기준 21건. 21건 미만 차이는 ‘차이 없음’.",
    }
    return publish_bytes(pretty_json_bytes(result), output, "COMPLETE.json", exclusive=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("draft", "run", "resume-draft"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--vm", type=Path)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--resume-sha256")
    args = parser.parse_args(argv)
    try:
        if args.action == "draft":
            print(pretty_json_bytes(draft(args.work, args.commit)).decode(), end="")
        elif args.action == "resume-draft":
            print(
                pretty_json_bytes(
                    resume_draft(args.work, args.commit, args.approval_sha256)
                ).decode(),
                end="",
            )
        else:
            if args.vm is None or args.code is None:
                raise ValueError("Run requires --vm and --code")
            completed = run(
                args.work,
                args.vm,
                args.code,
                args.commit,
                args.approval_sha256,
                resume_sha=args.resume_sha256,
            )
            print(f"N31_DONE {completed.sha256}", flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, redact_mount(str(exc), args.work) + "\n")


if __name__ == "__main__":
    main()

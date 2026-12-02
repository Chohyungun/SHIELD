"""Convert a pinned E02v2 stage-end raw checkpoint to phone FP16."""

import argparse
import io
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from export import cli, demo_interim, env, manifest, realdata
from export.e01_common import (
    digest,
    json_bytes,
    new_json,
    sha256_file,
    strict_json,
    verified_published,
)
from export.e01_phone_ref import SELECTION_SHA256

STAGES = {1: 20, 2: 40}
PAIRS = {"export_bridge", "onnx_fp32", "tflite_fp16"}


def require_fields(doc, expected, label):
    if not isinstance(doc, dict):
        raise TypeError(f"{label}: expected an object")
    for key, value in expected.items():
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            raise ValueError(f"{label}: {key} mismatch")


def file_pin(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("expected a SHA-256 pin")
    return value


def pinned_json(path, sha):
    if path.is_symlink():
        raise ValueError("unexpected symbolic link in approval")
    blob = path.read_bytes()
    if digest(blob) != file_pin(sha):
        raise ValueError(f"{path.name}: approval digest mismatch")
    return strict_json(blob)


def attempt_pattern(name):
    p = Path(name)
    return re.compile(
        re.escape(p.stem) + r"(?:\.attempt(?:[2-9]|[1-9][0-9]+))?" + re.escape(p.suffix)
    )


def published(directory, name, sha):
    """A mirror may assign a different attempt number. Only the approved content can win."""
    sha = file_pin(sha)
    if directory.resolve() != directory:
        raise ValueError("unexpected symbolic link in run directory")
    allowed = attempt_pattern(name)
    for path in sorted(directory.glob(f"{Path(name).stem}*{Path(name).suffix}")):
        if not allowed.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        side = path.with_name(path.name + ".sha256")
        marker = path.with_name(path.name + ".complete.json")
        if side.is_symlink() or marker.is_symlink() or not side.is_file() or not marker.is_file():
            continue
        if side.read_bytes().split() != [sha.encode(), path.name.encode()]:
            continue
        try:
            return verified_published(path, sha)
        except ValueError:
            continue
    raise ValueError(f"no sealed {name} with the approved SHA-256")


def published_json(directory, name, sha):
    return strict_json(published(directory, name, sha))


def verified_config(runs, request, arch, size, schedule):
    from training.config import TrainConfig, config_sha256

    seed, arm = request["seed"], request["arm"]
    scope = schedule.get("mosaic_off_scope", "run")
    cfg_doc = published_json(runs, "config.json", request["config_file_sha256"])
    cfg = TrainConfig.model_validate(cfg_doc["config"])
    cfg_sha = config_sha256(cfg)
    if (
        cfg_doc["config_sha256"] != cfg_sha
        or cfg.seed != seed
        or cfg.arm != arm.split("-")[0]
        or (cfg.arm == "local" and cfg.local_silo != arm.split("-")[1])
        or cfg.experiment != "E02"
        or (cfg.model.arch, cfg.model.imgsz, cfg.model.nc, cfg.data.det_classes)
        != (arch, (size, size), 2, (302, 303))
        or cfg.eval.report_checkpoint != "last"
        or (cfg.budget.rounds, cfg.budget.local_epochs) != (40, 5)
        or cfg.e02_augment is None
        or (
            cfg.e02_augment.mosaic,
            cfg.e02_augment.mosaic_off_epochs,
            cfg.e02_augment.mosaic_off_scope,
        )
        != (schedule["mosaic"], schedule["mosaic_off_epochs"], scope)
    ):
        raise ValueError("config differs from the approved model, schedule or run")
    return cfg, cfg_sha


def verified_model(payload, state_sha, cfg):
    import torch
    from training.checkpoint import model_state_sha256
    from training.model import build_model

    state = payload.get("model_state")
    if (
        not isinstance(state, dict)
        or not state
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    ):
        raise ValueError("missing raw tensor state")
    if model_state_sha256(state) != state_sha:
        raise ValueError("raw state digest mismatch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        model = build_model(
            cfg.model.arch, cfg.model.nc, cfg.loss, cfg.budget.rounds * cfg.budget.local_epochs
        )
    demo_interim.load_state(model, state)
    loaded = model.state_dict()
    if model_state_sha256({k: loaded[k] for k in state}) != state_sha:
        raise ValueError("loaded raw state digest mismatch")
    return model.eval()


def load_raw(work, request, request_sha):
    import torch
    from training.checkpoint import CKPT_SCHEMA, METRICS_SCHEMA, RESULT_SCHEMA
    from training.e02v2_benchmark import approved_candidates
    from training.e02v2_policy import policy_identity
    from training.e02v2_rounds import ARMS

    arm, seed, phase = (request[k] for k in ("arm", "seed", "phase"))
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError("unknown comparison arm")
    if (
        type(seed) is not int
        or seed not in (0, 1, 2)
        or type(phase) is not int
        or phase not in STAGES
    ):
        raise ValueError("invalid seed or phase")
    number = STAGES[phase]
    require_fields(request, {"round": number, "representative_weights": "raw"}, "export request")
    run = f"e02v2-{arm}-seed{seed}"
    runs = work / "e02v2" / "runs" / run
    ckpts = work / "e02v2" / "checkpoints" / run
    approval = work / "approvals" / "e02v2_train_go_20261129.json"
    if approval.parent != approval.parent.resolve():
        raise ValueError("unexpected training approval path")
    plan = pinned_json(approval, request["train_approval_sha256"])
    require_fields(
        plan,
        {"campaign": "e02v2-20261129", "phase": "train", "representative_weights": "raw"},
        "training approval",
    )
    candidate = plan["candidate"]
    candidates = approved_candidates(plan)
    if candidate not in candidates or plan["policy"] not in ("whole", "tiles"):
        raise ValueError("unsupported approved candidate or inference policy")
    arch, size = candidates[candidate]
    policy = policy_identity(plan)
    schedule = policy["training_policy"]
    scope = schedule.get("mosaic_off_scope", "run")
    cfg, cfg_sha = verified_config(runs, request, arch, size, schedule)

    identity = {"run_id": run, "round": number, "epochs_done": number * 5}
    metric = published_json(runs, f"metrics_round_{number:04d}.json", request["metrics_sha256"])
    require_fields(metric, {"schema": METRICS_SCHEMA, **identity}, "round metrics")
    extra = {"phase": phase, "representative_weights": "raw"}
    require_fields(metric["extra"], extra, "round metrics")
    ck_name = f"round_{number:04d}.pt"
    ck_sha = file_pin(request["checkpoint_sha256"])
    ck = metric["checkpoint"]
    if not attempt_pattern(ck_name).fullmatch(ck["name"]) or ck["sha256"] != ck_sha:
        raise ValueError("round metrics do not pin this checkpoint")
    inputs = {
        **policy,
        "candidate": candidate,
        "arm": arm,
        "code_commit": plan["code_commit"],
        "subset_complete": plan["subset_complete"],
        "precision": plan["precision"],
        "policy": plan["policy"],
        "noise_profile_sha256": file_pin(plan["noise_profile_sha256"]),
    }
    # B can inherit seed 0's initialization from the approved pilot.
    seed_pins = plan.get("init_state_sha256_by_seed", {})
    if seed or str(seed) in seed_pins:
        inputs["init_state_sha256"] = file_pin(seed_pins.get(str(seed)))
    if phase == 2:
        result = published_json(runs, "result.json", request["result_sha256"])
        require_fields(
            result,
            {
                "schema": RESULT_SCHEMA,
                "status": "complete",
                "arm": arm,
                "arch": arch,
                "seed": seed,
                "run_id": run,
            },
            "final result",
        )
        require_fields(result["inputs"], inputs, "final inputs")
        require_fields(
            result["selection"],
            {"round": number, "checkpoint": ck, "representative_weights": "raw"},
            "final selection",
        )
    elif "result_sha256" in request:
        raise ValueError("the stage-one target is pinned by its round metrics")

    verified = published(ckpts, ck_name, ck_sha)
    payload = torch.load(io.BytesIO(verified), map_location="cpu", weights_only=True)
    require_fields(
        payload, {"schema": CKPT_SCHEMA, **identity, "config_sha256": cfg_sha}, "checkpoint"
    )
    require_fields(payload["inputs"], inputs, "checkpoint inputs")
    require_fields(payload["extra"], extra, "checkpoint stage")
    state_sha = file_pin(metric["model_state_sha256"])
    require_fields(payload, {"model_state_sha256": state_sha}, "raw identity")
    model = verified_model(payload, state_sha, cfg)
    source = {
        **identity,
        **policy,
        "kind": "e02v2_raw",
        "arm": arm,
        "seed": seed,
        "phase": phase,
        "candidate": candidate,
        "arch": arch,
        "input_wh": [size, size],
        "mosaic_off_scope": scope,
        "class_map_version": manifest.E02_PHONE_CLASS_MAP,
        "weight_key": "model_state",
        "inference_policy": plan["policy"],
        "reference_view": "whole",
        "request_sha256": request_sha,
        # Keep the recorded publication name stable across mirrors of the same bytes.
        "checkpoint_file": ck["name"],
        "training_code_commit": plan["code_commit"],
        "class_map_sha256": manifest.load_class_map(manifest.E02_PHONE_CLASS_MAP)["sha256"],
        "checkpoint_sha256": ck_sha,
        "model_state_sha256": state_sha,
        "config_sha256": cfg_sha,
        "config_file_sha256": request["config_file_sha256"],
        "train_approval_sha256": request["train_approval_sha256"],
        "metrics_sha256": request["metrics_sha256"],
    }
    if phase == 2:
        source["result_sha256"] = request["result_sha256"]
    return model, source


def check_output(out, source):
    if out.is_symlink() or not out.is_dir():
        raise ValueError("expected a completed export directory")
    blob = (out / "export_manifest.json").read_bytes()
    require_fields(
        strict_json((out / "COMPLETE.json").read_bytes()),
        {"manifest_sha256": digest(blob)},
        "completed export",
    )
    doc = strict_json(blob)
    stem = f"{source['arch']}_{source['input_wh'][0]}"
    side_path = out / "embed" / (stem + "_fp16.json")
    artifact = side_path.with_suffix(".tflite")
    require_fields(
        doc,
        {
            "source": source,
            "sidecar": side_path.name,
            "reference_images": 50,
            "sidecar_sha256": sha256_file(side_path),
            "onnx_sha256": sha256_file(out / (stem + ".onnx")),
            "comparison_sha256": sha256_file(out / "comparisons.json"),
            "reference_sha256": sha256_file(out / "reference_fp16.json"),
        },
        "output",
    )
    side = manifest.verify_sidecar(artifact, side_path)
    require_fields(
        side,
        {
            "model_id": doc["model_id"],
            "artifact_file": artifact.name,
            "class_map_version": source["class_map_version"],
            "class_map_sha256": source["class_map_sha256"],
            "model_version": f"{source['run_id']}-r{source['round']}-raw",
            "precision": "fp16",
            "artifact_sha256": doc["model_sha256"],
        },
        "embedded model",
    )
    width, height = source["input_wh"]
    require_fields(side["input"], {"w": width, "h": height}, "embedded dimensions")
    reports = strict_json((out / "comparisons.json").read_bytes())
    if set(reports) != PAIRS or not all(row["verdict"]["pass"] is True for row in reports.values()):
        raise ValueError("numeric comparison failed")
    reference = strict_json((out / "reference_fp16.json").read_bytes())
    require_fields(
        reference,
        {
            "model_sha256": doc["model_sha256"],
            "selection_sha256": SELECTION_SHA256,
            "confidence": 0.25,
        },
        "val50 reference",
    )
    if len(reference["images"]) != 50:
        raise ValueError("incomplete val50 reference")
    return doc


def convert(args):
    env.apply_offline_env()
    approval = realdata.load_approval(args.approval)
    work = realdata.require_approved(args.work, approval)
    ref = realdata.require_approved(args.reference, approval)
    request = pinned_json(args.request, args.request_sha256)
    model, source = load_raw(work, request, args.request_sha256)
    out = args.out
    if out.exists() or out.is_symlink():
        return check_output(out, source)
    cfg = cli.load_config(demo_interim.CONFIG)
    cfg["imgsz"] = source["input_wh"]
    cfg["model"]["model_version"] = f"{source['run_id']}-r{source['round']}-raw"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e02v2-raw-", dir=out.parent) as tmp:
        stage = Path(tmp) / "conversion"
        demo_interim.export_loaded(model, source, cfg, source["arch"], stage, reference=ref)
        path = stage / "export_manifest.json"
        doc = strict_json(path.read_bytes())
        doc["sidecar_sha256"] = sha256_file(stage / "embed" / doc["sidecar"])
        doc["onnx_sha256"] = sha256_file(stage / f"{source['arch']}_{cfg['imgsz'][0]}.onnx")
        path.write_bytes(json_bytes(doc))
        new_json(stage / "COMPLETE.json", {"manifest_sha256": sha256_file(path)})
        check_output(stage, source)
        try:
            stage.rename(out)
        except OSError:
            if not out.exists():
                raise
            return check_output(out, source)
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", required=True, type=Path, help="approved root containing approvals/ and e02v2/"
    )
    parser.add_argument(
        "--request", required=True, type=Path, help="pinned stage-end request JSON"
    )
    parser.add_argument(
        "--request-sha256", required=True, help="expected request digest"
    )
    parser.add_argument(
        "--approval", required=True, type=Path, help="local approved_roots configuration"
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="sealed phone-ref-e01-20261127b val50 publication",
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="dedicated output directory for this request"
    )
    args = parser.parse_args(argv)
    print(convert(args)["model_sha256"])


if __name__ == "__main__":
    main()

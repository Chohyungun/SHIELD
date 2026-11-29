"""Colab CPU E01 job. 고정 두 모델, 4시간, 결과 파일 프로토콜, 새 폴더 게시."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys
import time
from pathlib import Path

from export.e01_common import (
    check_deadline,
    new_bytes,
    new_json,
    sha256_file,
    strict_json,
    token,
    verified_published,
)
from export.e01_process import read_result, run_stage, write_result
from export.e01_publish import publication_path
from export.e01_training import TRAINING_COMMIT

BUDGET_S = 4 * 60 * 60
PARAMS = {"schema", "job_id", "drive_work", "vm_root", "training_root", "export_root",
          "training_tar_sha256", "export_tar_sha256", "export_commit", "approval_file",
          "approval_sha256", "subset_id", "subset_complete_sha256", "started_monotonic", "device"}


def parameters(path: Path) -> dict:
    import re

    p = strict_json(path.read_bytes())
    if (not isinstance(p, dict) or set(p) != PARAMS or p["schema"] != "nova508.e01.job/v1"
            or p["device"] != "cpu" or p["subset_id"] != "e01-frozen-subset"):
        raise ValueError("invalid/frozen E01 parameters")
    token(p["job_id"])
    if not re.fullmatch(r"[0-9a-f]{40}", p["export_commit"]):
        raise ValueError("export commit must be full SHA")
    for name in ("training_tar_sha256", "export_tar_sha256", "approval_sha256",
                 "subset_complete_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", p[name]):
            raise ValueError(f"invalid {name}")
    for name in ("drive_work", "vm_root", "training_root", "export_root", "approval_file"):
        if not isinstance(p[name], str) or not Path(p[name]).is_absolute():
            raise ValueError(f"absolute local runtime path required: {name}")
    vm, drive = Path(p["vm_root"]).resolve(), Path(p["drive_work"]).resolve()
    code, training = Path(p["export_root"]).resolve(), Path(p["training_root"]).resolve()
    if (vm.is_relative_to(drive) or drive.is_relative_to(vm)
            or code == vm or training == vm
            or not code.is_relative_to(vm) or not training.is_relative_to(vm)
            or code.is_relative_to(training) or training.is_relative_to(code)
            or not Path(p["approval_file"]).resolve().is_relative_to(drive)):
        raise ValueError("VM/code/Drive/approval path separation required")
    if not isinstance(p["started_monotonic"], (int, float)) or not (
            0 < p["started_monotonic"] <= time.monotonic()):
        raise ValueError("invalid job start time")
    check_deadline(p["started_monotonic"] + BUDGET_S)
    publication_path(Path(p["drive_work"]), p["job_id"])
    return p


def verify_environment() -> dict:
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Colab environment must use Python 3.13")
    pins = Path(__file__).parent / "colab/requirements-e01.txt"
    versions = {}
    for line in pins.read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            actual = importlib.metadata.version(name)
            public, separator, local = actual.partition("+")
            cpu_build = name in {"torch", "torchvision"} and local == "cpu"
            if public != expected or (separator and not cpu_build):
                raise ValueError(f"package mismatch: {name} {actual} != {expected}")
            versions[name] = actual
    return {"python": platform.python_version(), "packages": versions,
            "device": "cpu", "requirements_sha256": sha256_file(pins)}


def compute(p: dict) -> dict:
    from export.e01_bundle import verify_export_dir
    from export.e01_checkpoint import TARGETS, load_checkpoint, load_config
    from export.e01_training import activate

    job, work = Path(p["vm_root"]), Path(p["drive_work"])
    deadline = p["started_monotonic"] + BUDGET_S
    verify_export_dir(Path(p["export_root"]), p["export_commit"])
    for name, commit in (("export", p["export_commit"]), ("training", TRAINING_COMMIT)):
        receipt = strict_json((Path(p[f"{name}_root"]) / ".e01_bundle.json").read_bytes())
        if receipt.get("commit") != commit or receipt.get("tar_sha256") != p[f"{name}_tar_sha256"]:
            raise ValueError("code tar extraction receipt mismatch")
    activate(Path(p["training_root"]))
    environment = verify_environment()
    import torch
    import yaml
    from training.paths import load_approval

    from export import realdata
    from export.e01_convert import convert_model
    from export.e01_data import prepare, verify_source_identity

    torch.set_num_threads(1)
    approval_path = Path(p["approval_file"])
    if sha256_file(approval_path) != p["approval_sha256"]:
        raise ValueError("approval file SHA mismatch")
    approval = load_approval(approval_path)
    if (approval.subset_id != p["subset_id"]
            or approval.complete_sha256 != p["subset_complete_sha256"]):
        raise ValueError("approval subset/COMPLETE mismatch")
    source = work / "subsets" / p["subset_id"]
    if (source / "COMPLETE").read_text().strip() != p["subset_complete_sha256"]:
        raise ValueError("subset COMPLETE changed")
    configs = []
    for target in TARGETS:
        check_deadline(deadline)
        for path, expected in ((work / "checkpoints" / target.run_id / target.filename,
                                target.file_sha256),
                               (work / "runs" / target.run_id / "config.json", None)):
            data = verified_published(path, expected)
            dest = job / "checkpoints" / target.run_id / path.name
            new_bytes(dest, data)
            for suffix in (".sha256", ".complete.json"):
                new_bytes(dest.with_name(dest.name + suffix),
                          path.with_name(path.name + suffix).read_bytes())
        cfg, _ = load_config(job / "checkpoints" / target.run_id / "config.json", target)
        configs.append(cfg)
    if configs[0].data != configs[1].data:
        raise ValueError("two targets have different candidate data rules")
    prepared = prepare(source, job / "data", configs[0], approval_path, deadline=deadline)
    verify_launch_probe(p)
    local_approval = {"approved_roots": [str(job / "data"), str(job / "checkpoints")],
                      "approval": f"E01-approved-subset; sha256={p['approval_sha256']}"}
    cfg_path = Path(p["export_root"]) / "configs/local/realdata.yaml"
    new_bytes(cfg_path, yaml.safe_dump(local_approval).encode())
    checked_approval = realdata.load_approval(cfg_path)
    code = {"training_commit": TRAINING_COMMIT, "training_tar_sha256": p["training_tar_sha256"],
            "export_commit": p["export_commit"], "export_tar_sha256": p["export_tar_sha256"]}
    new_json(job / "environment.json", environment)
    decisions, exports = {}, {}
    for target in TARGETS:
        check_deadline(deadline)
        root = job / "checkpoints" / target.run_id
        realdata.require_approved(root, checked_approval)
        model, cfg, provenance = load_checkpoint(root / target.filename, root / "config.json", target)
        verify_source_identity(prepared.identity, provenance["inputs"])
        decisions[target.run_id] = convert_model(
            model, cfg, provenance, prepared, job / "outputs" / target.run_id,
            checked_approval, code, deadline=deadline)
        exports[target.run_id] = sha256_file(
            job / "outputs" / target.run_id / "export_manifest.json")
        del model
    return {"code": code, "decisions": decisions, "data": prepared.summary,
            "environment_sha256": sha256_file(job / "environment.json"), "exports": exports}


def validate_computation(p: dict, computed: dict) -> None:
    from export.e01_checkpoint import TARGETS

    job = Path(p["vm_root"])
    if set(computed) != {"code", "decisions", "data", "environment_sha256", "exports"}:
        raise ValueError("computation payload schema mismatch")
    code = {"training_commit": TRAINING_COMMIT, "training_tar_sha256": p["training_tar_sha256"],
            "export_commit": p["export_commit"], "export_tar_sha256": p["export_tar_sha256"]}
    ids = {t.run_id for t in TARGETS}
    if (computed["code"] != code or set(computed["decisions"]) != ids
            or set(computed["exports"]) != ids):
        raise ValueError("both frozen targets and code identities must match")
    if (sha256_file(job / "data/selection_private.json")
            != computed["data"]["selection_sha256"]
            or sha256_file(job / "environment.json") != computed["environment_sha256"]):
        raise ValueError("private selection/environment changed after conversion")
    for t in TARGETS:
        path = job / "outputs" / t.run_id / "export_manifest.json"
        if sha256_file(path) != computed["exports"][t.run_id]:
            raise ValueError("export manifest changed after conversion")
        doc = strict_json(path.read_bytes())
        if (doc.get("schema") != "nova508.e01.export/v1" or doc.get("code") != code
                or doc["source"]["run_id"] != t.run_id
                or doc["source"]["checkpoint_sha256"] != t.file_sha256
                or doc["source"]["model_state_sha256"] != t.state_sha256
                or doc["val"]["decision"] != computed["decisions"][t.run_id]):
            raise ValueError("export target/decision identity mismatch")


def publish_job(p: dict) -> dict:
    from export.e01_checkpoint import TARGETS
    from export.e01_publish import publish

    job = Path(p["vm_root"])
    computed = read_result(job / "results/compute.json", 0, p["job_id"], "compute")
    validate_computation(p, computed)
    sources = {}
    for target in TARGETS:
        root = job / "outputs" / target.run_id
        # 원 산출물 manifest를 다시 확인하고 선언된 파일만 게시한다.
        from argparse import Namespace

        from export.cli import verify

        if verify(Namespace(dir=root)) != 0:
            raise ValueError("artifact changed before publication")
        doc = strict_json((root / "export_manifest.json").read_bytes())
        names = {"export_manifest.json", "comparisons.json", "val_report.json", doc["onnx"]["file"]}
        for a in doc["artifacts"]:
            names.update((a["file"], a["sidecar"]))
        if sha256_file(root / "val_report.json") != doc["val"]["sha256"]:
            raise ValueError("val report changed")
        for name in names:
            sources[f"{target.run_id}/{name}"] = root / name
    sources.update({"private/selection_private.json": job / "data/selection_private.json",
                    "private/environment.json": job / "environment.json",
                    "private/compute.json": job / "results/compute.json",
                    "private/compute.stdout.log": job / "logs/compute.stdout.log",
                    "private/compute.stderr.log": job / "logs/compute.stderr.log"})
    destination = Path(p["drive_work"]) / "exports/e01" / p["job_id"]
    verify_launch_probe(p)
    return publish(sources, destination, p["job_id"], drive_work=Path(p["drive_work"]),
                   deadline=p["started_monotonic"] + BUDGET_S)


def launch_probe(p: dict) -> None:
    from export.e01_publish import probe_payload, publish_probe

    job = Path(p["vm_root"])
    (job / "logs").mkdir(parents=True, exist_ok=True)
    with (job / "logs/fsprobe.log").open("x") as log:
        try:
            source = job / "fsprobe_payload.json"
            new_json(source, probe_payload(p["job_id"]))
            verified = publish_probe(source, Path(p["drive_work"]), p["job_id"],
                                     deadline=p["started_monotonic"] + BUDGET_S,
                                     log=lambda line: print(line, file=log, flush=True))
            new_json(job / "fsprobe.json", {"schema": "nova508.e01.fsprobe_receipt/v1",
                                           "job_id": p["job_id"], **verified})
            log.write("filesystem probe publication and verification complete\n")
        except BaseException as exc:
            log.write(f"filesystem probe failed: {type(exc).__name__}: {exc}\n")
            raise


def verify_launch_probe(p: dict) -> None:
    from export.e01_publish import verify_probe

    receipt = strict_json((Path(p["vm_root"]) / "fsprobe.json").read_bytes())
    if (set(receipt) != {"schema", "job_id", "marker", "directory_identity"}
            or receipt["schema"] != "nova508.e01.fsprobe_receipt/v1"
            or receipt["job_id"] != p["job_id"]
            or set(receipt["directory_identity"]) != {"device", "inode"}
            or any(type(v) is not int for v in receipt["directory_identity"].values())):
        raise ValueError("invalid launch filesystem probe receipt")
    with (Path(p["vm_root"]) / "logs/fsprobe.log").open("a") as log:
        try:
            verified = verify_probe(Path(p["drive_work"]) / "exports/e01_fsprobe" / p["job_id"],
                                    p["job_id"], deadline=p["started_monotonic"] + BUDGET_S,
                                    expected_identity=receipt["directory_identity"],
                                    log=lambda line: print(line, file=log, flush=True))
            if verified["marker"] != receipt["marker"]:
                raise ValueError("filesystem probe differs from the launch receipt")
        except BaseException as exc:
            log.write(f"filesystem probe recheck failed: {type(exc).__name__}: {exc}\n")
            raise


def launch(params_path: Path, result: Path) -> dict:
    p = parameters(params_path)
    job, code = Path(p["vm_root"]), Path(p["export_root"])
    job.mkdir(parents=True, exist_ok=True)
    new_json(job / "LAUNCH.json", {"job_id": p["job_id"], "parameters_sha256": sha256_file(params_path)})
    launch_probe(p)
    payload = None
    for stage in ("compute", "publish"):
        stage_result = job / "results" / f"{stage}.json"
        command = [sys.executable, "-m", "export.e01_job", stage,
                   "--params", str(params_path.resolve()), "--result-json", str(stage_result)]
        payload = run_stage(command, cwd=code, result=stage_result, logs=job / "logs",
                            job_id=p["job_id"], stage=stage,
                            deadline=p["started_monotonic"] + BUDGET_S)
        if stage == "compute":
            validate_computation(p, payload)
        elif (set(payload) != {"schema", "job_id", "sha256sums_sha256", "files"}
              or payload["schema"] != "nova508.e01.complete/v1"
              or payload["job_id"] != p["job_id"] or not isinstance(payload["files"], int)
              or payload["files"] < 1):
            raise ValueError("publication result schema mismatch")
    write_result(result, p["job_id"], "launch", payload)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("launch", "compute", "publish"))
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--result-json", type=Path, required=True)
    a = ap.parse_args()
    p = parameters(a.params)
    if a.stage == "launch":
        launch(a.params, a.result_json)
    else:
        payload = compute(p) if a.stage == "compute" else publish_job(p)
        write_result(a.result_json, p["job_id"], a.stage, payload)


if __name__ == "__main__":
    main()

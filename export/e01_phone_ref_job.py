"""폰 기준 자료의 CPU Colab 실행·사전 게시 확인·새 폴더 게시 진입점."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from export.e01_common import check_deadline, new_json, sha256_file, strict_json, token
from export.e01_job import BUDGET_S, PARAMS, launch_probe, verify_environment, verify_launch_probe
from export.e01_process import read_result, run_stage, write_result
from export.e01_publish import publication_path, publish, verify
from export.e01_training import TRAINING_COMMIT


def parameters(path: Path) -> dict:
    p = strict_json(path.read_bytes())
    if (not isinstance(p, dict) or set(p) != PARAMS | {"publication_sha256sums_sha256"}
            or p["schema"] != "nova508.e01.phone_ref_job/v1" or p["device"] != "cpu"
            or p["subset_id"] != "e01-frozen-subset"):
        raise ValueError("invalid phone reference parameters")
    token(p["job_id"])
    if not re.fullmatch(r"[0-9a-f]{40}", p["export_commit"]):
        raise ValueError("export commit must be full SHA")
    for key in ("training_tar_sha256", "export_tar_sha256", "approval_sha256",
                "subset_complete_sha256", "publication_sha256sums_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", p[key]):
            raise ValueError(f"invalid {key}")
    for key in ("drive_work", "vm_root", "training_root", "export_root", "approval_file"):
        if not isinstance(p[key], str) or not Path(p[key]).is_absolute():
            raise ValueError(f"absolute runtime path required: {key}")
    vm, drive = Path(p["vm_root"]).resolve(), Path(p["drive_work"]).resolve()
    code, training = Path(p["export_root"]).resolve(), Path(p["training_root"]).resolve()
    approved = Path(p["approval_file"]).resolve()
    if (vm.is_relative_to(drive) or drive.is_relative_to(vm) or code == vm or training == vm
            or not code.is_relative_to(vm) or not training.is_relative_to(vm)
            or code.is_relative_to(training) or training.is_relative_to(code)
            or not approved.is_relative_to(drive / "approvals")):
        raise ValueError("VM/code/Drive/approval path separation required")
    if type(p["started_monotonic"]) not in (int, float) or not (
            0 < p["started_monotonic"] <= time.monotonic()):
        raise ValueError("invalid start time")
    check_deadline(p["started_monotonic"] + BUDGET_S)
    destination = publication_path(drive, p["job_id"], scope="e01_phone")
    if destination.exists():
        raise FileExistsError("phone publication already exists; use a new job")
    return p


def compute(p: dict) -> dict:
    from export.e01_bundle import verify_export_dir
    from export.e01_checkpoint import load_config
    from export.e01_phone_ref import (
        PUBLICATION_ID,
        SELECTION_SHA256,
        TARGET,
        THRESHOLDS,
        approval,
        copy_models,
        make_references,
        prepare_inputs,
        read_publication,
    )
    from export.e01_training import activate
    from export.runners import LiteRtRunner

    job, work = Path(p["vm_root"]), Path(p["drive_work"])
    deadline = p["started_monotonic"] + BUDGET_S
    verify_export_dir(Path(p["export_root"]), p["export_commit"])
    for name, commit in (("export", p["export_commit"]), ("training", TRAINING_COMMIT)):
        receipt = strict_json((Path(p[f"{name}_root"]) / ".e01_bundle.json").read_bytes())
        if receipt.get("commit") != commit or receipt.get("tar_sha256") != p[f"{name}_tar_sha256"]:
            raise ValueError("code extraction receipt mismatch")
    activate(Path(p["training_root"]))
    environment = verify_environment()
    import torch

    torch.set_num_threads(1)
    bundle = read_publication(work / "exports/e01" / PUBLICATION_ID,
                              p["publication_sha256sums_sha256"])
    approved = approval(Path(p["approval_file"]), p["approval_sha256"], bundle)
    if approved["complete_sha256"] != p["subset_complete_sha256"]:
        raise ValueError("parameter/approval subset mismatch")
    cfg, config_sha = load_config(work / "runs" / TARGET.run_id / "config.json", TARGET)
    if config_sha != bundle["manifest"]["source"]["config_sha256"]:
        raise ValueError("published training config differs from converted model")
    out = job / "phone_reference"
    items = prepare_inputs(work / "subsets" / p["subset_id"], out, bundle, cfg,
                           Path(p["approval_file"]), p["approval_sha256"], deadline=deadline)
    models = copy_models(bundle, job / "models")
    runners = {precision: LiteRtRunner(path, threads=1) for precision, path in models.items()}
    counts = make_references(out, items, bundle, cfg.eval, runners, deadline=deadline)
    code = {"training_commit": TRAINING_COMMIT, "training_tar_sha256": p["training_tar_sha256"],
            "export_commit": p["export_commit"], "export_tar_sha256": p["export_tar_sha256"]}
    manifest = {"schema": "nova508.e01.phone_reference_job/v1", "job_id": p["job_id"],
                "publication_id": PUBLICATION_ID,
                "publication_sha256sums_sha256": p["publication_sha256sums_sha256"],
                "selection_sha256": SELECTION_SHA256, "subset_complete_sha256": p["subset_complete_sha256"],
                "approval_sha256": p["approval_sha256"], "config_sha256": config_sha,
                "run_id": TARGET.run_id, "model_sha256": {k: v["sha256"] for k, v in bundle["artifacts"].items()},
                "deployment_precision": "fp16", "int8_role": "reference_only_not_deployment",
                "code": code, "environment": environment, "counts": counts,
                "operating_point": THRESHOLDS, "frame": "exif_applied",
                "preprocess": "training.9e24178 DetectionDataset: PIL EXIF/RGB + cv2 INTER_LINEAR",
                "postprocess": "training.9e24178 PostCfg.deploy_mode/postprocess_raw/to_original_boxes",
                "subset_verification": "metadata SHA + selected member SHA; other image payloads not read",
                "files": {f.relative_to(out).as_posix(): sha256_file(f)
                          for f in sorted(out.rglob("*")) if f.is_file()}}
    manifest_sha = new_json(out / "manifest.json", manifest)
    verify_launch_probe(p)
    return {"manifest_sha256": manifest_sha, "files": manifest["files"], "code": code}


def publish_job(p: dict) -> dict:
    job = Path(p["vm_root"])
    computed = read_result(job / "results/phone_compute.json", 0, p["job_id"], "phone_compute")
    out = job / "phone_reference"
    if sha256_file(out / "manifest.json") != computed["manifest_sha256"]:
        raise ValueError("phone reference manifest changed after computation")
    manifest = strict_json((out / "manifest.json").read_bytes())
    if (manifest["job_id"] != p["job_id"] or manifest["files"] != computed["files"]
            or manifest["code"] != computed["code"]
            or manifest["code"]["export_commit"] != p["export_commit"]):
        raise ValueError("phone computation identity mismatch")
    expected = {**computed["files"], "manifest.json": computed["manifest_sha256"]}
    actual = {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()}
    if actual != set(expected):
        raise ValueError("phone reference file inventory changed")
    from export.e01_phone_ref import source_file

    sources = {name: source_file(out, name) for name in expected}
    if any(sha256_file(path) != expected[name] for name, path in sources.items()):
        raise ValueError("phone reference content changed")
    verify_launch_probe(p)
    # 단계 A 와 같은 표기(해석하지 않은 drive_work 기준)로 넘긴다. 게시 코드의 경계 비교가 drive_work 와
    # 같은 표기를 요구하고, 링크 · 경계 검사는 그 안에서 한다. 마운트 경로 위 조상에 링크가 있으면
    # 해석된 경로는 이 비교에서 거부된다.
    destination = Path(p["drive_work"]) / "exports/e01_phone" / p["job_id"]
    marker = publish(sources, destination, p["job_id"], scope="e01_phone",
                     drive_work=Path(p["drive_work"]), deadline=p["started_monotonic"] + BUDGET_S)
    if verify(destination, p["job_id"], scope="e01_phone") != marker:
        raise ValueError("phone publication verification mismatch")
    return marker


def launch(params_path: Path, result: Path) -> dict:
    p = parameters(params_path)
    job, code = Path(p["vm_root"]), Path(p["export_root"])
    job.mkdir(parents=True, exist_ok=True)
    new_json(job / "PHONE_LAUNCH.json", {"job_id": p["job_id"], "parameters_sha256": sha256_file(params_path)})
    launch_probe(p)
    payload = None
    for stage in ("phone_compute", "phone_publish"):
        output = job / "results" / f"{stage}.json"
        payload = run_stage([sys.executable, "-m", "export.e01_phone_ref_job", stage,
                             "--params", str(params_path.resolve()), "--result-json", str(output)],
                            cwd=code, result=output, logs=job / "logs", job_id=p["job_id"],
                            stage=stage, deadline=p["started_monotonic"] + BUDGET_S)
        if stage == "phone_compute":
            if (set(payload) != {"manifest_sha256", "files", "code"}
                    or payload["code"].get("export_commit") != p["export_commit"]
                    or set(payload["files"]) - {n for n in payload["files"] if n.startswith("images/")}
                    != {"reference_fp16.json", "reference_int8.json", "labels.json"}
                    or len(payload["files"]) != 53):
                raise ValueError("phone computation result schema mismatch")
        elif (set(payload) != {"schema", "job_id", "sha256sums_sha256", "files"}
              or payload["schema"] != "nova508.e01.complete/v1"
              or payload["job_id"] != p["job_id"] or payload["files"] != 54):
            raise ValueError("phone publication result schema mismatch")
    write_result(result, p["job_id"], "phone_launch", payload)
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("launch", "phone_compute", "phone_publish"))
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--result-json", type=Path, required=True)
    a = ap.parse_args()
    p = parameters(a.params)
    if a.stage == "launch":
        launch(a.params, a.result_json)
    else:
        payload = compute(p) if a.stage == "phone_compute" else publish_job(p)
        write_result(a.result_json, p["job_id"], a.stage, payload)


if __name__ == "__main__":
    main()

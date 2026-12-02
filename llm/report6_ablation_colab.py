"""Colab sequence for the adapter comparison. The locked formal LoRA baseline is evaluated as-is."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from llm.approval import GateError
from llm.report6_ablation_eval import run_artifact
from llm.report6_ablation_training import (
    ABLATION_GATE_SHA,
    BASELINE_RUN,
    BNB_PIN,
    DATASET_SHA,
    METHOD_RUNS,
)

SOURCE = Path(__file__).resolve().parents[1]
CONTENT = Path("/content")
LOCAL_RUNS = CONTENT / "nova508_l1"
DATA_ZIP_SHA = "da38b340e1ab1843a3563f670cc36ee7389be31900de27b669f8f38aa3c009ca"
FORMAL_HELPER_SHA = "a118fa315c01d7be05f32cd151c552834829399df9cb26533833b69136bebea9"
TRAIN_BUDGET_SECONDS = 14400
FORMAL_HELPER = SOURCE / "L1f_FORMAL_BOOTSTRAP.py"
BNB_WHEEL_SHA = "54b771f06e1a3c73af5c7f16ccf0fc23a846052813d4b008d10cb6e017dd1c8c"


def run_live(argv: list[str], *, timeout: int) -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(argv, cwd=SOURCE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1, start_new_session=True) as process:
        def kill():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout, kill)
        timer.start()
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        except BaseException:
            kill()
            raise
        finally:
            timer.cancel()
        if status:
            raise subprocess.CalledProcessError(status, argv)


def note(stage: str, **details) -> None:
    print(stage + " " + json.dumps(details, sort_keys=True, ensure_ascii=False), flush=True)


def load_helper():
    import importlib.util

    from llm.report6_sft import check_file

    check_file(FORMAL_HELPER, FORMAL_HELPER_SHA)
    spec = importlib.util.spec_from_file_location("l1f_formal_bootstrap", FORMAL_HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def prepare_shared(helper, work: Path, data_archive: Path, source_manifest_sha: str, source_commit: str) -> dict:
    from llm.report6_sft import check_file, verify_source

    verify_source({"source_manifest_sha256": source_manifest_sha, "source_commit": source_commit}, SOURCE)
    helper.check_sha(data_archive, DATA_ZIP_SHA)
    data = work / "data"
    helper.unpack(data_archive, data, {"DATASET.json", "train.jsonl", "validation.jsonl"})
    check_file(data / "DATASET.json", DATASET_SHA)
    completion = helper.RUN_E / "SHA256SUMS"
    helper.check_sha(completion, helper.RUN_E_SUMS_SHA)
    helper.check_sha(helper.RUN_E / "RUN_CONFIG.json", helper.RUN_E_CONFIG_SHA)
    previous = json.loads((helper.RUN_E / "RUN_CONFIG.json").read_bytes())
    reused = helper.reusable_roles(previous)
    if reused:
        train_python = helper.reuse_role(SOURCE, work / "train", "train", reused[0])
        convert_python = helper.reuse_role(SOURCE, work / "convert", "convert", reused[1])
        runtime, quantizer = reused[2:]
        physical_train = reused[0]
        env = "reused_run_e"
    else:
        train_python, _ = helper.install_role(SOURCE, work / "train", "train")
        convert_python, deps = helper.install_role(SOURCE, work / "convert", "convert")
        runtime, quantizer = helper.build_quantizer(SOURCE, work, deps)
        physical_train = work / "train/venv/bin/python"
        env = "fresh_isolated"
    note("L1G_SHARED_ENV", method=env)
    run_live([str(train_python), "-m", "llm.report6_training", "--device", "cuda",
              "--package-receipt", str(work / "BASE_PACKAGES.json"), "--result", str(work / "BASE_PREFLIGHT.json")],
             timeout=60)
    helper.check_converter(convert_python, work / "convert", bool(reused))
    snapshot_receipt = work / "QWEN_SNAPSHOT.json"
    run_live([str(train_python), "-m", "llm.report6_snapshot", "--reuse-only",
              "--approval", str(SOURCE / "configs/llm/approvals/text35_2b.json"),
              "--sha256", helper.APPROVAL_SHA, "--receipt", str(snapshot_receipt)], timeout=450)
    snapshot = Path(json.loads(snapshot_receipt.read_bytes())["snapshot"])
    settings = json.loads((SOURCE / "configs/llm/report6_run_config.example.json").read_bytes())
    settings.update(source_commit=source_commit, source_manifest_sha256=source_manifest_sha,
                    dataset_manifest=str(data / "DATASET.json"), dataset_sha256=DATASET_SHA,
                    snapshot=str(snapshot), snapshot_receipt=str(snapshot_receipt),
                    snapshot_receipt_sha256=helper.sha256(snapshot_receipt),
                    base_approval_sha256=helper.APPROVAL_SHA,
                    runtime_approval_sha256=helper.RUNTIME_APPROVAL_SHA, runtime_source=str(runtime),
                    quantizer=str(quantizer), quantizer_sha256=helper.sha256(quantizer),
                    converter_python=str(convert_python), rehearsal_receipt=str(completion),
                    rehearsal_receipt_sha256=helper.RUN_E_SUMS_SHA, queue_slot="aa_after_rehearsal_e",
                    budget_seconds=TRAIN_BUDGET_SECONDS, ablation_authorization_sha256=ABLATION_GATE_SHA,
                    separate_base_cache=str(work / "shared-q4-base"))
    return {"settings": settings, "dataset": data / "DATASET.json", "train": train_python,
            "physical_train": physical_train, "env": env}


def isolate_nf4(helper, work: Path, physical_train: Path) -> Path:
    root = work / "qlora-env"
    root.mkdir()
    environment = root / "venv"
    shutil.copytree(physical_train.parents[1], environment, symlinks=True)
    python = environment / "bin/python"
    package_dir = subprocess.check_output([str(python), "-I", "-c",
        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True, timeout=30).strip()
    deps = Path(package_dir).resolve()
    if not deps.is_relative_to(environment.resolve()):
        raise GateError("QLoRA dependencies must remain inside the dedicated venv")
    requirements = root / "NF4_REQUIREMENTS.txt"
    with requirements.open("x", encoding="utf-8") as stream:
        stream.write(f"bitsandbytes=={BNB_PIN} --hash=sha256:{BNB_WHEEL_SHA}\n")
    run_live([sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "--no-input",
              "--no-deps", "--ignore-installed", "--only-binary=:all:", "--target", str(deps),
              "--index-url", "https://pypi.org/simple", "--report", str(root / "PIP_REPORT.json"),
              "--require-hashes", "-r", str(requirements)], timeout=240)
    return helper.write_python_launcher(root, SOURCE, python)


def checked_publish(source: Path, destination: Path) -> str:
    from llm.report6_sft import check_file

    sums = source / "SHA256SUMS"
    inventory = {}
    for line in sums.read_text().splitlines():
        expected, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in inventory:
            raise GateError("Unsafe publication inventory")
        check_file(source / relative, expected)
        inventory[name] = expected
    actual = {str(path.relative_to(source)) for path in source.rglob("*") if path.is_file()}
    if actual != inventory.keys() | {"SHA256SUMS"}:
        raise GateError("Incomplete publication inventory")
    destination.mkdir(parents=False, exist_ok=False)
    for name, expected in inventory.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (source / name).open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 4 * 1024**2)
        check_file(target, expected)
    with (destination / sums.name).open("xb") as receipt:
        receipt.write(sums.read_bytes())
    from llm.approval import file_sha256

    check_file(destination / sums.name, file_sha256(sums))
    return file_sha256(sums)


def run_arm(helper, shared: dict, work: Path, method: str, project: Path) -> Path:
    run_id = METHOD_RUNS[method]
    local, destination = LOCAL_RUNS / run_id, project / run_id
    if destination.exists():
        run_artifact(destination, method)
        note("L1G_REUSE_PUBLISHED", method=method, path=str(destination))
        return destination
    if not (local / "SHA256SUMS").is_file():
        if local.exists():
            raise FileExistsError(f"Partial local run is preserved: {local}")
        settings = {**shared["settings"], "run_id": run_id, "ablation_method": method}
        arm = work / method
        arm.mkdir()
        python = shared["train"]
        if method == "qlora":
            python = isolate_nf4(helper, work, shared["physical_train"])
            run_live([str(python), "-m", "llm.report6_ablation_training",
                      "--qlora-preflight", str(arm / "NF4_PREFLIGHT.json")], timeout=60)
            settings["nf4_preflight"] = str(arm / "NF4_PREFLIGHT.json")
            settings["nf4_preflight_sha256"] = helper.sha256(arm / "NF4_PREFLIGHT.json")
        config = arm / "RUN_CONFIG.json"
        helper.record(config, settings)
        note("L1G_TRAIN_START", method=method, run=run_id)
        run_live([str(python), "-m", "llm.report6_sft", "--config", str(config),
                  "--sha256", helper.sha256(config)], timeout=TRAIN_BUDGET_SECONDS + 700)
    run_artifact(local, method)
    sha = checked_publish(local, destination)
    note("L1G_PUBLISHED", method=method, path=str(destination), sha256=sha)
    return destination


def scorer_env(work: Path) -> str:
    has_version = subprocess.run([sys.executable, "-I", "-c",
                                  "from importlib.metadata import version; assert version('jsonschema') == '4.26.0'"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
    if has_version:
        return sys.executable
    env = work / "scorer-venv"
    run_live([sys.executable, "-I", "-m", "venv", "--without-pip", str(env)], timeout=60)
    python = env / "bin/python"
    site = subprocess.check_output([str(python), "-I", "-c",
                                     "import sysconfig; print(sysconfig.get_path('purelib'))"],
                                    text=True, timeout=30).strip()
    if not Path(site).resolve().is_relative_to(env):
        raise GateError("Scorer venv package path escaped")
    run_live([sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "--no-input",
              "--only-binary=:all:", "--index-url", "https://pypi.org/simple", "--target", site,
              "jsonschema==4.26.0"], timeout=240)
    return str(python)


def evaluate_bf16(shared: dict, work: Path, scorer_python: str, method: str, artifact: Path,
                  project: Path) -> None:
    from llm.approval import file_sha256
    from llm.report6_sft import check_file

    run_id = METHOD_RUNS[method]
    destination = project / f"{run_id}-validation-bf16"
    if destination.exists():
        checks = dict(line.split("  ", 1)[::-1] for line in (destination / "SHA256SUMS").read_text().splitlines())
        receipt = destination / "VALIDATION.json"
        check_file(receipt, checks[receipt.name])
        data = json.loads(receipt.read_bytes())
        if (data["path"], data["run_id"], data["artifact_sums_sha256"], data["gold_control_pass"]) != (
                "merged_bf16", run_id, file_sha256(artifact / "SHA256SUMS"), 75):
            raise FileExistsError(f"Existing validation release preserved: {destination}")
        note("L1G_REUSE_BF16", method=method, path=str(destination))
        return
    target = work / f"{method}-validation-bf16"
    note("L1G_BF16_START", method=method)
    run_live([str(shared["train"]), "-m", "llm.report6_ablation_eval", "evaluate", "--method", method,
              "--path", "merged_bf16", "--artifact", str(artifact), "--dataset", str(shared["dataset"]),
              "--context", str(SOURCE / "private/VALIDATION_CONTEXT.jsonl"),
              "--scorer", str(SOURCE / "private/score.py"), "--scorer-python", scorer_python,
              "--output", str(target)], timeout=2100)
    with (target / "SHA256SUMS").open("x") as sums:
        for item in sorted(target.iterdir()):
            if item.name != "SHA256SUMS":
                sums.write(f"{file_sha256(item)}  {item.name}\n")
    sha = checked_publish(target, destination)
    note("L1G_BF16_PUBLISHED", method=method, path=str(destination), sha256=sha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-archive", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--source-manifest-sha", required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    if (sys.platform != "linux" or not os.environ.get("COLAB_RELEASE_TAG")
            or sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13))):
        raise GateError("Use a Linux Colab runtime with Python 3.11, 3.12, or 3.13 for the Report 6 adapter comparison")
    if not args.project.resolve().is_relative_to(CONTENT / "drive") or not args.project.is_dir():
        raise GateError("Existing private project folder under the Colab Drive mount required")
    os.umask(0o077)
    work = Path(tempfile.mkdtemp(dir=CONTENT, prefix="nova508-l1g-"))
    note("L1G_WORK", path=str(work))
    helper = load_helper()
    helper.RUN_E = args.project / "rehearsal-20261130e"
    shared = prepare_shared(helper, work, args.data_archive, args.source_manifest_sha, args.source_commit)
    results, failures = {}, {}
    for method in ("qlora", "carlora"):
        try:
            results[method] = run_arm(helper, shared, work, method, args.project)
        except Exception as exc:  # noqa: BLE001 - the second arm must run after any first-arm failure.
            failures[method] = str(exc)
            note("L1G_ARM_ERROR", method=method, error=type(exc).__name__, detail=str(exc))
    baseline = next((base for base in (args.project / BASELINE_RUN, LOCAL_RUNS / BASELINE_RUN)
                     if (base / "SHA256SUMS").is_file()), None)
    if baseline is None:
        note("L1G_BASELINE_PENDING", run=BASELINE_RUN, retrained=False)
    else:
        results = {"lora": baseline, **results}
    if results:
        python = scorer_env(work)
        for method, artifact in results.items():
            try:
                evaluate_bf16(shared, work, python, method, artifact, args.project)
            except Exception as exc:  # noqa: BLE001 - one missing evaluation must not suppress the others.
                failures[f"{method}_bf16"] = str(exc)
                note("L1G_EVAL_ERROR", method=method, error=type(exc).__name__, detail=str(exc))
    note("L1G_DONE", published=sorted(results), failures=failures, baseline_ready=baseline is not None)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

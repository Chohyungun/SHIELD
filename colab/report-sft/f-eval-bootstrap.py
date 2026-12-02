# ruff: noqa: N999
"""Check generation on the saved rehearsal run named by RUN_E in Colab.

Packaging fixes the source ZIP and its digest before this cell runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

CONTENT = Path("/content")
DRIVE = CONTENT / "drive"
PROJECT = DRIVE / "<DRIVE_WORK_RELATIVE>/llm/l1"
INPUTS = PROJECT / "inputs"
RUN = "rehearsal-20261130e"
DEST = PROJECT / (RUN + "-validation-l4")
SOURCE_ZIP = "L1f_EVAL_SOURCE_7208655.zip"
SOURCE_SHA = "de005b6ef3804fba9704e61637ac506adf56ac78179f76bcb12bbee25f8ecc79"
DATA_ZIP = "L1d_DATA_20261130.zip"
DATA_SHA = "73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408"
RUN_CONFIG_SHA = "30409d4d88912abbd82490800409d6d294010ebce5991d299fce2cba40f77ff2"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(path: Path, expected: str, destination: Path) -> None:
    if sha(path) != expected:
        raise RuntimeError(f"입력 SHA 불일치: {path.name}")
    destination.mkdir()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if (relative.is_absolute() or ".." in relative.parts or "\\" in member.filename
                    or not relative.parts or str(relative) != member.filename or member.is_dir()):
                raise RuntimeError("허용한 ZIP 파일 경로 필요")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)


def training_launcher(source: Path, work: Path, artifact: Path) -> Path:
    helper = runpy.run_path(str(source / "L1d5_RUNNER.py"))
    cfg_path = artifact / "RUN_CONFIG.json"
    if sha(cfg_path) != RUN_CONFIG_SHA:
        raise RuntimeError("run e 설정 지문 불일치")
    run_cfg = json.loads(cfg_path.read_bytes())
    original_root = Path(run_cfg["converter_python"]).parent.parent
    python = original_root / "train/venv/bin/python"
    if (original_root.parent == CONTENT and original_root.name.startswith("nova508-l1d5-")
            and python.is_file()):
        launcher_root = work / "train-reused"
        launcher_root.mkdir()
        launcher = helper["write_python_launcher"](launcher_root, source, python)
        check = (
            "from llm.report6_training import isolated_packages, checked_versions; "
            "import torch; from transformers import Qwen3_5ForCausalLM; "
            "checked_versions(isolated_packages(), ('torch','transformers','tokenizers','jinja2')); "
            "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
        )
        result = subprocess.run([str(launcher), "-c", check], cwd=source, timeout=60, check=False)
        if result.returncode == 0:
            print("L1f_ENV reused_run_e", flush=True)
            return launcher
    print("L1f_ENV isolated_install", flush=True)
    launcher, _ = helper["install_role"](source, work / "train", "train")
    return launcher


def scorer_launcher(work: Path) -> Path:
    python = Path(sys.executable)
    result = subprocess.run([str(python), "-I", "-c",
                             "from jsonschema import Draft202012Validator, FormatChecker"],
                            timeout=30, check=False)
    if result.returncode == 0:
        return python
    deps = work / "score-packages"
    subprocess.run([str(python), "-m", "pip", "--disable-pip-version-check", "install", "--only-binary=:all:",
                    "--target", str(deps), "jsonschema==4.26.0"], timeout=180, check=True)
    from shlex import quote

    launcher = work / "score-python"
    launcher.write_text(f'#!/bin/sh\nexport PYTHONPATH={quote(str(deps))}\nexec {quote(str(python))} -s "$@"\n')
    launcher.chmod(0o700)
    return launcher


def main() -> None:
    stage = "INIT"
    try:
        if sys.platform != "linux" or not os.environ.get("COLAB_RELEASE_TAG"):
            raise RuntimeError("aa Colab runtime required")
        if not INPUTS.is_dir():
            from google.colab import drive

            drive.mount(str(DRIVE), force_remount=False)
        stage = "INPUTS"
        artifact = PROJECT / RUN
        if not artifact.is_dir() or DEST.exists():
            raise RuntimeError("run e 배포 원본 또는 새 검증 결과 폴더 확인 필요")
        work = Path(tempfile.mkdtemp(prefix="nova508-l1f-eval-", dir=CONTENT))
        print(f"L1f_STAGE {stage} {work}", flush=True)
        source, data = work / "source", work / "data"
        unpack(INPUTS / SOURCE_ZIP, SOURCE_SHA, source)
        unpack(INPUTS / DATA_ZIP, DATA_SHA, data)
        stage = "ENV"
        print(f"L1f_STAGE {stage}", flush=True)
        python = training_launcher(source, work, artifact)
        scorer = scorer_launcher(work)
        common = [str(python), "-m", "llm.report6_rehearsal_eval"]
        bindings = ["--dataset", str(data / "DATASET.json"), "--run-artifact", str(artifact)]
        capture = work / "generation.jsonl"
        stage = "GENERATION"
        print(f"L1f_STAGE {stage}", flush=True)
        # The worker prints L1f_MODEL_READY after loading the merged BF16 model on CUDA.
        subprocess.run([*common, "generate", *bindings, "--work", str(work), "--capture", str(capture)],
                       cwd=source, timeout=3600, check=True)
        stage = "B_Q1_SCORE"
        print(f"L1f_STAGE {stage}", flush=True)
        scored = work / "scored"
        # The separate scorer reads Report6 explanation v1 responses built from the capture.
        subprocess.run([*common, "score", *bindings, "--context", str(source / "EVAL_CONTEXT.jsonl"),
                        "--capture", str(capture), "--output", str(scored),
                        "--scorer", str(source / "B_Q1_score.py"), "--scorer-python", str(scorer)],
                       cwd=source, timeout=300, check=True)
        stage = "PUBLISH"
        print(f"L1f_STAGE {stage}", flush=True)
        DEST.mkdir(mode=0o700, exist_ok=False)
        files = {}
        for path in [capture, *sorted(scored.iterdir())]:
            target = DEST / path.name
            with path.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            files[path.name] = sha(path)
            if sha(target) != files[path.name]:
                raise RuntimeError(f"검증 결과 발행 SHA 불일치: {path.name}")
        with (DEST / "SHA256SUMS").open("x", encoding="utf-8") as stream:
            for name in sorted(files):
                stream.write(f"{files[name]}  {name}\n")
        print(f"L1f_EVAL_PUBLISHED {DEST} {files['VALIDATION_GENERATION.json']}", flush=True)
    except (Exception, KeyboardInterrupt, SystemExit) as exc:  # noqa: BLE001 - preserve the Colab queue
        print(f"L1f_ERR {stage} {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()

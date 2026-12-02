"""Colab에서 Qwen3.5-2B Report 6 정식 SFT v1을 실행하는 셀."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

CONTENT = Path("/content")
DRIVE = CONTENT / "drive"
PROJECT = DRIVE / "<DRIVE_WORK_RELATIVE>/llm/l1"
INPUTS = PROJECT / "inputs"
RUN_ID = "formal-report6-v1-20261130a"
RUN = CONTENT / "nova508_l1" / RUN_ID
DRIVE_RUN = PROJECT / RUN_ID
RUN_E = PROJECT / "rehearsal-20261130e"
RUN_E_SUMS_SHA = "141f4db0639be195f872c5ea736f71567e90614c001c9a3ccebaddb4ead9ec7b"
RUN_E_CONFIG_SHA = "30409d4d88912abbd82490800409d6d294010ebce5991d299fce2cba40f77ff2"
RUN_E_REPORTS = {
    "train-pip-report.json": "903354dbd595bccd1cdb61cdcdc8ccf4eda54065f2f6ac82be06dc94bd11fc57",
    "convert-pip-report.json": "e6f26de67799a560f892193ac9828e07612920c9ecf8ed90c406bba37546f4bd",
    "convert-python-version.json": "002885e4bd1338eebabf10798b31b9534da3f4cbd43de6aafbeaa203631662ec",
}
SOURCE_ZIP = "L1f_FORMAL_SOURCE_059fc99.zip"
DATA_ZIP = "L1f_FORMAL_DATA_20261130.zip"
SOURCE_SHA = "567914acafd2bd4f51f2159ee0fecf5603564af7f975220d6102caacf645ac59"
DATA_SHA = "da38b340e1ab1843a3563f670cc36ee7389be31900de27b669f8f38aa3c009ca"
DATASET_SHA = "8d42be0937399666d31036659018adf28537557a4d7b830f4be672dd655c415d"
SOURCE_COMMIT = "059fc992e3b2a48e2eff39a5f8474499a1279483"
SOURCE_MANIFEST_SHA = "3b4b5abcab9531fe4ecdc02436f2eb367f23a0b21392ded8e4e7500687739d73"
APPROVAL_SHA = "4574b283978503eae4d0815d57687547bb108eb24d4a46b436b5dd9c234e59a3"
RUNTIME_APPROVAL_SHA = "2881ad83fcd63771a49a401275b0f7f5581ab41757a5f443d032fc2d4e16c0a8"
RUNTIME_REV = "171527522610996f5f0acf12334e185156ca8f44"
RUNTIME_TAG = "v1.1.0"
MODEL_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
MODEL_GATE = "c542f6f1d3e53070f1a48548e3480482508094aaeb1fc1e4df44623557fb0d4e"
SFT_BUDGET_SECONDS = 10800
CHUNK = 4 * 1024 * 1024


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def announce(name: str) -> str:
    print(f"L1_STAGE {name} {now()}", flush=True)
    return name


def record(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sha(path: Path, pin: str) -> None:
    if path.is_symlink() or not path.is_file() or sha256(path) != pin:
        raise RuntimeError(f"SHA-256 불일치 또는 파일 없음: {path.name}")


def relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or not path.parts or path.is_absolute() or ".." in path.parts
            or "\\" in name or str(path) != name):
        raise RuntimeError(f"허용한 상대 경로가 아님: {name!r}")
    return path


def unpack(path: Path, root: Path, inventory: set[str] | None = None) -> None:
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [str(relative(item.filename)) for item in entries]
        if len(names) != len(set(names)) or any(
            item.is_dir() or stat.S_ISLNK(item.external_attr >> 16) for item in entries
        ):
            raise RuntimeError(f"ZIP 목록에 중복·디렉터리·링크가 있음: {path.name}")
        if inventory is not None and set(names) != inventory:
            raise RuntimeError(f"ZIP 항목 목록 불일치: {path.name}")
        root.mkdir()
        for item in entries:
            destination = root / item.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, CHUNK)


def prepare_source(source: Path) -> dict:
    # L1 in the saved paths and messages refers to this Report6 training run.
    inputs = source / "configs/llm/report6_cell_inputs.sha256"
    check_sha(inputs, SOURCE_MANIFEST_SHA)
    if (source / "SOURCE_COMMIT").read_text(encoding="utf-8").strip() != SOURCE_COMMIT:
        raise RuntimeError("L1f 소스 커밋 불일치")
    for line in inputs.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        check_sha(source / relative(name), digest)
    return {"source_commit": SOURCE_COMMIT, "source_manifest_sha256": SOURCE_MANIFEST_SHA}


def write_python_launcher(root: Path, source: Path, python: Path) -> Path:
    executable = root / "python"
    contents = (
        "#!/bin/sh\n"
        "unset PYTHONHOME\n"
        f"export PYTHONPATH={shlex.quote(str(source))}\n"
        "export PYTHONNOUSERSITE=1\n"
        f"exec {shlex.quote(str(python))} -s \"$@\"\n"
    )
    with executable.open("x", encoding="utf-8") as stream:
        stream.write(contents)
    executable.chmod(0o700)
    return executable


def install_role(source: Path, root: Path, role: str) -> tuple[Path, Path]:
    root.mkdir()
    environment = root / "venv"
    subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(environment)],
                   check=True, timeout=60)
    python = environment / "bin/python"
    library = subprocess.check_output([str(python), "-I", "-c",
                                       "import sysconfig; print(sysconfig.get_path('purelib'))"],
                                      text=True, timeout=30).strip()
    deps = Path(library)
    if not deps.resolve().is_relative_to(environment.resolve()):
        raise RuntimeError("가상환경 밖 설치 경로")
    requirements = source / "llm" / f"requirements-report6-{role}.txt"
    index = "cu128" if role == "train" else "cpu"
    torch_build = f"2.10.0+{index}"
    vision_build = f"0.25.0+{index}"
    package_pins = [line for line in requirements.read_text(encoding="utf-8").splitlines()
                    if line and not line.startswith(("#", "torch==", "torchvision=="))]
    cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
           "--no-input", "--no-cache-dir", "--ignore-installed", "--only-binary=:all:",
           "--target", str(deps), "--report", str(root / "pip-report.json"),
           "--index-url", "https://pypi.org/simple",
           "--extra-index-url", f"https://download.pytorch.org/whl/{index}",
           f"torch=={torch_build}", f"torchvision=={vision_build}", *package_pins]
    subprocess.run(cmd, check=True, timeout=2700)
    launcher = write_python_launcher(root, source, python)
    if role == "train":
        return launcher, deps
    cuda_expected = False
    check = (
        "import json,platform,sys,torch,torchvision,transformers,tokenizers; "
        f"assert torch.__version__.split('+')[0] == '{torch_build.split('+')[0]}'; "
        f"assert torch.cuda.is_available() is {cuda_expected}; "
        "print(json.dumps({'python':platform.python_version(),'executable':sys.executable,"
        "'torch':torch.__version__,'torchvision':torchvision.__version__,"
        "'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,'torch_cuda':torch.version.cuda,"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
        "'bf16':torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None},sort_keys=True))"
    )
    result = subprocess.check_output([str(launcher), "-c", check], text=True, timeout=120)
    (root / "python-version.json").write_text(result, encoding="utf-8")
    print(result.strip(), flush=True)
    return launcher, deps


def reusable_roles(previous: dict) -> tuple[Path, Path, Path, Path] | None:
    old_launcher = Path(previous["converter_python"])
    previous_root = old_launcher.parents[1]
    if (previous_root.parent != CONTENT or not previous_root.name.startswith("nova508-l1d5-")
            or old_launcher != previous_root / "convert/python"
            or previous["runtime_source"] != str(previous_root / "llama.cpp")
            or previous["quantizer"] != str(previous_root / "quantizer-build/bin/llama-quantize")):
        raise RuntimeError("run e 런타임 경로가 완료 원장과 일치하지 않음")
    train = previous_root / "train/venv/bin/python"
    convert = previous_root / "convert/venv/bin/python"
    runtime, quantizer = Path(previous["runtime_source"]), Path(previous["quantizer"])
    if not (train.is_file() and convert.is_file() and runtime.is_dir()
            and quantizer.is_file() and os.access(quantizer, os.X_OK)):
        return None
    for name, pin in RUN_E_REPORTS.items():
        check_sha(RUN_E / name, pin)
    check_sha(quantizer, previous["quantizer_sha256"])
    return train, convert, runtime, quantizer


def reuse_role(source: Path, root: Path, role: str, python: Path) -> Path:
    root.mkdir()
    shutil.copyfile(RUN_E / f"{role}-pip-report.json", root / "pip-report.json")
    return write_python_launcher(root, source, python)


def check_converter(python: Path, root: Path, reused: bool) -> None:
    check = (
        "import torch,torchvision,transformers,tokenizers,safetensors; "
        "assert torch.__version__ == '2.10.0+cpu'; "
        "assert torchvision.__version__ == '0.25.0+cpu'; "
        "assert transformers.__version__ == '5.5.4'; "
        "assert tokenizers.__version__ == '0.22.2'; "
        "assert safetensors.__version__ == '0.7.0'; "
        "assert torch.version.cuda is None and not torch.cuda.is_available()"
    )
    subprocess.run([str(python), "-c", check], check=True, timeout=60)
    if reused:
        shutil.copyfile(RUN_E / "convert-python-version.json", root / "python-version.json")


def qwen_snapshot(source: Path, working: Path, python: Path) -> tuple[Path, Path]:
    receipt = working / "QWEN_SNAPSHOT.json"
    subprocess.run([str(python), "-m", "llm.report6_snapshot",
                    "--approval", str(source / "configs/llm/approvals/text35_2b.json"),
                    "--sha256", APPROVAL_SHA, "--receipt", str(receipt)],
                   cwd=source, check=True, timeout=1900)
    selected = json.loads(receipt.read_bytes())
    return Path(selected["snapshot"]), receipt


def build_quantizer(source: Path, working: Path, deps: Path) -> tuple[Path, Path]:
    policy_path = source / "configs/llm/approvals/runtime_report6_qwen35.json"
    check_sha(policy_path, RUNTIME_APPROVAL_SHA)
    policy = json.loads(policy_path.read_bytes())
    upstream = "https://github.com/ggml-org/llama.cpp.git"
    if (policy["repository"], policy["revision"], policy["release_tag"], policy["gate_sha256"]) != (
        upstream, RUNTIME_REV, RUNTIME_TAG, MODEL_GATE,
    ):
        raise RuntimeError("승인된 llama.cpp 소스 지문 불일치")
    checkout, build = working / "llama.cpp", working / "quantizer-build"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q"], check=True, timeout=30)
    subprocess.run([*git, "fetch", "--quiet", "--depth=1", upstream,
                    f"refs/tags/{RUNTIME_TAG}:refs/tags/{RUNTIME_TAG}"],
                   check=True, timeout=900)
    tag_id = subprocess.check_output([*git, "rev-parse", f"refs/tags/{RUNTIME_TAG}"],
                                     text=True, timeout=30).strip()
    if tag_id != policy["annotated_tag_sha"]:
        raise RuntimeError("고정 llama.cpp 주석 태그 불일치")
    subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True, timeout=120)
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=30).strip()
    if head != RUNTIME_REV:
        raise RuntimeError("llama.cpp checkout 지문 불일치")
    check_sha(checkout / "LICENSE", policy["license"]["sha256"])
    cmake = deps / "cmake/data/bin/cmake"
    if not cmake.is_file():
        raise RuntimeError("고정 CMake 실행 파일을 찾을 수 없음")
    subprocess.run([
        str(cmake), "-S", str(checkout), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_CUDA=OFF", "-DGGML_HIP=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF",
        "-DGGML_NATIVE=OFF", "-DGGML_LLAMAFILE=OFF", "-DGGML_OPENMP=OFF",
        "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_COMMON=ON", "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_APP=OFF",
    ], check=True, timeout=240)
    subprocess.run([str(cmake), "--build", str(build), "--target", "llama-quantize",
                    "--parallel", str(min(os.cpu_count() or 1, 4))], check=True, timeout=3300)
    quantizer = build / "bin/llama-quantize"
    if not quantizer.is_file() or not os.access(quantizer, os.X_OK):
        raise RuntimeError("CPU llama-quantize 산출물 없음")
    if subprocess.check_output([*git, "status", "--porcelain"], text=True, timeout=30).strip():
        raise RuntimeError("llama.cpp checkout 오염")
    return checkout, quantizer


def publication_files(root: Path) -> dict[str, str]:
    sums = root / "SHA256SUMS"
    entries = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        name = str(relative(name))
        if not re.fullmatch(r"[a-f0-9]{64}", digest) or name in entries or name == sums.name:
            raise RuntimeError("산출물 SHA256SUMS 형식 오류")
        check_sha(root / name, digest)
        entries[name] = digest
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    required = {"TRAINING.json", "QUANTIZATION.json", "PROMPT.json", "gguf/model-Q4_K_M.gguf",
                "TOKENIZER_RULES.json", "SNAPSHOT.json", "TRAIN_PACKAGES.json"}
    if not (required | {"baseline/model-F16.gguf", "baseline/model-Q4_K_M.gguf"}) <= entries.keys() or actual != entries.keys() | {sums.name}:
        raise RuntimeError("검증할 L1 산출물 목록 불일치")
    return entries


def publish(root: Path, destination: Path, working: Path, provenance: dict) -> None:
    entries = publication_files(root)
    destination.mkdir(parents=False, exist_ok=False)
    for name, digest in entries.items():
        source, target = root / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, CHUNK)
        check_sha(target, digest)
    for role in ("train", "convert"):
        for name in ("python-version.json", "pip-report.json"):
            source = working / role / name
            with (destination / (role + "-" + name)).open("xb") as stream:
                stream.write(source.read_bytes())
    record(destination / "L1f_FORMAL_BOOTSTRAP.json", provenance)
    with (destination / "SHA256SUMS").open("xb") as stream:
        stream.write((root / "SHA256SUMS").read_bytes())
    check_sha(destination / "SHA256SUMS", sha256(root / "SHA256SUMS"))
    print(f"L1_PUBLISHED {destination} {sha256(destination / 'SHA256SUMS')}", flush=True)


def launch_cell(source: Path, python: Path, config: Path) -> None:
    original = (source / "llm/L1_SFT_CELL.py").read_text(encoding="utf-8")
    replacements = {
        'L1_SOURCE = Path("/content/nova508-l1-source")': f"L1_SOURCE = Path({str(source)!r})",
        'L1_PYTHON = Path("/content/nova508-l1-python/bin/python")': f"L1_PYTHON = Path({str(python)!r})",
        'L1_CONFIG = Path("/content/nova508-l1-inputs/RUN_CONFIG.json")': f"L1_CONFIG = Path({str(config)!r})",
        'L1_CONFIG_SHA256 = ""': f"L1_CONFIG_SHA256 = {sha256(config)!r}",
    }
    for marker, value in replacements.items():
        if original.count(marker) != 1:
            raise RuntimeError("L1 셀 설정 자리 불일치")
        original = original.replace(marker, value)
    cell = config.parent / "L1_SFT_CELL.configured.py"
    with cell.open("x", encoding="utf-8") as stream:
        stream.write(original)
    subprocess.run([sys.executable, str(cell)], check=True, timeout=SFT_BUDGET_SECONDS + 700)


def main() -> None:
    stage = "INIT"
    try:
        if (sys.platform != "linux" or sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13))
                or not os.environ.get("COLAB_RELEASE_TAG") or not CONTENT.is_dir()):
            raise RuntimeError("Colab 기본 Python 3.11~3.13 런타임이 필요함")
        stage = announce("DRIVE_MOUNT")
        if not INPUTS.is_dir():
            from google.colab import drive

            drive.mount(str(DRIVE), force_remount=False)
        if not INPUTS.is_dir():
            raise FileNotFoundError(f"Drive inputs 폴더 없음: {INPUTS}")
        stage = announce("INPUT_VERIFY")
        for name, pin in ((SOURCE_ZIP, SOURCE_SHA), (DATA_ZIP, DATA_SHA)):
            check_sha(INPUTS / name, pin)
        if RUN.exists() or DRIVE_RUN.exists():
            raise FileExistsError(f"기존 실행 폴더 있음: {RUN_ID}")
        if shutil.disk_usage(CONTENT).free < 30 * 1024**3:
            raise RuntimeError("Colab 여유 공간 30 GiB 미달")
        stage = announce("INPUT_PREPARE")
        working = Path(tempfile.mkdtemp(prefix="nova508-l1f-formal-", dir=CONTENT))
        source, data = working / "source", working / "data"
        unpack(INPUTS / SOURCE_ZIP, source)
        unpack(INPUTS / DATA_ZIP, data, {"DATASET.json", "train.jsonl", "validation.jsonl"})
        source_info = prepare_source(source)
        check_sha(data / "DATASET.json", DATASET_SHA)
        dataset = json.loads((data / "DATASET.json").read_bytes())
        if (dataset.get("rehearsal") is not False
                or dataset.get("auto_qa_authorized") is not True
                or dataset.get("qa_policy") != "l1f.v1.deterministic-b-q1"):
            raise RuntimeError("정식 v1 자동 QA 운영 승인과 전수 검사 원장 필요")
        if set(dataset["files"]) != {"train.jsonl", "validation.jsonl"}:
            raise RuntimeError("정식 v1 Colab 파일 목록 불일치")
        for name, pin in dataset["files"].items():
            check_sha(data / relative(name), pin)

        stage = announce("RUN_E_VERIFY")
        check_sha(RUN_E / "SHA256SUMS", RUN_E_SUMS_SHA)
        check_sha(RUN_E / "RUN_CONFIG.json", RUN_E_CONFIG_SHA)
        previous = json.loads((RUN_E / "RUN_CONFIG.json").read_bytes())
        reused = reusable_roles(previous)
        stage = announce("ENV_TRAIN")
        if reused:
            training_python = reuse_role(source, working / "train", "train", reused[0])
        else:
            training_python, _ = install_role(source, working / "train", "train")
        print(f"L1_FORMAL_ENV {'reused_run_e' if reused else 'fresh_isolated'}", flush=True)
        stage = announce("TRAIN_IMPORT_PREFLIGHT")
        train_root = training_python.parent
        subprocess.run([str(training_python), "-m", "llm.report6_training", "--device", "cuda",
                        "--package-receipt", str(train_root / "TRAIN_PACKAGES.json"),
                        "--result", str(train_root / "python-version.json")],
                       cwd=source, check=True, timeout=60)
        stage = announce("QWEN_SNAPSHOT")
        snapshot, snapshot_receipt = qwen_snapshot(source, working, training_python)
        stage = announce("TOKENIZER_PREFLIGHT")
        diagnostic = working / "TOKENIZER_RULES.json"
        print(f"L1_TOKENIZER_DIAGNOSTIC {diagnostic}", flush=True)
        subprocess.run([str(training_python), "-m", "llm.report6_tokenizer_preflight",
                        "--snapshot", str(snapshot), "--dataset", str(data / "DATASET.json"),
                        "--dataset-sha", DATASET_SHA, "--approval-sha", APPROVAL_SHA,
                        "--run-id", RUN_ID, "--diagnostic", str(diagnostic),
                        "--run-e-receipt-sha", RUN_E_SUMS_SHA],
                       cwd=source, check=True, timeout=180)
        stage = announce("ENV_CONVERT")
        if reused:
            converter_python = reuse_role(source, working / "convert", "convert", reused[1])
            runtime, quantizer = reused[2:]
        else:
            converter_python, converter_deps = install_role(source, working / "convert", "convert")
            stage = announce("QUANTIZER_CPU")
            runtime, quantizer = build_quantizer(source, working, converter_deps)
        stage = announce("CONVERTER_IMPORT_PREFLIGHT")
        check_converter(converter_python, working / "convert", bool(reused))

        stage = announce("RUN_CONFIG")
        settings = json.loads((source / "configs/llm/report6_run_config.example.json").read_bytes())
        settings.update(run_id=RUN_ID, source_commit=source_info["source_commit"],
                        source_manifest_sha256=source_info["source_manifest_sha256"],
                        dataset_manifest=str(data / "DATASET.json"), dataset_sha256=DATASET_SHA,
                        snapshot=str(snapshot), snapshot_receipt=str(snapshot_receipt),
                        snapshot_receipt_sha256=sha256(snapshot_receipt),
                        base_approval_sha256=APPROVAL_SHA, runtime_approval_sha256=RUNTIME_APPROVAL_SHA,
                        runtime_source=str(runtime), quantizer=str(quantizer),
                        quantizer_sha256=sha256(quantizer), converter_python=str(converter_python),
                        train_packages_sha256=sha256(train_root / "TRAIN_PACKAGES.json"),
                        rehearsal_receipt=str(RUN_E / "SHA256SUMS"), rehearsal_receipt_sha256=RUN_E_SUMS_SHA,
                        queue_slot="aa_after_rehearsal_e", budget_seconds=SFT_BUDGET_SECONDS)
        config = working / "RUN_CONFIG.json"
        record(config, settings)
        stage = announce("SFT_MERGE_QUANTIZE")
        launch_cell(source, training_python, config)
        stage = announce("VERIFY_AND_PUBLISH")
        provenance = {**source_info, "source_zip_sha256": SOURCE_SHA, "data_zip_sha256": DATA_SHA,
                      "dataset_sha256": DATASET_SHA, "qwen_revision": MODEL_REV,
                      "qwen_receipt_sha256": settings["snapshot_receipt_sha256"],
                      "train_import_preflight_sha256": sha256(train_root / "python-version.json"),
                      "train_packages_sha256": sha256(train_root / "TRAIN_PACKAGES.json"),
                      "run_e_sums_sha256": RUN_E_SUMS_SHA, "run_e_environment_reused": bool(reused),
                      "runtime_revision": RUNTIME_REV, "quantizer_sha256": settings["quantizer_sha256"],
                      "run_config_sha256": sha256(config), "python": platform.python_version(),
                      "python_executable": sys.executable, "published_at": now()}
        publish(RUN, DRIVE_RUN, working, provenance)
        announce("DONE")
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        reason = str(exc).replace("\n", " ")[:1200]
        print(f"L1_ERR {stage} {type(exc).__name__}: {reason}", flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

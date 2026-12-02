"""Colab GPU(L4/A100)의 Qwen3.5-2B 리허설 SFT 전체 셀."""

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
from urllib.parse import quote
from urllib.request import urlopen

CONTENT = Path("/content")
DRIVE = CONTENT / "drive"
PROJECT = DRIVE / "<DRIVE_WORK_RELATIVE>/llm/l1"
INPUTS = PROJECT / "inputs"
RUN_ID = "rehearsal-20261130c"
RUN = CONTENT / "nova508_l1" / RUN_ID
DRIVE_RUN = PROJECT / RUN_ID
SOURCE_ZIP = "L1d3_SOURCE_b90360e.zip"
DATA_ZIP = "L1d_DATA_20261130.zip"
SOURCE_SHA = "dac5f081fbe6fda1b7d0f27acc08eb1b99a5a7757b0bba7833ef202ff0bc2c04"
DATA_SHA = "73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408"
DATASET_SHA = "77aae80b8406007be250009827e9a3c7a695cba3ff3a6788ba89576c4f1c6bcd"
SOURCE_COMMIT = "b90360e74e8fec743b7967455ad716aa747de7b7"
SOURCE_MANIFEST_SHA = "ac5d3a6bc9b07d9f0368cab01332aa1ad1ba214c6a0211bd736cfb93c987daf8"
APPROVAL_SHA = "4574b283978503eae4d0815d57687547bb108eb24d4a46b436b5dd9c234e59a3"
RUNTIME_APPROVAL_SHA = "2881ad83fcd63771a49a401275b0f7f5581ab41757a5f443d032fc2d4e16c0a8"
RUNTIME_REV = "171527522610996f5f0acf12334e185156ca8f44"
RUNTIME_TAG = "v1.1.0"
MODEL_ID = "Qwen/Qwen3.5-2B"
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
    # Read the rehearsal source archive’s commit and input manifest before loading any code.
    inputs = source / "configs/llm/report6_cell_inputs.sha256"
    check_sha(inputs, SOURCE_MANIFEST_SHA)
    if (source / "SOURCE_COMMIT").read_text(encoding="utf-8").strip() != SOURCE_COMMIT:
        # The saved error labels the source ZIP. Its SOURCE_COMMIT must match the expected revision.
        raise RuntimeError("L1d 소스 커밋 불일치")
    for line in inputs.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        check_sha(source / relative(name), digest)
    return {"source_commit": SOURCE_COMMIT, "source_manifest_sha256": SOURCE_MANIFEST_SHA}


def write_python_launcher(root: Path, deps: Path) -> Path:
    # 두 launcher는 Colab 커널의 CPython을 함께 쓴다.
    executable = root / "python"
    contents = (
        "#!/bin/sh\n"
        f"export PYTHONPATH={shlex.quote(str(deps))}\n"
        "export PYTHONNOUSERSITE=1\n"
        f"exec {shlex.quote(sys.executable)} \"$@\"\n"
    )
    with executable.open("x", encoding="utf-8") as stream:
        stream.write(contents)
    executable.chmod(0o700)
    return executable


def install_role(source: Path, root: Path, role: str) -> tuple[Path, Path]:
    root.mkdir()
    deps = root / "packages"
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
    launcher = write_python_launcher(root, deps)
    cuda_expected = role == "train"
    check = (
        "import json,platform,sys,torch,torchvision,transformers; "
        f"assert torch.__version__.split('+')[0] == '{torch_build.split('+')[0]}'; "
        f"assert torch.cuda.is_available() is {cuda_expected}; "
        "print(json.dumps({'python':platform.python_version(),'executable':sys.executable,"
        "'torch':torch.__version__,'torchvision':torchvision.__version__,"
        "'transformers':transformers.__version__,'torch_cuda':torch.version.cuda,"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
        "'bf16':torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None},sort_keys=True))"
    )
    result = subprocess.check_output([str(launcher), "-c", check], text=True, timeout=120)
    (root / "python-version.json").write_text(result, encoding="utf-8")
    print(result.strip(), flush=True)
    return launcher, deps


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def lfs_pointer(digest: str, size: int) -> bytes:
    return (f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\n"
            f"size {size}\n").encode("ascii")


def checked_snapshot_file(path: Path, entry: dict) -> dict:
    size = entry["bytes"]
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise RuntimeError(f"Qwen 파일 크기 불일치: {entry['path']}")
    content_sha = sha256(path)
    if content_sha != entry["sha256"]:
        raise RuntimeError(f"Qwen 원본 SHA 불일치: {entry['path']}")
    if entry["git_storage"] == "lfs":
        actual_blob = blob_sha1(lfs_pointer(content_sha, size))
    elif entry["git_storage"] == "blob":
        raw = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                raw.update(chunk)
        actual_blob = raw.hexdigest()
    else:
        raise RuntimeError("승인 목록의 Git 저장 방식 불일치")
    if actual_blob != entry["git_blob_sha1"]:
        raise RuntimeError(f"Qwen 승인 Git blob SHA-1 불일치: {entry['path']}")
    return {"bytes": size, "sha256": content_sha, "git_blob_sha1": actual_blob}


def qwen_snapshot(source: Path) -> Path:
    path = source / "configs/llm/approvals/text35_2b.json"
    check_sha(path, APPROVAL_SHA)
    policy = json.loads(path.read_bytes())
    if (policy["approved"] is not True or policy["destination"] != "colab_only"
            or policy["gate_sha256"] != MODEL_GATE
            or (policy["model_id"], policy["revision"]) != (MODEL_ID, MODEL_REV)
            or sum(item["bytes"] for item in policy["files"]) != policy["total_bytes"]):
        raise RuntimeError("고정 Qwen 승인 목록 불일치")
    model_home = CONTENT / "hf"
    model_home.mkdir(exist_ok=True)
    target = model_home / ("qwen3.5-2b-" + MODEL_REV)
    if target.exists():
        raise FileExistsError(f"기존 Qwen snapshot을 덮어쓸 수 없음: {target}")
    stage_root = Path(tempfile.mkdtemp(prefix="qwen3-staging-", dir=model_home))
    verified = {}
    for entry in policy["files"]:
        name = str(relative(entry["path"]))
        if name in verified:
            raise RuntimeError("Qwen 승인 파일 중복")
        destination = stage_root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{quote(name, safe='/')}"
        seen = 0
        with urlopen(url, timeout=75) as response, destination.open("xb") as stream:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                seen += len(chunk)
                if seen > entry["bytes"]:
                    raise RuntimeError(f"Qwen 파일 승인 크기 초과: {name}")
                stream.write(chunk)
        verified[name] = checked_snapshot_file(destination, entry)
        announce("QWEN_FILE_" + re.sub(r"[^A-Za-z0-9_-]", "_", name))
    record(stage_root / "RECEIPT.json", {"model_id": MODEL_ID, "revision": MODEL_REV,
                                       "approval_sha256": APPROVAL_SHA, "received_at": now(),
                                       "files": verified})
    if target.exists():
        raise FileExistsError("기존 Qwen snapshot이 생김")
    stage_root.rename(target)
    return target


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
    required = {"TRAINING.json", "QUANTIZATION.json", "PROMPT.json", "gguf/model-Q4_K_M.gguf"}
    if not required <= entries.keys() or actual != entries.keys() | {sums.name}:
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
    record(destination / "L1d3_BOOTSTRAP.json", provenance)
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
        working = Path(tempfile.mkdtemp(prefix="nova508-l1d3-", dir=CONTENT))
        source, data = working / "source", working / "data"
        unpack(INPUTS / SOURCE_ZIP, source)
        unpack(INPUTS / DATA_ZIP, data, {"DATASET.json", "train.jsonl", "validation.jsonl"})
        source_info = prepare_source(source)
        check_sha(data / "DATASET.json", DATASET_SHA)
        dataset = json.loads((data / "DATASET.json").read_bytes())
        if dataset.get("rehearsal") is not True:
            # This saved error refers to DATASET.json from the rehearsal data ZIP.
            raise RuntimeError("L1b 리허설 데이터 원장이 필요함")
        for name, pin in dataset["files"].items():
            check_sha(data / relative(name), pin)

        stage = announce("ENV_TRAIN")
        training_python, _ = install_role(source, working / "train", "train")
        stage = announce("ENV_CONVERT")
        converter_python, converter_deps = install_role(source, working / "convert", "convert")
        stage = announce("QWEN_SNAPSHOT")
        snapshot = qwen_snapshot(source)
        stage = announce("QUANTIZER_CPU")
        runtime, quantizer = build_quantizer(source, working, converter_deps)

        stage = announce("RUN_CONFIG")
        settings = json.loads((source / "configs/llm/report6_run_config.example.json").read_bytes())
        settings.update(run_id=RUN_ID, source_commit=source_info["source_commit"],
                        source_manifest_sha256=source_info["source_manifest_sha256"],
                        dataset_manifest=str(data / "DATASET.json"), dataset_sha256=DATASET_SHA,
                        snapshot=str(snapshot), snapshot_receipt_sha256=sha256(snapshot / "RECEIPT.json"),
                        base_approval_sha256=APPROVAL_SHA, runtime_approval_sha256=RUNTIME_APPROVAL_SHA,
                        runtime_source=str(runtime), quantizer=str(quantizer),
                        quantizer_sha256=sha256(quantizer), converter_python=str(converter_python),
                        budget_seconds=SFT_BUDGET_SECONDS)
        config = working / "RUN_CONFIG.json"
        record(config, settings)
        stage = announce("SFT_MERGE_QUANTIZE")
        launch_cell(source, training_python, config)
        stage = announce("VERIFY_AND_PUBLISH")
        provenance = {**source_info, "source_zip_sha256": SOURCE_SHA, "data_zip_sha256": DATA_SHA,
                      "dataset_sha256": DATASET_SHA, "qwen_revision": MODEL_REV,
                      "qwen_receipt_sha256": settings["snapshot_receipt_sha256"],
                      "runtime_revision": RUNTIME_REV, "quantizer_sha256": settings["quantizer_sha256"],
                      "run_config_sha256": sha256(config), "python": platform.python_version(),
                      "python_executable": sys.executable, "published_at": now()}
        publish(RUN, DRIVE_RUN, working, provenance)
        announce("DONE")
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        reason = str(exc).replace("\n", " ")[:1200]
        print(f"L1_ERR {stage} {type(exc).__name__}: {reason}", flush=True)
        return


if __name__ == "__main__":
    main()

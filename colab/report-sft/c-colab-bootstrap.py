"""Colab A100의 리허설 SFT 전체 셀. 공용 Drive 마운트는 기존 인증을 쓴다."""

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
RUN_ID = "rehearsal-20261130a"
RUN = CONTENT / "nova508_l1" / RUN_ID
DRIVE_RUN = PROJECT / RUN_ID
SOURCE_ZIP = "L1_SOURCE_83734fd.zip"
DATA_ZIP = "L1b_DATA_20261130.zip"
SOURCE_SHA = "b147589d14d3ed18b252a8238b0c4ba42148b31b9def9a963496c343b5287518"
DATA_SHA = "73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408"
DATASET_SHA = "77aae80b8406007be250009827e9a3c7a695cba3ff3a6788ba89576c4f1c6bcd"
BASE_COMMIT = "83734fd92d8d5c4bd9f14215b5a3160993805e30"
OVERLAY_COMMIT = "a0710bcf37426a67138cb80ee2c4b6c1a79a1d62"
BASE_WORKER_SHA = "0111a8317ef92d110e039100e3c2093f4ad09d855fe6e208638ee0ac409c32ad"
OVERLAY_WORKER_SHA = "f79cb0d7e19b5636f3df511ce80739d7f41288f658f5a4b937d0ab89fe284229"
BASE_INPUTS_SHA = "02b0372db61d4a92da55de4455383eb8da08fb3db5c9ae6eb41cebd06ac1cbf5"
OVERLAY_INPUTS_SHA = "04f0002779033d1bea97cf9d8810d872ea9a036945fb401983245c31afbdc160"
APPROVAL_SHA = "4df6047ab75760ab711b21749029ab93d8c65d82e6346b384581b8bd419ca722"
RUNTIME_APPROVAL_SHA = "29b44486409cd6f120d6447d30a6984625f91520d7173b3b49878400a919b98c"
RUNTIME_REV = "cf659f240b232e15700b1721bbb43c1d973c52e9"
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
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
    # L1 in the saved paths and messages refers to this Report6 rehearsal workflow.
    worker = source / "llm/report6_sft.py"
    inputs = source / "configs/llm/report6_cell_inputs.sha256"
    marker = source / "SOURCE_COMMIT"
    if marker.read_text(encoding="utf-8").strip() != BASE_COMMIT:
        raise RuntimeError("초기 L1b 소스 commit 불일치")
    check_sha(worker, BASE_WORKER_SHA)
    check_sha(inputs, BASE_INPUTS_SHA)
    # 시작 단계에서 ZIP을 검증하고 푼다. 여기서는 학습 코드의 Python 3.12 허용
    # 조건을 패치하고 목록의 지문을 갱신한다. 두 파일이 후속 커밋의
    # 고정 SHA-256과 일치해야 소스 커밋 표지를 갱신한다.
    old = (
        '    if sys.version_info[:2] != (3, 11):\n'
        '        raise GateError("L1 학습 worker는 Python 3.11 필요")\n'
    ).encode("utf-8")
    new = (
        '    if sys.version_info[:2] not in ((3, 11), (3, 12)):\n'
        '        raise GateError("L1 학습 worker는 Colab 기본 Python 3.11 또는 3.12 필요")\n'
    ).encode("utf-8")
    value = worker.read_bytes()
    if value.count(old) != 1:
        raise RuntimeError("기본 Python 호환 변경 문맥 불일치")
    worker.write_bytes(value.replace(old, new))
    check_sha(worker, OVERLAY_WORKER_SHA)
    value = inputs.read_text(encoding="utf-8")
    if value.count(BASE_WORKER_SHA) != 1:
        raise RuntimeError("L1 worker 소스 원장 항목 불일치")
    inputs.write_text(value.replace(BASE_WORKER_SHA, OVERLAY_WORKER_SHA), encoding="utf-8")
    check_sha(inputs, OVERLAY_INPUTS_SHA)
    marker.write_text(OVERLAY_COMMIT + "\n", encoding="utf-8")
    for line in inputs.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        check_sha(source / relative(name), digest)
    return {"base_source_commit": BASE_COMMIT, "source_commit": OVERLAY_COMMIT,
            "source_manifest_sha256": OVERLAY_INPUTS_SHA}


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
    requirements = source / "llm" / f"requirements-{role}.txt"
    index = "cu124" if role == "colab" else "cpu"
    torch_build = "2.6.0+cu124" if role == "colab" else "2.11.0+cpu"
    package_pins = [line for line in requirements.read_text(encoding="utf-8").splitlines()
                    if line and not line.startswith(("#", "torch=="))]
    cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
           "--no-input", "--no-cache-dir", "--ignore-installed", "--only-binary=:all:",
           "--target", str(deps), "--report", str(root / "pip-report.json"),
           "--index-url", "https://pypi.org/simple",
           "--extra-index-url", f"https://download.pytorch.org/whl/{index}",
           f"torch=={torch_build}", *package_pins]
    subprocess.run(cmd, check=True, timeout=2700)
    launcher = write_python_launcher(root, deps)
    cuda_expected = role == "colab"
    check = (
        "import json,platform,sys,torch; "
        f"assert torch.__version__.split('+')[0] == '{torch_build.split('+')[0]}'; "
        f"assert torch.cuda.is_available() is {cuda_expected}; "
        "print(json.dumps({'python':platform.python_version(),'executable':sys.executable,"
        "'torch':torch.__version__,'torch_cuda':torch.version.cuda},sort_keys=True))"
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
    if "sha256" in entry:
        if content_sha != entry["sha256"]:
            raise RuntimeError(f"Qwen LFS 원본 SHA 불일치: {entry['path']}")
        actual_blob = blob_sha1(lfs_pointer(content_sha, size))
    else:
        raw = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                raw.update(chunk)
        actual_blob = raw.hexdigest()
    if actual_blob != entry["git_blob_sha1"]:
        raise RuntimeError(f"Qwen 승인 Git blob SHA-1 불일치: {entry['path']}")
    return {"bytes": size, "sha256": content_sha, "git_blob_sha1": actual_blob}


def qwen_snapshot(source: Path) -> Path:
    path = source / "configs/llm/approvals/text17b.json"
    check_sha(path, APPROVAL_SHA)
    policy = json.loads(path.read_bytes())
    if (policy["approved"] is not True or policy["destination"] != "colab_only"
            or (policy["model_id"], policy["revision"]) != (MODEL_ID, MODEL_REV)
            or sum(item["bytes"] for item in policy["files"]) != policy["total_bytes"]):
        raise RuntimeError("고정 Qwen 승인 목록 불일치")
    model_home = CONTENT / "hf"
    model_home.mkdir(exist_ok=True)
    target = model_home / ("qwen3-1.7b-" + MODEL_REV)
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
    policy_path = source / "configs/llm/approvals/runtime.json"
    check_sha(policy_path, RUNTIME_APPROVAL_SHA)
    policy = json.loads(policy_path.read_bytes())
    upstream = "https://github.com/ggml-org/llama.cpp.git"
    if (policy["repository"], policy["revision"]) != (upstream, RUNTIME_REV):
        raise RuntimeError("승인된 llama.cpp 소스 지문 불일치")
    checkout, build = working / "llama.cpp", working / "quantizer-build"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q"], check=True, timeout=30)
    subprocess.run([*git, "fetch", "--quiet", "--depth=1", upstream, RUNTIME_REV],
                   check=True, timeout=900)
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
        "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_COMMON=ON", "-DLLAMA_BUILD_TOOLS=ON",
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
    record(destination / "L1c_BOOTSTRAP.json", provenance)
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
        if (sys.platform != "linux" or sys.version_info[:2] not in ((3, 11), (3, 12))
                or not os.environ.get("COLAB_RELEASE_TAG") or not CONTENT.is_dir()):
            raise RuntimeError("Colab 기본 Python 3.11/3.12 런타임이 필요함")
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
        working = Path(tempfile.mkdtemp(prefix="nova508-l1c-", dir=CONTENT))
        source, data = working / "source", working / "data"
        unpack(INPUTS / SOURCE_ZIP, source)
        unpack(INPUTS / DATA_ZIP, data, {"DATASET.json", "train.jsonl", "validation.jsonl"})
        source_info = prepare_source(source)
        check_sha(data / "DATASET.json", DATASET_SHA)
        dataset = json.loads((data / "DATASET.json").read_bytes())
        if dataset.get("rehearsal") is not True:
            raise RuntimeError("L1b 리허설 데이터 원장이 필요함")
        for name, pin in dataset["files"].items():
            check_sha(data / relative(name), pin)

        stage = announce("ENV_TRAIN")
        training_python, _ = install_role(source, working / "train", "colab")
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
    except Exception as exc:
        reason = str(exc).replace("\n", " ")[:1200]
        print(f"L1_ERR {stage} {type(exc).__name__}: {reason}", flush=True)
        raise


if __name__ == "__main__":
    main()

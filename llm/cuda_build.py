"""T4 전용 자체 빌드와 불변 Drive 캐시. 외부 바이너리 수신 경로는 없다."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import uuid
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json

OPTIONS = [
    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75",
    "-DGGML_NATIVE=OFF", "-DGGML_CUDA=ON", "-DGGML_CUDA_FA=OFF",
    "-DGGML_CUDA_FA_ALL_QUANTS=OFF", "-DGGML_CUDA_FA_QUANTS=f16-f16",
    "-DGGML_CUDA_NCCL=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DGGML_BACKEND_DL=OFF",
    "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_EXAMPLES=ON", "-DLLAMA_BUILD_TOOLS=ON",
]
TARGETS = ["llama-quantize", "llama-completion", "llama-embedding"]
FILES = ["CMakeCache.txt", *["bin/" + name for name in TARGETS]]
BUILD_TIMEOUT = 7200
NOTEBOOK_TIMEOUT = 21600
CACHE_DIRECTORY = "runtime-cache-rev3"
MAX_FILE_BYTES = 2_000_000_000


def build_policy() -> dict:
    return {"revision": 3, "cmake_options": list(OPTIONS), "targets": list(TARGETS),
            "parallelism": "nproc", "build_timeout_seconds": BUILD_TIMEOUT,
            "notebook_timeout_seconds": NOTEBOOK_TIMEOUT,
            "cache_directory": CACHE_DIRECTORY, "prebuilt_download": False,
            "cache_origin": "approved_source_built_in_colab_only"}


def cache_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def logged_process(command: list[str], log: Path, *, cwd: Path, env: dict, timeout: int) -> None:
    with (log.open("xb") as output,
          subprocess.Popen(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                           start_new_session=True) as process):
        try:
            returncode = process.wait(timeout=timeout)
        except BaseException:
            # cmake만 종료하고 nvcc/make를 남기지 않는다.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def check_config(text: str) -> None:
    values = {}
    for line in text.splitlines():
        if "=" in line and ":" in line and not line.startswith(("//", "#")):
            name, value = line.split("=", 1)
            values[name.split(":", 1)[0]] = value
    expected = {option[2:].split("=", 1)[0]: option.split("=", 1)[1] for option in OPTIONS}
    if any(values.get(name) != value for name, value in expected.items()):
        raise GateError("T4/FA/static 빌드 설정이 고정 정책과 다름")


def _regular(path: Path, maximum: int = MAX_FILE_BYTES) -> None:
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= maximum:
        raise GateError("캐시 파일 형식/크기 오류")


def _copy_new(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as read, destination.open("xb") as write:
        shutil.copyfileobj(read, write)
    if file_sha256(source) != file_sha256(destination):
        raise GateError("캐시 복사 후 해시 불일치")


def verify_cache(folder: Path, identity: dict) -> dict:
    """완료 표식·정책/도구 체인·목록·전 바이트를 검증한 뒤에만 실행 가능하다."""
    if folder.is_symlink() or not folder.is_dir() or (folder / "bin").is_symlink():
        raise GateError("캐시 디렉터리 형식 오류")
    ready, manifest = folder / "READY.json", folder / "MANIFEST.json"
    _regular(ready, 4096)
    _regular(manifest, 100_000)
    marker = json.loads(ready.read_text())
    if marker != {"manifest_sha256": file_sha256(manifest), "key": cache_key(identity)}:
        raise GateError("캐시 완료 표식/manifest 해시 불일치")
    doc = json.loads(manifest.read_text())
    if (not isinstance(doc, dict) or not isinstance(doc.get("files"), dict)
            or doc.get("schema_version") != "nova508.llm.self-built-cache.v1"
            or doc.get("identity") != identity or set(doc.get("files", {})) != set(FILES)):
        raise GateError("자체 빌드 캐시 출처/도구 체인/파일 목록 불일치")
    for name in FILES:
        item, path = doc["files"][name], folder / name
        _regular(path)
        if item != {"bytes": path.stat().st_size, "sha256": file_sha256(path)}:
            raise GateError("캐시 산출물 크기/sha256 불일치")
    check_config((folder / "CMakeCache.txt").read_text())
    return doc


def restore_cache(folder: Path, destination: Path, identity: dict) -> dict:
    doc = verify_cache(folder, identity)
    destination.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        _copy_new(folder / name, destination / name)
        if name.startswith("bin/"):
            os.chmod(destination / name, 0o755)
    return doc


def save_cache(build: Path, cache_root: Path, identity: dict, run_id: str) -> Path:
    """검증된 자체 빌드만 새 폴더로 복사, 완료 표식은 마지막에 기록한다."""
    check_config((build / "CMakeCache.txt").read_text())
    if cache_root.is_symlink():
        raise GateError("캐시 루트 심볼릭 링크 금지")
    cache_root.mkdir(parents=True, exist_ok=True)
    folder = cache_root / (cache_key(identity) + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(exist_ok=False)
    records = {}
    for name in FILES:
        _regular(build / name)
        _copy_new(build / name, folder / name)
        records[name] = {"bytes": (folder / name).stat().st_size,
                         "sha256": file_sha256(folder / name)}
    write_new_json(folder / "MANIFEST.json", {
        "schema_version": "nova508.llm.self-built-cache.v1", "identity": identity,
        "origin_run": run_id, "files": records,
    })
    write_new_json(folder / "READY.json", {
        "manifest_sha256": file_sha256(folder / "MANIFEST.json"), "key": cache_key(identity),
    })
    verify_cache(folder, identity)
    return folder

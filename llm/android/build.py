"""승인된 소스 checkout과 로컬 NDK/CMake만으로 Android CLI를 빌드한다.

SDK 설치·라이선스 수락·소스 다운로드·앱 파일 변경을 수행하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from llm.approval import GATE_SHA256, GateError, file_sha256, write_new_json


def checked_runtime(approval: Path, digest: str, source: Path, *,
                    gate_sha256: str = GATE_SHA256) -> dict:
    if file_sha256(approval) != digest:
        raise GateError("runtime 승인 기록 해시 불일치")
    doc = json.loads(approval.read_text())
    if (doc.get("schema_version") != "nova508.llm.runtime-approval.v1"
            or doc.get("gate_sha256") != gate_sha256
            or doc.get("repository") != "https://github.com/ggml-org/llama.cpp.git"):
        raise GateError("승인된 runtime이 아님")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True)
    if revision != doc["revision"] or dirty:
        raise GateError("runtime checkout revision/작업 파일 불일치")
    if file_sha256(source / "LICENSE") != doc["license"]["sha256"]:
        raise GateError("runtime 라이선스 불일치")
    return doc


def build_commands(source: Path, out: Path, ndk: Path, cmake: Path) -> list[list[str]]:
    toolchain = ndk / "build/cmake/android.toolchain.cmake"
    if not toolchain.is_file() or not cmake.is_file() or not os.access(cmake, os.X_OK):
        raise GateError("NDK toolchain과 실행 가능한 CMake가 필요함")
    return [
        [str(cmake), "-S", str(source), "-B", str(out),
         f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", "-DANDROID_ABI=arm64-v8a",
         "-DANDROID_PLATFORM=android-28", "-DCMAKE_BUILD_TYPE=Release",
         "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DLLAMA_OPENSSL=OFF",
         "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF",
         "-DLLAMA_BUILD_EXAMPLES=ON", "-DLLAMA_BUILD_TOOLS=ON"],
        [str(cmake), "--build", str(out), "--config", "Release", "-j", "2",
         "--target", "llama-completion", "llama-embedding"],
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Android 합성 gate용 CLI 빌드")
    for name in ("source", "out", "ndk", "cmake", "approval"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    runtime = checked_runtime(args.approval, args.sha256, args.source)
    commands = build_commands(args.source.resolve(), args.out.resolve(), args.ndk.resolve(),
                              args.cmake.resolve())
    if not args.execute:
        print(json.dumps({"commands": commands, "status": "plan_only"}, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    for command in commands:
        subprocess.run(command, check=True, timeout=900)
    binaries = {}
    for name in ("llama-completion", "llama-embedding"):
        path = args.out / "bin" / name
        if not path.is_file():
            raise GateError("빌드 산출물 누락")
        binaries[name] = file_sha256(path)
    write_new_json(args.out / "ANDROID_BUILD.json", {
        "scope": "android_cli_not_app_integration_not_phone_measurement",
        "runtime_revision": runtime["revision"], "runtime_approval_sha256": args.sha256,
        "abi": "arm64-v8a", "commands": commands, "binaries": binaries,
        "ndk_source_properties_sha256": file_sha256(args.ndk / "source.properties"),
        "cmake_sha256": file_sha256(args.cmake),
    })


if __name__ == "__main__":
    main()

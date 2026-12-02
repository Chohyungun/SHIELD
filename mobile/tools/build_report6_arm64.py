"""Cross-compile the Report6 Android CLI and shared library with an NDK and a verified llama.cpp archive."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

from stage_report6_assets import check_elf

PROFILE = Path(__file__).resolve().parents[1] / "app/src/demo/assets/report6-profile.json"
# SHA-256 of the GitHub codeload archive for the runtime commit.
SOURCE_SHA256 = "00fe7d900aac2906edb7fee0a11c7255709f72c022ac1ba54a58984562eaf60c"
ADAPTER_SHA256 = {
    "CMakeLists.txt": "008861a23ff4a8f17cdb84a35c6410544d2357ec756d1b52e1be3522149810fe",
    "report6_native.cpp": "4e9237eeb3a1173d6f8f20ee819a0e9b39091d4004772bc09d672c785e7e4746",
    "report6_native.h": "96b10461512e9d099dcce2bc5a419c2324b90d310ec80ef2d5016ffd663a8629",
    "report6_cli.cpp": "c55a759d2f48ef3be71ecd039506c10e71126a6c6efde95b03a8c545965f0350",
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _adapter_sources(repo, revision, *, experimental=False):
    git = ["git", "--no-replace-objects", "-C", repo]
    commit = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"], text=True
    ).strip()
    directory = "llm/android" if experimental else "mobile/tools/report6_adapter"
    sources = {}
    for name, expected in ADAPTER_SHA256.items():
        raw = subprocess.check_output([*git, "cat-file", "blob", f"{commit}:{directory}/{name}"])
        if not raw:
            raise ValueError(f"Empty Android adapter source: {name}")
        if not experimental and hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Android adapter source SHA-256 mismatch: {name}")
        sources[name] = raw
    return commit, sources


def build(args):
    profile = json.loads(PROFILE.read_text())
    runtime_revision = profile["runtime_revision"]
    if sha(args.source_archive) != SOURCE_SHA256:
        raise ValueError("runtime source archive SHA-256 mismatch")
    ndk = args.ndk.resolve()
    toolchain = ndk / "build/cmake/android.toolchain.cmake"
    if not toolchain.is_file() or not (ndk / "source.properties").is_file():
        raise ValueError("Android NDK toolchain required")

    revision = getattr(args, "adapter_revision", None)
    experimental = getattr(args, "experimental_adapter", False)
    if experimental and not revision:
        raise ValueError("--experimental-adapter requires --adapter-revision")
    adapter_commit, sources = _adapter_sources(args.adapter_repo, revision or "HEAD", experimental=experimental)
    if args.metrics:
        sources["report6_cli.cpp"] = Path(__file__).with_name("report6_cli_metrics.cpp").read_bytes()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    adapter = out / "adapter"
    adapter.mkdir()
    for name, raw in sources.items():
        (adapter / name).write_bytes(raw)
    with tarfile.open(args.source_archive, "r:gz") as archive:
        archive.extractall(out, filter="data")
    src = out / ("llama.cpp-" + runtime_revision)
    if not (src / "src/models/qwen35.cpp").is_file():
        raise ValueError("pinned Qwen3.5 runtime source missing")
    build_dir = out / "build"
    subprocess.run([args.cmake, "-S", adapter, "-B", build_dir, "-G", "Ninja",
                    f"-DLLAMA_SOURCE={src}", f"-DLLAMA_REVISION={runtime_revision}",
                    f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-28", "-DANDROID_STL=c++_static", "-DCMAKE_BUILD_TYPE=Release",
                    "-DGGML_OPENMP=OFF", "-DGGML_BLAS=OFF", "-DGGML_CPU_KLEIDIAI=OFF", "-DGGML_CCACHE=OFF",
                    "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DLLAMA_BUILD_MTMD=OFF",
                    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"], check=True)
    subprocess.run([args.cmake, "--build", build_dir, "--target", "nova508-report6",
                    "--parallel", str(args.jobs)], check=True)
    results = out / "arm64-v8a"
    results.mkdir()
    receipt = {"runtime_revision": runtime_revision, "source_archive_sha256": SOURCE_SHA256,
               "adapter_commit": adapter_commit, "ndk_properties": (ndk/"source.properties").read_text().strip(),
               "android_abi": "arm64-v8a", "android_api": 28, "files": {}}
    if args.metrics:
        receipt["cli_source_sha256"] = sha(adapter / "report6_cli.cpp")
    if experimental:
        receipt["experimental_adapter"] = True
    toolsets = list((ndk / "toolchains/llvm/prebuilt").glob("*/bin/llvm-readelf"))
    readelf, = toolsets
    for name, executable in [("nova508-report6", True), ("libnova508_report6.so", False)]:
        original, = build_dir.rglob(name)
        target = results / name
        shutil.copy2(original, target)
        subprocess.run([readelf.with_name("llvm-strip"), "--strip-unneeded", target], check=True)
        check_elf(target, executable=executable)
        dynamic = subprocess.check_output([readelf, "-d", target], text=True)
        needed = set(re.findall(r"Shared library: \[(.*?)\]", dynamic))
        system_libs = {"libc.so", "libdl.so", "libm.so", "liblog.so", "libandroid.so"}
        if executable:
            if "libnova508_report6.so" not in needed:
                raise ValueError("CLI must load the packaged native library")
            needed.remove("libnova508_report6.so")
        if needed - system_libs:
            raise ValueError(f"Unpackaged runtime dependencies: {sorted(needed - system_libs)}")
        receipt["files"][name] = sha(target)
    (results / "BUILD.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter-repo", "source-archive", "ndk", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter-revision", help="Git revision in the adapter checkout (default: HEAD for pinned sources)")
    parser.add_argument("--experimental-adapter", action="store_true",
                        help="build llm/android from an explicitly supplied --adapter-revision")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parsed = parser.parse_args()
    if parsed.jobs < 1:
        parser.error("--jobs must be positive")
    build(parsed)

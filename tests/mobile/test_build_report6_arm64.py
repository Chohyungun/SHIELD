import hashlib
import importlib
import json
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest


ADAPTER_COMMIT = "1" * 40
ADAPTER_FILES = ("CMakeLists.txt", "report6_native.cpp", "report6_native.h", "report6_cli.cpp")


@pytest.fixture
def host_build(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("mobile/tools").resolve()))
    builder = importlib.import_module("build_report6_arm64")
    runtime = json.loads(builder.PROFILE.read_text())["runtime_revision"]
    archive_path = tmp_path / "runtime.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        source = b"// runtime source\n"
        info = tarfile.TarInfo(f"llama.cpp-{runtime}/src/models/qwen35.cpp")
        info.size = len(source)
        archive.addfile(info, BytesIO(source))
    monkeypatch.setattr(builder, "SOURCE_SHA256", builder.sha(archive_path))
    ndk = tmp_path / "ndk"
    toolchain = ndk / "build/cmake/android.toolchain.cmake"
    toolchain.parent.mkdir(parents=True)
    toolchain.touch()
    (ndk / "source.properties").write_text("Pkg.Revision = 27\n")
    readelf = ndk / "toolchains/llvm/prebuilt/test/bin/llvm-readelf"
    readelf.parent.mkdir(parents=True)
    readelf.touch()
    args = SimpleNamespace(adapter_repo=tmp_path / "repo", source_archive=archive_path, ndk=ndk,
                           out=tmp_path / "new" / "output", cmake="cmake", jobs=1, metrics=False)
    return builder, args


@pytest.mark.parametrize(("experimental", "metrics"), [(False, False), (False, True), (True, False)])
def test_build_records_resolved_revision_and_reads_sources_before_output(
    host_build, monkeypatch, experimental, metrics,
):
    builder, args = host_build
    args.metrics = metrics
    revision = "candidate-tag" if experimental else "HEAD"
    if experimental:
        args.experimental_adapter = True
        args.adapter_revision = revision
    source_dir = "llm/android" if experimental else "mobile/tools/report6_adapter"
    requested = []
    runtime = json.loads(builder.PROFILE.read_text())["runtime_revision"]
    configured = []

    def check_output(command, *, text=False):
        if command[0] == "git":
            assert not args.out.parent.exists()
            assert command[1:4] == ["--no-replace-objects", "-C", args.adapter_repo]
            if command[4] == "rev-parse":
                assert command[-1] == f"{revision}^{{commit}}"
                assert text
                return ADAPTER_COMMIT + "\n"
            operation, kind, spec = command[4:]
            commit, name = spec.split(f":{source_dir}/")
            assert (operation, kind, commit) == ("cat-file", "blob", ADAPTER_COMMIT)
            requested.append(name)
            return (Path(source_dir) / name).read_bytes()
        if command[-1].name == "nova508-report6":
            return "Shared library: [libnova508_report6.so]"
        return "Shared library: [libc.so]"

    def run(command, *, check):
        if command[1] == "-S":
            configured.append(command)
        if command[1] == "--build":
            command[2].mkdir()
            for name in ("nova508-report6", "libnova508_report6.so"):
                (command[2] / name).write_bytes(name.encode())

    monkeypatch.setattr(subprocess, "check_output", check_output)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(builder, "check_elf", lambda *args, **kwargs: None)
    builder.build(args)

    assert requested == list(ADAPTER_FILES)
    receipt = json.loads((args.out / "arm64-v8a/BUILD.json").read_text())
    assert receipt["adapter_commit"] == ADAPTER_COMMIT
    assert receipt["runtime_revision"] == runtime
    assert len(configured) == 1
    assert f"-DLLAMA_REVISION={runtime}" in configured[0]
    assert receipt.get("experimental_adapter", False) is experimental
    cli_source = (args.out / "adapter/report6_cli.cpp").read_bytes()
    if metrics:
        assert cli_source == Path("mobile/tools/report6_cli_metrics.cpp").read_bytes()
        assert receipt["cli_source_sha256"] == hashlib.sha256(cli_source).hexdigest()
    else:
        assert cli_source == (Path(source_dir) / "report6_cli.cpp").read_bytes()
        assert "cli_source_sha256" not in receipt


@pytest.mark.parametrize("missing", ["revision", "report6_cli.cpp"])
def test_missing_adapter_input_leaves_no_output(host_build, monkeypatch, missing):
    builder, args = host_build

    def check_output(command, *, text=False):
        if command[4] == "rev-parse":
            if missing == "revision":
                raise subprocess.CalledProcessError(128, command)
            return ADAPTER_COMMIT + "\n"
        if command[-1].endswith("/" + missing):
            raise subprocess.CalledProcessError(128, command)
        return (Path("mobile/tools/report6_adapter") / command[-1].rsplit("/", 1)[1]).read_bytes()

    monkeypatch.setattr(subprocess, "check_output", check_output)
    with pytest.raises(subprocess.CalledProcessError):
        builder.build(args)
    assert not args.out.parent.exists()


def test_changed_pinned_source_is_rejected_before_output(host_build, monkeypatch):
    builder, args = host_build

    def check_output(command, *, text=False):
        if command[4] == "rev-parse":
            return ADAPTER_COMMIT + "\n"
        name = command[-1].rsplit("/", 1)[1]
        raw = (Path("mobile/tools/report6_adapter") / name).read_bytes()
        return raw + b"\n" if name == "report6_cli.cpp" else raw

    monkeypatch.setattr(subprocess, "check_output", check_output)
    with pytest.raises(ValueError, match="SHA-256 mismatch: report6_cli.cpp"):
        builder.build(args)
    assert not args.out.parent.exists()


def test_experimental_adapter_requires_explicit_revision(host_build):
    builder, args = host_build
    args.experimental_adapter = True
    with pytest.raises(ValueError, match="requires --adapter-revision"):
        builder.build(args)
    assert not args.out.parent.exists()

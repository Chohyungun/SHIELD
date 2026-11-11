import json
import os
import subprocess
import sys
import time

import pytest

from llm.approval import GateError, file_sha256
from llm.cuda_build import (
    FILES,
    OPTIONS,
    cache_key,
    check_config,
    logged_process,
    restore_cache,
    save_cache,
    verify_cache,
)


@pytest.fixture
def own_build(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    text = "\n".join(option[2:].replace("=", ":STRING=", 1) for option in OPTIONS)
    (build / "CMakeCache.txt").write_text(text)
    for name in FILES[1:]:
        path = build / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"synthetic self-built executable: " + name.encode())
    identity = {"runtime_revision": "synthetic-fixed-revision", "toolchain": "synthetic-v1"}
    return build, identity


def test_cache_roundtrip_records_every_hash_and_only_creates_new_folders(tmp_path, own_build):
    build, identity = own_build
    folder = save_cache(build, tmp_path / "drive-cache", identity, "synthetic-run")
    manifest_hash = file_sha256(folder / "MANIFEST.json")
    another = save_cache(build, tmp_path / "drive-cache", identity, "synthetic-run-2")
    assert another != folder
    assert file_sha256(folder / "MANIFEST.json") == manifest_hash
    target = tmp_path / "fresh-vm-build"
    doc = restore_cache(folder, target, identity)
    assert doc["origin_run"] == "synthetic-run"
    assert set(doc["files"]) == set(FILES)
    for name in FILES:
        assert (target / name).read_bytes() == (build / name).read_bytes()
        assert file_sha256(target / name) == doc["files"][name]["sha256"]
    assert os.access(target / FILES[1], os.X_OK)
    with pytest.raises(FileExistsError):
        restore_cache(folder, target, identity)


@pytest.mark.parametrize("damage", ["bytes", "manifest", "incomplete", "identity", "symlink", "path"])
def test_cache_rejects_damage_and_incompatible_toolchain_before_restore(tmp_path, own_build, damage):
    build, identity = own_build
    folder = save_cache(build, tmp_path / "drive-cache", identity, "synthetic-run")
    if damage == "bytes":
        (folder / FILES[1]).write_bytes(b"untrusted replaced binary")
    elif damage == "manifest":
        (folder / "MANIFEST.json").write_text("{}")
    elif damage == "incomplete":
        (folder / "READY.json").unlink()
    elif damage == "identity":
        identity = {**identity, "toolchain": "synthetic-v2"}
    elif damage == "symlink":
        path = folder / FILES[1]
        path.unlink()
        path.symlink_to(build / FILES[1])
    else:
        path = folder / "MANIFEST.json"
        doc = json.loads(path.read_text())
        doc["files"]["../../outside"] = doc["files"].pop(FILES[1])
        path.write_text(json.dumps(doc))
        (folder / "READY.json").write_text(json.dumps({
            "manifest_sha256": file_sha256(path), "key": cache_key(identity),
        }))
    destination = tmp_path / "must-not-restore"
    with pytest.raises(GateError):
        restore_cache(folder, destination, identity)
    assert not destination.exists()


@pytest.mark.parametrize("before,after", [("ARCHITECTURES=75", "ARCHITECTURES=80"),
                                          ("GGML_CUDA_FA=OFF", "GGML_CUDA_FA=ON"),
                                          ("BUILD_SHARED_LIBS=OFF", "BUILD_SHARED_LIBS=ON")])
def test_build_config_rejects_wrong_arch_fa_or_uncached_shared_dependencies(before, after):
    text = "\n".join(option[2:] for option in OPTIONS).replace(before, after)
    with pytest.raises(GateError):
        check_config(text.replace("=", ":STRING="))


def test_incompatible_cache_key_is_not_reused(own_build):
    _, identity = own_build
    assert cache_key(identity) != cache_key({**identity, "toolchain": "other"})
    assert cache_key(identity) == cache_key(dict(reversed(list(identity.items()))))


def test_timeout_stops_compiler_children_and_keeps_partial_log(tmp_path):
    marker = tmp_path / "orphan-was-running"
    child = "import pathlib,time; time.sleep(1); pathlib.Path(" + repr(str(marker)) + ").touch()"
    parent = ("import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',"
              + repr(child) + "]); print('compiler child launched',flush=True); time.sleep(10)")
    log = tmp_path / "build.log"
    with pytest.raises(subprocess.TimeoutExpired):
        logged_process([sys.executable, "-c", parent], log, cwd=tmp_path,
                       env=dict(os.environ), timeout=0.5)
    assert "compiler child launched" in log.read_text()
    time.sleep(0.8)
    assert not marker.exists()


def test_failed_build_is_not_published_as_ready(tmp_path, own_build):
    build, identity = own_build
    (build / FILES[-1]).unlink()
    with pytest.raises(GateError):
        save_cache(build, tmp_path / "drive-cache", identity, "failed-build")
    folders = list((tmp_path / "drive-cache").iterdir())
    assert len(folders) == 1 and not (folders[0] / "READY.json").exists()
    with pytest.raises(GateError):
        verify_cache(folders[0], identity)

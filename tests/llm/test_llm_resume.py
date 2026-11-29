import ast
import hashlib
import json
from pathlib import Path

import pytest

from llm.approval import GateError, file_sha256
from llm.build_notebook import create_notebook
from llm.cuda_build import FILES, OPTIONS, cache_key, restore_cache, save_cache
from llm.resume_smoke import (
    PIN_PATHS,
    existing_build,
    existing_environments,
    existing_q4,
    pinned_json,
    run_name,
    validated_cache,
)


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def synthetic_pins():
    return {"run_id": "smoke-20260101T000000Z-01234567",
            "files": dict.fromkeys(PIN_PATHS, "a" * 64), "cache_manifest_sha256": "b" * 64}


@pytest.mark.skip(reason="requires separately issued execution approvals")
def test_resume_notebook_is_self_contained_and_never_mounts_installs_or_builds():
    notebook = create_notebook(Path.cwd(), "synthetic/nova508_work", resume=synthetic_pins(),
                               notebook_name="new-resume.ipynb")
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(cells) == 1 and cells[0]["outputs"] == []
    launcher = "".join(cells[0]["source"])
    program = notebook["metadata"]["nova508_resume"]["program"]
    ast.parse(launcher)
    ast.parse(program)
    digest = hashlib.sha256(program.encode()).hexdigest()
    assert digest in launcher and notebook["metadata"]["nova508_resume"]["program_sha256"] == digest
    for forbidden in ("drive.mount", "pip", "git clone", "cmake --build", "uv venv"):
        assert forbidden not in launcher + program
    # 기존 kernel의 PARAMS/work/GPU_PYTHON을 덮어쓰지 않는다.
    assigned = {n.targets[0].id for n in ast.parse(launcher).body if isinstance(n, ast.Assign)}
    assert "RESUME_PARAMS" in assigned and not assigned & {"PARAMS", "work", "GPU_PYTHON"}


def test_resume_rejects_escape_run_ids_and_changed_pinned_files(tmp_path):
    pins = synthetic_pins()
    with pytest.raises(GateError):
        run_name({**pins, "run_id": "../other"})
    with pytest.raises(GateError):
        run_name({**pins, "files": {}})
    path = tmp_path / "fixed.json"
    write_json(path, {"synthetic": True})
    digest = file_sha256(path)
    assert pinned_json(tmp_path, path.name, digest) == {"synthetic": True}
    write_json(path, {"synthetic": False})
    with pytest.raises(GateError):
        pinned_json(tmp_path, path.name, digest)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(GateError):
        pinned_json(tmp_path, link.name, file_sha256(path))


def test_resume_uses_exact_original_environments_without_installing(tmp_path):
    pins = synthetic_pins()
    old = tmp_path / "runs" / pins["run_id"]
    environment = tmp_path / "code-synthetic"
    gpu, cpu = environment / "gpu-venv/bin/python", environment / "cpu-venv/bin/python"
    for python in (gpu, cpu):
        python.parent.mkdir(parents=True)
        python.write_text("synthetic interpreter")
        python.chmod(0o755)
    write_json(old / "FIXED_INPUTS.json", {"original": True})
    write_json(environment / "FIXED_PARAMS.json", {"original": True})
    write_json(old / "native-logs/cuda-capability.process.json", {"command": [str(gpu)]})
    for name in ("FIXED_INPUTS.json", "native-logs/cuda-capability.process.json"):
        pins["files"][name] = file_sha256(old / name)
    assert existing_environments(old, pins) == (gpu, cpu)
    cpu.unlink()
    with pytest.raises(GateError, match="기존 Python"):
        existing_environments(old, pins)


def test_resume_reuses_the_pinned_rev3_cache_and_rejects_modified_vm_binary(tmp_path):
    build = tmp_path / "old-build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text("\n".join(
        option[2:].replace("=", ":STRING=", 1) for option in OPTIONS))
    for name in FILES[1:]:
        p = build / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"synthetic self-built executable")
    identity = {"runtime_revision": "fixed-source"}
    cache_root = tmp_path / "drive-cache"
    folder = save_cache(build, cache_root, identity, "original-run")
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    digest = file_sha256(folder / "MANIFEST.json")
    docs = {"BUILD_CACHE.json": {"key": cache_key(identity), "folder": folder.name,
                                "manifest_sha256": digest},
            "CUDA_BUILD.json": {"runtime_revision": "fixed-source",
                                "cmake_cache_sha256": file_sha256(build / "CMakeCache.txt"),
                                "binaries_sha256": {Path(name).name: file_sha256(build / name)
                                                    for name in FILES[1:]}}}
    assert validated_cache(cache_root, docs, {"cache_manifest_sha256": digest}, identity)[0] == folder
    assert existing_build(build, manifest)
    fresh = tmp_path / "fresh-vm-build"
    assert not existing_build(fresh, manifest)
    restore_cache(folder, fresh, identity)
    assert existing_build(fresh, manifest)
    (build / FILES[1]).write_bytes(b"changed executable")
    with pytest.raises(GateError):
        existing_build(build, manifest)
    with pytest.raises(GateError):
        validated_cache(cache_root, docs, {"cache_manifest_sha256": "0" * 64}, identity)


def test_reused_q4_is_bound_to_smoke_runtime_quantizer_and_actual_bytes(tmp_path):
    report = tmp_path / "SMOKE.json"
    write_json(report, {"model_id": "synthetic"})
    model = tmp_path / "model-Q4_K_M.gguf"
    model.write_bytes(b"GGUF synthetic model")
    doc = {"schema_version": "nova508.llm.quantization.v1", "quantization": "Q4_K_M",
           "selected": False, "source_smoke_sha256": file_sha256(report),
           "runtime_revision": "fixed", "quantizer_sha256": "c" * 64,
           "files": {model.name: {"bytes": model.stat().st_size, "sha256": file_sha256(model)}}}
    write_json(tmp_path / "QUANTIZATION.json", doc)
    assert existing_q4(tmp_path, report, "fixed", "c" * 64) == doc
    with pytest.raises(GateError):
        existing_q4(tmp_path, report, "other", "c" * 64)
    with pytest.raises(GateError):
        existing_q4(tmp_path, report, "fixed", "d" * 64)
    model.write_bytes(b"GGUF damaged model")
    with pytest.raises(GateError):
        existing_q4(tmp_path, report, "fixed", "c" * 64)


@pytest.mark.skip(reason="requires separately issued execution approvals")
def test_resume_pipeline_skips_download_build_sft_and_preserves_duplicate_failure(tmp_path, monkeypatch):
    import llm.manual_smoke as smoke
    from llm.gate_data import cases

    pins = synthetic_pins()
    vm_runs, drive = tmp_path / "vm/runs", tmp_path / "drive"
    old = vm_runs / pins["run_id"]
    drive_base = drive / "synthetic/nova508_work/llm"
    drive_base.mkdir(parents=True)
    nb = create_notebook(Path.cwd(), "synthetic/nova508_work")
    first = ast.parse("".join(nb["cells"][1]["source"]))
    params = json.loads(ast.literal_eval(next(n for n in first.body if isinstance(n, ast.Assign)).value.args[0]))
    params["resume"] = pins
    build = old / "build"
    for name in FILES:
        path = build / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("GGML_CUDA:BOOL=ON\n" if name == "CMakeCache.txt" else "synthetic binary")
    for tag in ("vl2b", "text17b", "embedding06b"):
        write_json(old / "models" / tag / "RECEIPT.json", {"tag": tag})
        if tag != "embedding06b":
            write_json(old / "sft" / tag / "SMOKE.json", {"merged": [
                {"case_id": case["case_id"], "prompt": "synthetic"} for case in cases("probe")]})
    vector = [1.0] + [0.0] * 1023
    write_json(old / "embedding-reference/EMBEDDING_REFERENCE.json",
               {"vectors": [vector] * 3, "prompts_with_eos": ["synthetic"] * 3})
    q4 = old / "q4/vl2b"
    q4.mkdir(parents=True)
    model = q4 / "model-Q4_K_M.gguf"
    model.write_bytes(b"GGUF synthetic")
    write_json(q4 / "QUANTIZATION.json", {
        "schema_version": "nova508.llm.quantization.v1", "quantization": "Q4_K_M", "selected": False,
        "source_smoke_sha256": file_sha256(old / "sft/vl2b/SMOKE.json"),
        "runtime_revision": params["runtime_revision"],
        "quantizer_sha256": file_sha256(build / "bin/llama-quantize"),
        "files": {model.name: {"bytes": model.stat().st_size, "sha256": file_sha256(model)}}})
    original_bytes = {str(p.relative_to(old)): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    cache = tmp_path / "cache"
    write_json(cache / "MANIFEST.json", {"synthetic": True})
    nvcc = tmp_path / "cuda/bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("synthetic compiler")
    for lib in ("libcudart.so", "libcublas.so", "libcublasLt.so"):
        p = nvcc.parent.parent / "lib64" / lib
        p.parent.mkdir(exist_ok=True)
        p.write_text("synthetic CUDA library")
    monkeypatch.setattr(smoke, "VM_RUNS", vm_runs)
    monkeypatch.setattr(smoke, "DRIVE_MOUNT", drive)
    os_release = tmp_path / "os-release"
    os_release.write_text("synthetic Colab Linux")
    monkeypatch.setattr(smoke, "OS_RELEASE", os_release)
    monkeypatch.setattr(smoke, "require_colab_root", lambda path: path)
    monkeypatch.setattr(smoke.shutil, "which", lambda _: str(nvcc))
    monkeypatch.setattr(smoke, "validate_inputs", lambda *args: {})
    monkeypatch.setattr(smoke, "checked_runtime", lambda *args: {})
    monkeypatch.setattr(smoke, "validated_cache", lambda *args: (cache, {}))
    monkeypatch.setattr(smoke, "existing_build", lambda *args: True)

    def forbidden(*args, **kwargs):
        pytest.fail("재개가 다운로드/재빌드/재학습을 호출함")

    monkeypatch.setattr(smoke, "download", forbidden)
    monkeypatch.setattr(smoke, "restore_cache", forbidden)
    monkeypatch.setattr(smoke, "save_cache", forbidden)
    stages = []

    def stage(command, log, **kwargs):
        stages.append(command)
        log.write_text("synthetic stage log")
        if command[1:3] == ["-m", "llm.quantize"]:
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "model-Q4_K_M.gguf").write_bytes(b"GGUF synthetic text")
            write_json(out / "QUANTIZATION.json", {"synthetic": True})
        elif "--outfile" in command:
            Path(command[command.index("--outfile") + 1]).write_bytes(b"GGUF synthetic F16")
        elif command[0] == str(build / "bin/llama-quantize"):
            Path(command[2]).write_bytes(b"GGUF synthetic embedding")
        elif command[0] == "git":
            pass  # 아래 캐시 미적중 시험의 승인 소스 조회를 mock한다.
        else:
            assert "torch.cuda.is_available" in command[-1]  # 기존 GPU 확인만 허용한다.

    monkeypatch.setattr(smoke, "logged_process", stage)

    def native(command, directory, name, **kwargs):
        stdout, stderr = "synthetic toolchain\n", ""
        if name == "cuda-capability":
            stdout = json.dumps({"name": "Tesla T4", "capability": [7, 5]})
        elif name == "build-nproc":
            stdout = "2\n"
        elif name == "cuda-devices":
            stdout = "CUDA0: Tesla T4\n"
        elif name.startswith(("q4-", "embedding-q4-")):
            assert command[command.index("--log-verbosity") + 1] == "4"
            stderr = "load_tensors: offloaded 29/29 layers to GPU\n"
            if name.startswith("q4-"):
                case = next(c for c in cases("probe") if name.endswith(c["case_id"]))
                stdout = json.dumps(case["answer"], ensure_ascii=False)
                if name == "q4-vl2b-SYN-probe-0":
                    stdout = stdout[:-1] + ',"status":"draft"}'
                stdout += " [end of text]\n"
            else:
                stdout = json.dumps([vector])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (name + ".stdout.txt")).write_text(stdout)
        (directory / (name + ".stderr.txt")).write_text(stderr)
        record = {"returncode": 0, "timed_out": False}
        write_json(directory / (name + ".process.json"), record)
        return record, stdout, stderr

    monkeypatch.setattr(smoke, "captured_process", native)
    smoke.run(params, Path.cwd(), tmp_path / "gpu/python", tmp_path / "cpu/python")
    results = list(drive_base.glob("smoke-*/SUMMARY.json"))
    assert len(results) == 1
    summary = json.loads(results[0].read_text())
    assert summary["resumed_from"] == old.name
    assert summary["cuda_build"]["cache"]["reuse_mode"] == "existing_vm_build"
    assert summary["status"] == "colab_smoke_with_probe_failure_android_pending"
    assert summary["native_output_gate_passed"] is False and summary["selected"] is False
    assert len(summary["generation"]["vl2b"]["q4_probe"]) == 4
    assert len(summary["generation"]["text17b"]["q4_probe"]) == 4
    assert summary["generation"]["vl2b"]["q4_probe"][0]["score"]["json"] is False
    assert not any("llm.colab_smoke" in command or "cmake" in command or "git" in command for command in stages)
    assert {str(p.relative_to(old)): p.read_bytes() for p in old.rglob("*") if p.is_file()} == original_bytes
    # 새 런타임용 개정 4 경로도 캐시가 없으면 53분짜리 빌드를 다시 시작하지 않는다.
    params.pop("resume")
    with pytest.raises(GateError, match="재빌드 없이 중단"):
        smoke.run(params, Path.cwd(), tmp_path / "gpu/python", tmp_path / "cpu/python")
    assert not any("cmake" in command for command in stages)

"""수동 Colab 노트북 조정: 다운로드는 VM, 새 산출물만 Drive에 게시한다."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from llm.android.build import checked_runtime
from llm.approval import (
    GateError,
    download,
    file_sha256,
    load_approval,
    require_colab_root,
    write_new_json,
)
from llm.cuda_build import (
    BUILD_TIMEOUT,
    CACHE_DIRECTORY,
    OPTIONS,
    TARGETS,
    build_policy,
    cache_key,
    check_config,
    logged_process,
    restore_cache,
    save_cache,
)
from llm.embedding_probe import compare_vectors
from llm.gate_data import cases, score
from llm.quantize import conversion_commands
from llm.resume_smoke import (
    existing_build,
    existing_q4,
    run_name,
    validate_inputs,
    validated_cache,
)
from llm.runtime_io import (
    captured_process,
    completion_text,
    cuda_layers,
    embedding_arguments,
    embedding_array,
    require_cuda_backend,
)

VM_RUNS = Path("/content/nova508_llm/runs")
DRIVE_MOUNT = Path("/content/drive/MyDrive")
OS_RELEASE = Path("/etc/os-release")


def publish(source: Path, destination: Path) -> None:
    """다시 읽어 대조하며 기존 경로는 절대 덮어쓰지 않는다."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as read, destination.open("xb") as write:
        shutil.copyfileobj(read, write)
    if file_sha256(source) != file_sha256(destination):
        raise GateError("Drive 게시 후 해시 불일치")


def run(params: dict, code: Path, gpu_python: Path, cpu_python: Path) -> None:
    now = datetime.now(UTC)
    run_id = now.strftime("smoke-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    vm = require_colab_root(VM_RUNS / run_id)
    vm.mkdir(parents=True, exist_ok=False)
    drive_base = DRIVE_MOUNT / params["drive_work_relative"] / "llm"
    if not drive_base.is_dir():
        raise GateError("승인된 Drive llm 폴더가 마운트되지 않음")
    resume = params.get("resume")
    input_vm = require_colab_root(vm.parent / run_name(resume)) if resume else vm
    mirror = drive_base / run_id
    mirror.mkdir(exist_ok=False)
    env = {**os.environ, "PYTHONPATH": str(code), "HF_HUB_DISABLE_TELEMETRY": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    slot = vm / "SLOT.json"
    write_new_json(slot, {"e01_clearance": True, "smoke_only": True,
                         "gpu_budget_seconds": 900,
                         "expires_at": (now + timedelta(hours=6)).isoformat(),
                         "basis": params["clearance_basis"]})
    publish(slot, mirror / "SLOT.json")
    write_new_json(vm / "FIXED_INPUTS.json", params)
    publish(vm / "FIXED_INPUTS.json", mirror / "FIXED_INPUTS.json")
    current_stage = "initialization"

    def stage(name, command, *, offline=False, timeout=1800):
        nonlocal current_stage
        current_stage = name
        log = vm / (name + ".log")
        child_env = dict(env)
        if offline:
            child_env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        print("실행:", name, flush=True)
        try:
            logged_process([str(x) for x in command], log, cwd=code, env=child_env, timeout=timeout)
        finally:
            if log.exists():
                publish(log, mirror / "logs" / log.name)

    def native(name, command, *, timeout=180):
        nonlocal current_stage
        current_stage = name
        record, stdout, stderr = captured_process([str(x) for x in command], vm / "native-logs",
                                                   name, env=env, timeout=timeout)
        for suffix in (".stdout.txt", ".stderr.txt", ".process.json"):
            publish(vm / "native-logs" / (name + suffix), mirror / "logs" / (name + suffix))
        if record["timed_out"]:
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
        if record["returncode"] != 0:
            raise subprocess.CalledProcessError(record["returncode"], command,
                                                output=stdout, stderr=stderr)
        return stdout, stderr

    try:
        # 사전 승인 기록과 라이선스를 Drive에 게시한 뒤 모델 파일을 수신한다.
        approvals = code / "configs/llm/approvals"
        for source in sorted(approvals.rglob("*")):
            if source.is_file():
                publish(source, mirror / "approvals" / source.relative_to(approvals))
        if resume:
            current_stage = "resume-validate-inputs"
            print("완료 단계의 VM/Drive 원격 고정 해시·모델·병합 파일 검증", flush=True)
            resumed_docs = validate_inputs(input_vm, drive_base / input_vm.name,
                                           resume, params, code)
        stage("gpu-environment", [gpu_python, "-c", (
            "import torch,sys; assert sys.version_info[:2]==(3,11); "
            "assert torch.cuda.is_available(), 'GPU 런타임을 선택해야 합니다'; "
            "print(torch.__version__,torch.cuda.get_device_name(0)); "
            "assert torch.cuda.get_device_properties(0).total_memory <= 25*1024**3"
        )], timeout=60)
        # 원본 모델 수신 전에 native CUDA build와 장치 가시성을 확인한다.
        capability, _ = native("cuda-capability", [gpu_python, "-c", (
            "import torch,json; print(json.dumps({'name':torch.cuda.get_device_name(0),"
            "'capability':list(torch.cuda.get_device_capability(0))}))"
        )], timeout=60)
        gpu_info = json.loads(capability)
        if gpu_info["capability"] != [7, 5] or "T4" not in gpu_info["name"]:
            raise GateError("개정 3은 T4 compute capability 7.5 전용임")
        if params.get("runtime_build_policy") != build_policy():
            raise GateError("노트북의 고정 빌드 정책과 코드 불일치")
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).is_file():
            raise GateError("Colab CUDA compiler가 없음: CPU build로 대체하지 않음")
        nvcc_version, _ = native("nvcc-version", [nvcc, "--version"], timeout=30)
        source = input_vm / "runtime"
        if not resume:
            stage("runtime-clone", ["git", "clone", "--filter=blob:none", "--no-checkout",
                                    params["runtime_repository"], source])
            stage("runtime-checkout", ["git", "-C", source, "checkout", "--detach",
                                       params["runtime_revision"]])
        checked_runtime(approvals / "runtime.json", params["runtime_approval_sha256"], source)
        cmake = cpu_python.parent / "cmake"
        build = vm / "build"
        parallelism, _ = native("build-nproc", ["nproc"], timeout=30)
        jobs = int(parallelism.strip())
        if not 1 <= jobs <= 1024:
            raise GateError("nproc 결과 오류")
        toolchain = {"nvcc_version": nvcc_version, "nvcc_sha256": file_sha256(Path(nvcc)),
                     "machine": platform.machine(), "libc": list(platform.libc_ver()),
                     "os_release": OS_RELEASE.read_text()}
        # 정적 ggml/llama 실행 파일이 참조하는 시스템 CUDA 라이브러리도 고정한다.
        toolchain["cuda_libraries_sha256"] = {
            name: file_sha256(Path(nvcc).resolve().parent.parent / "lib64" / name)
            for name in ("libcudart.so", "libcublas.so", "libcublasLt.so")
        }
        for name, command in (("cmake", [cmake, "--version"]),
                              ("cc", ["cc", "--version"]), ("cxx", ["c++", "--version"]),
                              ("driver", ["nvidia-smi", "--query-gpu=driver_version",
                                          "--format=csv,noheader"])):
            stdout, stderr = native("toolchain-" + name, command, timeout=30)
            toolchain[name] = stdout + stderr
        identity = {"runtime_revision": params["runtime_revision"],
                    "runtime_approval_sha256": params["runtime_approval_sha256"],
                    "policy": build_policy(), "toolchain": toolchain,
                    "builder_sha256": file_sha256(code / "llm/cuda_build.py")}
        current_stage = "runtime-cache-lookup"
        cache_root = drive_base / CACHE_DIRECTORY
        cache_record = {"key": cache_key(identity), "hit": False, "rejected": [], "jobs": jobs}
        if cache_root.is_symlink():
            raise GateError("캐시 루트 심볼릭 링크 금지")
        if resume:
            folder, cache_manifest = validated_cache(cache_root, resumed_docs, resume, identity)
            if existing_build(input_vm / "build", cache_manifest):
                build = input_vm / "build"
                mode = "existing_vm_build"
            else:
                restore_cache(folder, build, identity)
                mode = "restored_drive_cache"
            cache_record.update(hit=True, folder=folder.name, reuse_mode=mode,
                                manifest_sha256=file_sha256(folder / "MANIFEST.json"))
            print("빌드 재사용:", mode, flush=True)
        for folder in ([] if resume else sorted(cache_root.glob(cache_key(identity) + "-*"), reverse=True)):
            try:
                restore_cache(folder, build, identity)
            except (GateError, OSError, ValueError, TypeError, KeyError) as exc:
                if build.exists():
                    raise  # 복사 중 실패는 부분 복원 폴더를 실행하지 않는다.
                cache_record["rejected"].append({"folder": folder.name, "reason": str(exc)})
                continue
            cache_record.update(hit=True, folder=folder.name,
                                manifest_sha256=file_sha256(folder / "MANIFEST.json"))
            print("해시 검증된 자체 빌드 캐시 재사용:", folder.name, flush=True)
            break
        if not cache_record["hit"]:
            if params.get("runtime_cache_required"):
                raise GateError("호환되는 자체 빌드 캐시가 없음: 요청에 따라 재빌드 없이 중단")
            stage("runtime-configure", [cmake, "-S", source, "-B", build, *OPTIONS,
                                        f"-DCMAKE_CUDA_COMPILER={nvcc}"])
            check_config((build / "CMakeCache.txt").read_text())
            stage("runtime-build", [cmake, "--build", build, "-j", str(jobs),
                                    "--target", *TARGETS], timeout=BUILD_TIMEOUT)
        for target in TARGETS:
            dependencies, errors = native("link-" + target,
                                          ["ldd", build / "bin" / target], timeout=30)
            if "not found" in dependencies + errors:
                raise GateError("native 빌드의 시스템 라이브러리 누락")
        devices, devices_err = native("cuda-devices", [build / "bin/llama-completion",
                                                        "--list-devices"], timeout=60)
        require_cuda_backend((build / "CMakeCache.txt").read_text(), devices + devices_err)
        current_stage = "runtime-cache-publish"
        if not cache_record["hit"]:
            folder = save_cache(build, cache_root, identity, run_id)
            cache_record.update(folder=folder.name,
                                manifest_sha256=file_sha256(folder / "MANIFEST.json"))
        write_new_json(vm / "BUILD_CACHE.json", cache_record)
        publish(vm / "BUILD_CACHE.json", mirror / "BUILD_CACHE.json")
        cuda_record = {"required": True, "gpu": gpu_info, "gpu_layers_requested": 99,
                       "runtime_revision": params["runtime_revision"],
                       "policy": build_policy(), "cache": cache_record,
                       "binaries_sha256": {target: file_sha256(build / "bin" / target)
                                           for target in TARGETS},
                       "cmake_cache_sha256": file_sha256(build / "CMakeCache.txt"),
                       "devices": devices + devices_err, "compiler": nvcc}
        write_new_json(vm / "CUDA_BUILD.json", cuda_record)
        publish(vm / "CUDA_BUILD.json", mirror / "CUDA_BUILD.json")
        if resume:
            write_new_json(vm / "RESUME_INPUTS.json", {"resumed_from": input_vm.name,
                           "pinned_inputs": resume, "build_reuse": cache_record,
                           "models_downloaded": False, "sft_repeated": False,
                           "embedding_reference_repeated": False, "selected": False})
            publish(vm / "RESUME_INPUTS.json", mirror / "RESUME_INPUTS.json")
        models, receipts, summaries = {}, {}, {}
        for tag in ("vl2b", "text17b", "embedding06b"):
            manifest = approvals / (tag + ".json")
            digest = params["approval_sha256"][tag]
            load_approval(manifest, digest)
            models[tag] = (input_vm / "models" / tag if resume else
                           download(manifest, digest, vm / "models" / tag, slot, file_sha256(slot)))
            publish(models[tag] / "RECEIPT.json", mirror / "receipts" / (tag + ".json"))
            receipts[tag] = file_sha256(models[tag] / "RECEIPT.json")
        for tag in ("vl2b", "text17b"):
            try:
                if not resume:
                    stage("sft-" + tag, [gpu_python, "-m", "llm.colab_smoke",
                          "--approval", approvals / (tag + ".json"),
                          "--sha256", params["approval_sha256"][tag], "--snapshot", models[tag],
                          "--out", vm / "sft" / tag, "--slot", slot,
                          "--slot-sha256", file_sha256(slot)], offline=True, timeout=930)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                summaries[tag] = {"status": "sft_smoke_failed", "error_type": type(exc).__name__,
                                  "selected": False}
                failure = vm / (tag + "-FAILED.json")
                write_new_json(failure, summaries[tag])
                publish(failure, mirror / "sft" / failure.name)
                continue
            report = input_vm / "sft" / tag / "SMOKE.json"
            publish(report, mirror / "sft" / (tag + ".json"))
        if not resume:
            stage("embedding-reference", [gpu_python, "-m", "llm.embedding_probe",
                  "--approval", approvals / "embedding06b.json", "--sha256",
                  params["approval_sha256"]["embedding06b"], "--snapshot", models["embedding06b"],
                  "--slot", slot, "--slot-sha256", file_sha256(slot),
                  "--out", vm / "embedding-reference"], offline=True, timeout=600)
        reference = input_vm / "embedding-reference/EMBEDDING_REFERENCE.json"
        publish(reference, mirror / "EMBEDDING_REFERENCE.json")
        for tag in ("vl2b", "text17b"):
            if tag in summaries:
                continue
            report = input_vm / "sft" / tag / "SMOKE.json"
            out = vm / "q4" / tag
            quantized = out
            if resume and tag == "vl2b":
                current_stage = "resume-q4-validate-vl2b"
                quantized = input_vm / "q4" / tag
                existing_q4(quantized, report, params["runtime_revision"],
                            file_sha256(build / "bin/llama-quantize"))
                out.mkdir(parents=True, exist_ok=False)
                write_new_json(out / "REUSED_Q4.json", {
                    "quantization_sha256": file_sha256(quantized / "QUANTIZATION.json"),
                    "model_sha256": file_sha256(quantized / "model-Q4_K_M.gguf"),
                    "source_run": input_vm.name})
                publish(out / "REUSED_Q4.json", mirror / "artifacts" / tag / "REUSED_Q4.json")
            else:
                stage("quantize-" + tag, [cpu_python, "-m", "llm.quantize", "--smoke", report,
                      "--smoke-sha256", file_sha256(report), "--runtime-approval",
                      approvals / "runtime.json", "--runtime-sha256",
                      params["runtime_approval_sha256"], "--source", source, "--quantizer",
                      build / "bin/llama-quantize", "--out", out, "--execute"], offline=True)
            results = []
            merged = json.loads(report.read_text())["merged"]
            from llm.android.run import completion_arguments

            for case, row in zip(cases("probe"), merged, strict=True):
                if row["case_id"] != case["case_id"]:
                    raise GateError("probe 순서 불일치")
                prompt = out / (case["case_id"] + ".txt")
                prompt.write_text(row["prompt"])
                argv = completion_arguments(str(build / "bin/llama-completion"),
                                              str(quantized / "model-Q4_K_M.gguf"), str(prompt),
                                              gpu_layers=99)
                argv.extend(["--flash-attn", "off"])
                stdout, stderr = native("q4-" + tag + "-" + case["case_id"], argv)
                offloaded = cuda_layers(stderr)
                text, marker = completion_text(stdout)
                results.append({"case_id": case["case_id"], "raw": text, "raw_stdout": stdout,
                                "runtime_eog_marker_removed": marker,
                                "empty_output": not text.strip(), "cuda_layers": offloaded,
                                "score": score(text, case), "stderr": stderr})
            summaries[tag] = {"q4_probe": results, "android": "awaiting_emulator",
                              "selected": False}
            write_new_json(out / "Q4_PROBE.json", summaries[tag])
            for name in ("model-Q4_K_M.gguf", "QUANTIZATION.json"):
                publish(quantized / name, mirror / "artifacts" / tag / name)
            publish(out / "Q4_PROBE.json", mirror / "artifacts" / tag / "Q4_PROBE.json")
        # 임베딩에는 SFT를 하지 않고 승인된 원본을 그대로 변환한다.
        emb_out = vm / "q4/embedding06b"
        emb_out.mkdir(parents=True)
        for i, command in enumerate(conversion_commands(
                source, models["embedding06b"], emb_out, build / "bin/llama-quantize")):
            if i == 0:
                command[0] = str(cpu_python)
            stage(f"embedding-convert-{i}", command, offline=True)
        ref = json.loads(reference.read_text())
        vectors = []
        for i, text in enumerate(ref["prompts_with_eos"]):
            prompt = emb_out / f"prompt-{i}.txt"
            prompt.write_text(text)
            argv = embedding_arguments(str(build / "bin/llama-embedding"),
                                       str(emb_out / "model-Q4_K_M.gguf"), str(prompt), gpu_layers=99)
            argv.extend(["--flash-attn", "off"])
            stdout, stderr = native(f"embedding-q4-{i}", argv)
            cuda_layers(stderr)
            vectors.append(embedding_array(stdout))
        comparison = compare_vectors(ref["vectors"], vectors)
        write_new_json(emb_out / "EMBEDDING_Q4.json", {"comparison": comparison,
                       "reference_sha256": file_sha256(reference), "vectors": vectors,
                       "model_sha256": file_sha256(emb_out / "model-Q4_K_M.gguf"),
                       "android": "awaiting_emulator", "selected": False})
        for name in ("model-Q4_K_M.gguf", "EMBEDDING_Q4.json"):
            publish(emb_out / name, mirror / "artifacts/embedding06b" / name)
        failed = any(row.get("status") == "sft_smoke_failed" for row in summaries.values())
        probe_failed = any(not r["score"]["json"] or r["empty_output"]
                           for row in summaries.values() for r in row.get("q4_probe", []))
        status = ("colab_smoke_with_candidate_failure_android_pending" if failed
                  else "colab_smoke_with_probe_failure_android_pending" if probe_failed
                  else "colab_smoke_complete_android_pending")
        write_new_json(vm / "SUMMARY.json", {"status": status,
                       "run_id": run_id, "model_receipts": receipts, "generation": summaries,
                       "resumed_from": input_vm.name if resume else None,
                       "embedding": comparison, "cuda_build": cuda_record,
                       "native_output_gate_passed": not failed and not probe_failed,
                       "selected": False, "formal_sft": False})
        publish(vm / "SUMMARY.json", mirror / "SUMMARY.json")
        print("Colab smoke 완료, Android 에뮬레이터 검증 대기:", mirror)
    except Exception as exc:
        write_new_json(vm / "FAILED.json", {"status": "failed", "error_type": type(exc).__name__,
                       "stage": current_stage, "returncode": getattr(exc, "returncode", None),
                       "stderr_tail": str(getattr(exc, "stderr", ""))[-4096:],
                       "message": str(exc), "selected": False, "formal_sft": False})
        publish(vm / "FAILED.json", mirror / "FAILED.json")
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("params", "code", "gpu-python", "cpu-python"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    run(json.loads(args.params.read_text()), args.code, args.gpu_python, args.cpu_python)


if __name__ == "__main__":
    main()

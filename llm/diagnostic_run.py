"""1109a 수동 진단 조정: VM 가중치, 캐시 재사용, 고정 16회, 작은 Drive 기록."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from llm.android.build import checked_runtime
from llm.android.run import completion_arguments
from llm.approval import GateError, file_sha256, require_colab_root, write_new_json
from llm.cuda_build import CACHE_DIRECTORY, build_policy, cache_key, logged_process, restore_cache
from llm.diagnostic_common import (
    Budget,
    DiagnosticStop,
    boundary_rows,
    claim_generation,
    load_inputs,
    native_input_ids,
    publish_small,
    verify_directory,
)
from llm.gate_data import cases, score
from llm.quantize import conversion_commands
from llm.runtime_io import captured_process, completion_text, cuda_layers, require_cuda_backend


class Runner:
    def __init__(self, vm: Path, mirror: Path, code: Path, budget: Budget):
        self.vm, self.mirror, self.code, self.budget = vm, mirror, code, budget
        self.stage = "initialization"
        self.env = {**os.environ, "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    def publish(self, path: Path) -> None:
        publish_small(path, self.mirror / path.name)

    def command(self, name, command, *, gpu=False, native=False, offline=False, maximum=600):
        self.stage = name
        limit = self.budget.allowance(maximum, gpu=gpu)
        env = dict(self.env)
        if offline:
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        command = [str(v) for v in command]
        print("진단 단계:", name, flush=True)
        began = time.monotonic()
        error = None
        stdout = stderr = ""
        try:
            if native:
                record, stdout, stderr = captured_process(command, self.vm / "logs", name,
                                                          env=env, timeout=limit)
                if record["timed_out"]:
                    error = subprocess.TimeoutExpired(command, limit, output=stdout, stderr=stderr)
                elif record["returncode"]:
                    error = subprocess.CalledProcessError(record["returncode"], command,
                                                          output=stdout, stderr=stderr)
            else:
                logged_process(command, self.vm / "logs" / (name + ".log"),
                               cwd=self.code, env=env, timeout=limit)
        except (OSError, subprocess.SubprocessError) as exc:
            error = exc
        finally:
            elapsed = time.monotonic() - began
            if gpu:
                self.budget.gpu_used += elapsed
            for path in sorted((self.vm / "logs").glob(name + ".*")):
                self.publish(path)
        if error:
            if isinstance(error, subprocess.TimeoutExpired) and limit < maximum:
                raise DiagnosticStop("budget_timeout:" + name) from error
            raise error
        self.budget.allowance(1)
        if self.budget.gpu_used >= 898:
            raise DiagnosticStop("gpu_budget_exhausted")
        return stdout, stderr


def original_checkpoint(old: Path, ref: dict) -> dict:
    report = old / "sft/vl2b/SMOKE.json"
    if not report.exists():
        if (old / "sft/vl2b/adapter").exists() or (old / "sft/vl2b/merged").exists():
            raise GateError("검증할 원본 보고서 없는 체크포인트")
        return {"origin": "missing_reproduction_once_authorized"}
    if file_sha256(report) != ref["source_report_sha256"]:
        raise GateError("기존 SFT 보고서 해시 불일치")
    checkpoint = report.parent
    missing = False
    for name in ("adapter", "merged"):
        if not (checkpoint / name).exists():
            missing = True
        elif not verify_directory(checkpoint / name, ref[name + "_files"]):
            raise GateError("원래 체크포인트 해시 불일치")
    if missing:
        return {"origin": "missing_reproduction_once_authorized"}
    result = {"origin": "original_checkpoint_diagnostic", "checkpoint": str(checkpoint)}
    quant = old / "q4/vl2b/QUANTIZATION.json"
    f16 = quant.parent / "model-F16.gguf"
    if f16.exists():
        if file_sha256(quant) != ref["original_quantization_sha256"]:
            raise GateError("원래 F16 변환 기록 해시 불일치")
        doc = json.loads(quant.read_text())
        expected = ref["original_gguf_files"][f16.name]
        if (doc["source_smoke_sha256"] != ref["source_report_sha256"]
                or f16.is_symlink() or f16.stat().st_size != expected["bytes"]
                or file_sha256(f16) != expected["sha256"]):
            raise GateError("원래 F16 해시/계보 불일치")
        result["f16"] = str(f16)
    return result


def run(params: dict, code: Path, gpu_python: Path, cpu_python: Path) -> None:
    _, ref = load_inputs(code, params)
    budget = Budget(params["diagnostic_started_unix"])
    if not re.fullmatch(r"vl2b-diagnostic-\d{8}T\d{6}Z-[0-9a-f]{8}", params["diagnostic_run_id"]):
        raise GateError("고정 진단 run ID 오류")
    if not re.fullmatch(r"smoke-\d{8}T\d{6}Z-[0-9a-f]{8}", params["diagnostic_original_run"]):
        raise GateError("원래 run ID 오류")
    vm = require_colab_root(Path("/content/nova508_llm/runs") / params["diagnostic_run_id"])
    mirror = Path("/content/drive/MyDrive") / params["drive_work_relative"] / "llm" / vm.name
    # Notebook bootstrap이 claim한 새 폴더에서만 실행한다. 같은 셀 재실행은 거부한다.
    claim = json.loads((mirror / "CLAIM.json").read_text())
    if (claim["run_id"] != vm.name or claim["started_unix"] != params["diagnostic_started_unix"]
            or claim["code_commit"] != params["code_commit"]):
        raise GateError("진단 실행 claim 없음")
    vm.mkdir(parents=True, exist_ok=False)
    (vm / "logs").mkdir()
    runner = Runner(vm, mirror, code, budget)
    records = []
    try:
        write_new_json(vm / "FIXED_INPUTS.json", params)
        runner.publish(vm / "FIXED_INPUTS.json")
        for source in (code / "configs/llm/diagnostics/1109a.json",
                       code / "configs/llm/diagnostic_reference.json",
                       code / "configs/llm/approvals/vl2b.json", code / "configs/llm/approvals/runtime.json"):
            runner.publish(source)
        for name in ("vl2b", "runtime"):
            manifest = code / "configs/llm/approvals" / (name + ".json")
            license_doc = json.loads(manifest.read_text())["license"]
            runner.publish(manifest.parent / license_doc["text_file"])
        slot = vm / "SLOT.json"
        write_new_json(slot, {"e01_clearance": True, "smoke_only": True, "gpu_budget_seconds": 900,
                             "expires_at": (datetime.fromtimestamp(params["diagnostic_started_unix"], UTC)
                                            + timedelta(hours=1)).isoformat(),
                             "basis": "1109a 승인: E01 별도 VM, T4 진단 전용 슬롯"})
        runner.publish(slot)
        # Torch/CUDA 컨텍스트를 만들기 전에 기존 GPU 사용자가 있으면 중단한다.
        active, _ = runner.command("gpu-idle", ["nvidia-smi", "--query-compute-apps=pid",
                                   "--format=csv,noheader"], native=True, maximum=30)
        if active.strip():
            raise GateError("기존 GPU 프로세스가 있는 VM: 공유하지 않고 중단")
        info, _ = runner.command("gpu-info", [gpu_python, "-c", (
            "import torch,json; assert torch.cuda.device_count()==1; "
            "print(json.dumps({'name':torch.cuda.get_device_name(0),"
            "'capability':list(torch.cuda.get_device_capability(0))}))")],
            gpu=True, native=True, maximum=60)
        gpu = json.loads(info)
        if gpu["capability"] != [7, 5] or "T4" not in gpu["name"]:
            raise GateError("T4 한 대가 아님")
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cmake = cpu_python.parent / "cmake"
        version, _ = runner.command("nvcc", [nvcc, "--version"], native=True, maximum=30)
        toolchain = {"nvcc_version": version, "nvcc_sha256": file_sha256(Path(nvcc)),
                     "machine": platform.machine(), "libc": list(platform.libc_ver()),
                     "os_release": Path("/etc/os-release").read_text(),
                     "cuda_libraries_sha256": {name: file_sha256(Path(nvcc).resolve().parent.parent / "lib64" / name)
                         for name in ("libcudart.so", "libcublas.so", "libcublasLt.so")}}
        for name, command in (("cmake", [cmake, "--version"]), ("cc", ["cc", "--version"]),
                              ("cxx", ["c++", "--version"]),
                              ("driver", ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])):
            output, error = runner.command("toolchain-" + name, command, native=True, maximum=30)
            toolchain[name] = output + error
        identity = {"runtime_revision": params["runtime_revision"],
                    "runtime_approval_sha256": params["runtime_approval_sha256"],
                    "policy": build_policy(), "toolchain": toolchain,
                    "builder_sha256": file_sha256(code / "llm/cuda_build.py")}
        runner.stage = "runtime-cache"
        folder_name = params["diagnostic_cache_folder"]
        if not re.fullmatch(re.escape(cache_key(identity)) + r"-[0-9a-f]{8}", folder_name):
            raise DiagnosticStop("cache_incompatible_no_rebuild")
        cache = mirror.parent / CACHE_DIRECTORY / folder_name
        if file_sha256(cache / "MANIFEST.json") != params["diagnostic_cache_manifest_sha256"]:
            raise GateError("고정 캐시 manifest 해시 변경")
        build = vm / "build"
        restore_cache(cache, build, identity)
        devices, errors = runner.command("cuda-devices", [build / "bin/llama-completion", "--list-devices"],
                                         native=True, gpu=True, maximum=60)
        require_cuda_backend((build / "CMakeCache.txt").read_text(), devices + errors)
        write_new_json(vm / "CUDA_ENVIRONMENT.json", {"gpu": gpu, "toolchain": toolchain,
                       "cache_identity": identity, "cache_manifest_sha256": file_sha256(cache / "MANIFEST.json"),
                       "devices": devices + errors,
                       "binaries_sha256": {name: file_sha256(build / "bin" / name)
                                           for name in ("llama-completion", "llama-quantize")}})
        runner.publish(vm / "CUDA_ENVIRONMENT.json")
        source = vm / "runtime"
        runner.command("runtime-clone", ["git", "clone", "--filter=blob:none", "--no-checkout",
                                         params["runtime_repository"], source])
        runner.command("runtime-checkout", ["git", "-C", source, "checkout", "--detach", params["runtime_revision"]])
        checked_runtime(code / "configs/llm/approvals/runtime.json", params["runtime_approval_sha256"], source)
        runner.stage = "checkpoint-lookup"
        old = require_colab_root(vm.parent / params["diagnostic_original_run"])
        found = original_checkpoint(old, ref)
        write_new_json(vm / "CHECKPOINT_LOOKUP.json", found)
        runner.publish(vm / "CHECKPOINT_LOOKUP.json")
        # 원래 adapter/병합이 있어도 A 경로의 기본 모델은 같은 승인 revision이어야 한다.
        snapshot = vm / "models/vl2b"
        runner.command("model-download", [cpu_python, "-m", "llm.approval", "download",
                       "--approval", code / "configs/llm/approvals/vl2b.json",
                       "--sha256", params["approval_sha256"]["vl2b"], "--root", snapshot,
                       "--slot", slot, "--slot-sha256", file_sha256(slot)], maximum=1200)
        publish_small(snapshot / "RECEIPT.json", mirror / "MODEL_RECEIPT.json")
        worker_params = {**params, "original_checkpoint": found.get("checkpoint")}
        write_new_json(vm / "WORKER_PARAMS.json", worker_params)
        runner.publish(vm / "WORKER_PARAMS.json")
        hf = vm / "hf"
        try:
            runner.command("hf-A-B", [gpu_python, "-m", "llm.diagnostic_hf", "--params", vm / "WORKER_PARAMS.json",
                           "--code", code, "--snapshot", snapshot, "--slot", slot, "--out", hf],
                           gpu=True, offline=True, maximum=900)
        finally:
            for path in sorted(hf.glob("*.json")):
                runner.publish(path)
        hf_record = json.loads((hf / "HF_DIAGNOSTIC.json").read_text())
        records.extend(hf_record["records"])
        merged = require_colab_root(Path(hf_record["merged"]))
        gguf = vm / "gguf"
        gguf.mkdir()
        conversion = conversion_commands(source, merged, gguf, build / "bin/llama-quantize")
        f16 = Path(found["f16"]) if found.get("f16") else gguf / "model-F16.gguf"
        if not found.get("f16"):
            conversion[0][0] = str(cpu_python)
            runner.command("convert-f16", conversion[0], offline=True, maximum=900)
        runner.command("quantize-q4", [build / "bin/llama-quantize", f16, gguf / "model-Q4_K_M.gguf", "Q4_K_M"],
                       gpu=True, offline=True, maximum=600)
        weights = {"F16": {"sha256": file_sha256(f16), "bytes": f16.stat().st_size},
                   "Q4": {"sha256": file_sha256(gguf / "model-Q4_K_M.gguf"),
                           "bytes": (gguf / "model-Q4_K_M.gguf").stat().st_size}}
        write_new_json(vm / "WEIGHT_PROVENANCE.json", {"gguf": weights,
                       "quantizer_sha256": file_sha256(build / "bin/llama-quantize"),
                       "runtime_revision": params["runtime_revision"], "origin": hf_record["origin"]})
        runner.publish(vm / "WEIGHT_PROVENANCE.json")
        for path, model in (("C_F16", f16), ("D_Q4", gguf / "model-Q4_K_M.gguf")):
            for case, frozen in zip(cases("probe"), ref["probes"], strict=True):
                prompt = vm / (path + "-" + case["case_id"] + ".txt")
                with prompt.open("x") as stream:
                    stream.write(frozen["prompt"])
                argv = completion_arguments(str(build / "bin/llama-completion"), str(model), str(prompt), gpu_layers=99)
                argv.extend(["--flash-attn", "off", "--verbose-prompt"])
                runner.publish(claim_generation(vm, path, case["case_id"]))
                stdout, stderr = runner.command(path + "-" + case["case_id"], argv,
                                                native=True, gpu=True, offline=True, maximum=180)
                layers = cuda_layers(stderr)
                raw, marker = completion_text(stdout)
                records.append({"path": path, "case_id": case["case_id"], "prompt_sha256": file_sha256(prompt),
                                "input_ids": native_input_ids(stderr), "generated_ids": None,
                                "generated_ids_status": "not_exposed_by_pinned_cli",
                                "raw": raw, "raw_stdout": stdout, "score": score(raw, case),
                                "stop_reason": "eog" if marker else "not_reported_no_eog_marker",
                                "cuda_layers": layers})
        result = {"status": "diagnostic_complete_no_selection", "origin": hf_record["origin"],
                  "reproduction_attempts": hf_record["reproduction_attempts"], "records": records,
                  "boundaries": boundary_rows(records), "budget": budget.record(), "gpu": gpu,
                  "cache_manifest_sha256": params["diagnostic_cache_manifest_sha256"],
                  "generations_completed": len(records), "selected": False, "formal_sft": False,
                  "generation_claims": [json.loads(p.read_text()) for directory in (hf, vm)
                                        for p in sorted(directory.glob("CALL-*.json"))],
                  "scope": "observed_development_probes_not_independent_validation_not_quality"}
        if (len(result["generation_claims"]) != 16
                or {(c["path"], c["case_id"]) for c in result["generation_claims"]}
                != {(r["path"], r["case_id"]) for r in records}):
            raise GateError("고정 16회 사전 claim 기록 불일치")
        write_new_json(vm / "SUMMARY.json", result)
        runner.publish(vm / "SUMMARY.json")
        budget.allowance(1)
        write_new_json(vm / "COMPLETED.json", {"summary_sha256": file_sha256(vm / "SUMMARY.json"),
                       "generations_completed": 16, "budget": budget.record(), "selected": False})
        runner.publish(vm / "COMPLETED.json")
        print("진단 16회 완료; Drive 새 run SUMMARY.json:", mirror, flush=True)
    except Exception as exc:
        failure = {"status": "budget_stop" if isinstance(exc, DiagnosticStop) else "infrastructure_failure",
                   "stage": runner.stage, "error_type": type(exc).__name__, "message": str(exc),
                   "budget": budget.record(), "completed_parent_records": len(records),
                   "hf_completed_files": len([p for p in (vm / "hf").glob("[AB]_*.json")
                                               if not p.name.endswith(".attempt.json")]),
                   "selected": False, "formal_sft": False}
        write_new_json(vm / "FAILED.json", failure)
        runner.publish(vm / "FAILED.json")
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("params", "code", "gpu-python", "cpu-python"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    run(json.loads(args.params.read_text()), args.code, args.gpu_python, args.cpu_python)


if __name__ == "__main__":
    main()

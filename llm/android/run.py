"""기존 에뮬레이터에서 합성 prompt를 실행한다. 기동·종료·앱 변경 없음."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from llm.android.session import emulator, native, push_checked, temporary_directory
from llm.approval import GateError, file_sha256, write_new_json
from llm.gate_data import cases, score
from llm.runtime_io import NATIVE_LOG_VERBOSITY, completion_text


def completion_arguments(binary: str, model: str, prompt_file: str, *, gpu_layers: int = 0) -> list[str]:
    return [binary, "-m", model, "-f", prompt_file, "-c", "2048", "-n", "256",
            "--temp", "0", "--seed", "0", "-ngl", str(gpu_layers), "--no-conversation",
            "--no-display-prompt", "--log-verbosity", NATIVE_LOG_VERBOSITY, "--log-colors", "off",
            "--color", "off", "--no-warmup"]


def check_transfer(model: Path, artifact_root: Path) -> None:
    if not model.resolve().is_relative_to(artifact_root.resolve()):
        raise GateError("전송 모델은 지정된 로컬 양자화 산출물 폴더에 있어야 함")
    entries = list(artifact_root.rglob("*"))
    if any(p.is_symlink() for p in entries):
        raise GateError("로컬 양자화 산출물 폴더의 심볼릭 링크는 허용하지 않음")
    total_bytes = sum(p.stat().st_size for p in entries if p.is_file())
    if (model.name != "model-Q4_K_M.gguf" or model.is_symlink()
            or not model.is_file() or total_bytes > 4_000_000_000):
        raise GateError("Mac 전송은 Q4 산출물만, 합계 4 GB 이하")
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise GateError("GGUF가 아님")


def main() -> None:
    ap = argparse.ArgumentParser(description="기존 Android 에뮬레이터의 합성 GGUF smoke")
    for name in ("adb", "binary", "model", "quantization", "smoke", "out", "build"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--serial", required=True)
    ap.add_argument("--quantization-sha256", required=True)
    ap.add_argument("--smoke-sha256", required=True)
    ap.add_argument("--build-sha256", required=True)
    args = ap.parse_args()
    check_transfer(args.model, Path.home() / "nova508_data/llm_artifacts")
    if file_sha256(args.quantization) != args.quantization_sha256:
        raise GateError("양자화 기록 해시 불일치")
    quant = json.loads(args.quantization.read_text())
    if (quant.get("schema_version") != "nova508.llm.quantization.v1"
            or quant.get("source_smoke_sha256") != args.smoke_sha256
            or file_sha256(args.model) != quant["files"]["model-Q4_K_M.gguf"]["sha256"]):
        raise GateError("SFT→양자화→전송 연결 불일치")
    if file_sha256(args.smoke) != args.smoke_sha256:
        raise GateError("합성 prompt 기록 해시 불일치")
    if file_sha256(args.build) != args.build_sha256:
        raise GateError("Android 빌드 기록 해시 불일치")
    build = json.loads(args.build.read_text())
    if (build.get("runtime_revision") != quant["runtime_revision"]
            or build.get("abi") != "arm64-v8a"
            or build.get("binaries", {}).get("llama-completion") != file_sha256(args.binary)):
        raise GateError("Android binary/runtime 연결 불일치")
    smoke = json.loads(args.smoke.read_text())
    probe = {r["case_id"]: r for r in smoke["merged"]}
    expected = cases("probe")
    if set(probe) != {r["case_id"] for r in expected}:
        raise GateError("합성 probe 목록 불일치")
    adb = emulator(args.adb, args.serial)
    abi = "arm64-v8a"
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with temporary_directory(adb) as remote:
        for path, name in [(args.binary, "llama-completion"), (args.model, "model-Q4_K_M.gguf")]:
            push_checked(adb, path, remote + "/" + name)
        subprocess.run([*adb, "shell", "chmod", "700", remote + "/llama-completion"],
                       check=True, timeout=15)
        for case in expected:
            local = args.out / (case["case_id"] + ".prompt.txt")
            with local.open("x") as stream:
                stream.write(probe[case["case_id"]]["prompt"])
            remote_prompt = remote + "/" + local.name
            push_checked(adb, local, remote_prompt)
            command = completion_arguments(remote + "/llama-completion",
                                           remote + "/model-Q4_K_M.gguf", remote_prompt)
            command.extend(["--flash-attn", "off"])
            started = time.monotonic()
            stdout, stderr = native(adb, command, args.out / "logs", case["case_id"])
            text, marker = completion_text(stdout)
            results.append({"case_id": case["case_id"], "raw": text, "raw_stdout": stdout,
                            "runtime_eog_marker_removed": marker,
                            "stderr": stderr, "score": score(text, case),
                            "prompt_sha256": file_sha256(local),
                            "wall_seconds": time.monotonic() - started})
    write_new_json(args.out / "ANDROID_SMOKE.json", {
        "schema_version": "nova508.llm.android-smoke.v1",
        "scope": "emulator_only_not_phone_performance", "abi": abi,
        "model_id": quant["model_id"], "quantization_sha256": args.quantization_sha256,
        "binary_sha256": file_sha256(args.binary), "results": results,
        "model_sha256": file_sha256(args.model), "smoke_sha256": args.smoke_sha256,
        "build_sha256": args.build_sha256, "serial": args.serial,
        "runtime_revision": quant["runtime_revision"], "remote_temporary_files_removed": True,
        "selected": False,
    })


if __name__ == "__main__":
    main()

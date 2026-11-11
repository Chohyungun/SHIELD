"""고정 llama.cpp CLI의 출력과 진단을 분리하고 원본 스트림을 보존한다."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json

# cf659f2: GGML_LOG_LEVEL_INFO -> LOG_LEVEL_TRACE(4). 3은 libllama INFO를 숨긴다.
NATIVE_LOG_VERBOSITY = "4"


def completion_text(stdout: str) -> tuple[str, bool]:
    # cf659f2 completion.cpp가 EOG에서 추가하는 전송 표식만 제거한다.
    # 원본 stdout은 별도 보존하며 JSON/fence/내용 자체를 복구하지 않는다.
    trimmed = stdout.rstrip("\r\n")
    marker = " [end of text]"
    if trimmed.endswith(marker):
        return trimmed[:-len(marker)], True
    return stdout, False


def embedding_arguments(binary: str, model: str, prompt: str, *, gpu_layers: int) -> list[str]:
    return [binary, "-m", model, "-f", prompt, "--pooling", "last", "--embd-normalize", "2",
            "--embd-output-format", "array", "--embd-separator", "<SYN-SEPARATOR>",
            "-ngl", str(gpu_layers), "-c", "512", "--log-verbosity", NATIVE_LOG_VERBOSITY,
            "--log-colors", "off"]


def captured_process(command: list[str], directory: Path, name: str, *, env=None, timeout=180):
    """성공·실패·timeout 모두 check/parse 전에 stdout·stderr·종료 상태를 저장한다."""
    directory.mkdir(parents=True, exist_ok=True)
    timed_out = False
    try:
        result = subprocess.run(command, capture_output=True, check=False, env=env, timeout=timeout)
        output, error, code = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as exc:
        output, error, code = exc.stdout or b"", exc.stderr or b"", None
        timed_out = True
    stdout_path, stderr_path = directory / (name + ".stdout.txt"), directory / (name + ".stderr.txt")
    for path, value in ((stdout_path, output), (stderr_path, error)):
        with path.open("xb") as stream:
            stream.write(value)
    record = {"command": command, "returncode": code, "timed_out": timed_out,
              "stdout_bytes": len(output), "stderr_bytes": len(error),
              "stdout_sha256": file_sha256(stdout_path), "stderr_sha256": file_sha256(stderr_path)}
    write_new_json(directory / (name + ".process.json"), record)
    return record, output.decode("utf-8"), error.decode("utf-8", errors="replace")


def require_cuda_backend(cache_text: str, devices: str) -> None:
    if "GGML_CUDA:BOOL=ON" not in cache_text or "CUDA0" not in devices:
        raise GateError("CUDA 빌드 또는 실제 CUDA 장치 확인 실패: CPU로 조용히 대체하지 않음")


def cuda_layers(stderr: str) -> int:
    import re

    found = re.search(r"offloaded (\d+)/(\d+) layers to GPU", stderr)
    if not found or int(found[1]) == 0:
        raise GateError("실제 모델의 CUDA layer offload 기록이 없음")
    return int(found[1])


def embedding_array(raw: str) -> list[float]:
    value = json.loads(raw)
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
        raise GateError("임베딩 CLI는 단일 행 JSON array를 반환해야 함")
    return value[0]

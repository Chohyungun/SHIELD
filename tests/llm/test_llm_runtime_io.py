import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from llm.android.run import completion_arguments
from llm.approval import GateError
from llm.runtime_io import (
    captured_process,
    completion_text,
    cuda_layers,
    embedding_arguments,
    embedding_array,
    require_cuda_backend,
)


def test_process_failure_preserves_both_streams_and_exit_code(tmp_path):
    command = [sys.executable, "-c", "import sys; print('output'); print('failure',file=sys.stderr); sys.exit(3)"]
    record, stdout, stderr = captured_process(command, tmp_path, "failed")
    assert record["returncode"] == 3
    assert stdout == "output\n" and stderr == "failure\n"
    assert (tmp_path / "failed.stdout.txt").read_text() == stdout
    assert (tmp_path / "failed.stderr.txt").read_text() == stderr
    assert json.loads((tmp_path / "failed.process.json").read_text())["returncode"] == 3


def test_timeout_preserves_partial_diagnostics(tmp_path):
    command = [sys.executable, "-c", "import sys,time; print('started',flush=True); print('partial',file=sys.stderr,flush=True); time.sleep(5)"]
    record, stdout, stderr = captured_process(command, tmp_path, "timeout", timeout=0.2)
    assert record["timed_out"] is True and record["returncode"] is None
    assert "started" in stdout and "partial" in stderr
    assert (tmp_path / "timeout.process.json").is_file()


def test_completion_transport_marker_never_repairs_model_json():
    raw = '{"value":"ok"} [end of text]\n\n\n'
    assert completion_text(raw) == ('{"value":"ok"}', True)
    embedded = '{"value":" [end of text]"}\n'
    assert completion_text(embedded) == (embedded, False)
    fenced = '```json\n{"value":"ok"}\n``` [end of text]\n'
    text, _ = completion_text(fenced)
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    assert completion_text(" [end of text]\n") == ("", True)


@pytest.mark.parametrize("cache,devices", [("GGML_CUDA:BOOL=OFF", "CUDA0"),
                                         ("GGML_CUDA:BOOL=ON", "CPU: device")])
def test_cuda_gate_rejects_cpu_build_or_missing_device(cache, devices):
    with pytest.raises(GateError):
        require_cuda_backend(cache, devices)


def test_cuda_build_and_actual_model_offload_are_separate_checks():
    require_cuda_backend("GGML_CUDA:BOOL=ON\n", "CUDA0: Tesla T4")
    assert cuda_layers("load_tensors: offloaded 29/29 layers to GPU\n") == 29
    for text in ("no usable GPU", "load_tensors: offloaded 0/29 layers to GPU"):
        with pytest.raises(GateError):
            cuda_layers(text)


def test_embedding_output_is_one_json_row_without_log_salvage():
    assert embedding_array("[[0.25,0.5]]\n") == [0.25, 0.5]
    with pytest.raises(GateError):
        embedding_array("[[1],[2]]")
    with pytest.raises(json.JSONDecodeError):
        embedding_array("info: loading\n[[0.25]]")


@pytest.fixture
def native_probe():
    value = os.environ.get("LLM_NATIVE_PROTOCOL_PROBE")
    if not value:
        pytest.skip("고정 runtime에 링크한 무가중치 파서·로거 probe 경로가 필요함")
    assert Path(value).is_file()
    return value


def test_real_native_embedding_parser_accepts_fixed_flags_and_rejects_color(native_probe, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("synthetic")
    arguments = embedding_arguments(native_probe, "synthetic-model", str(prompt), gpu_layers=0)[1:]
    fixed = subprocess.run([native_probe, "embedding", *arguments, "--flash-attn", "off"], capture_output=True,
                           text=True, timeout=15, check=False)
    assert fixed.returncode == 0 and json.loads(fixed.stdout) == {"native_probe": True}
    old = subprocess.run([native_probe, "embedding", *arguments, "--color", "off"],
                         capture_output=True, text=True, timeout=15, check=False)
    assert old.returncode == 1 and "invalid argument: --color" in old.stderr


def test_real_native_logger_preserves_response_without_log_disable(native_probe, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("synthetic")
    arguments = completion_arguments(native_probe, "synthetic-model", str(prompt))[1:]
    fixed = subprocess.run([native_probe, "completion", *arguments, "--flash-attn", "off"], capture_output=True,
                           text=True, timeout=15, check=False)
    assert fixed.returncode == 0 and json.loads(fixed.stdout) == {"native_probe": True}
    old = subprocess.run([native_probe, "completion", "-m", "synthetic-model", "--log-disable"],
                         capture_output=True, text=True, timeout=15, check=False)
    assert old.returncode == 0 and old.stdout == ""


@pytest.mark.parametrize("kind", ["completion", "embedding"])
def test_real_libllama_info_callback_requires_verbosity_four(native_probe, tmp_path, kind):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("synthetic")
    arguments = (completion_arguments(native_probe, "synthetic-model", str(prompt)) if kind == "completion"
                 else embedding_arguments(native_probe, "synthetic-model", str(prompt), gpu_layers=99))[1:]
    fixed = subprocess.run([native_probe, kind, *arguments], capture_output=True, text=True,
                           check=False, timeout=15)
    assert fixed.returncode == 0 and json.loads(fixed.stdout) == {"native_probe": True}
    assert "synthetic_libllama_info:" in fixed.stderr and cuda_layers(fixed.stderr) == 29
    arguments[arguments.index("--log-verbosity") + 1] = "3"
    old = subprocess.run([native_probe, kind, *arguments], capture_output=True, text=True,
                         check=False, timeout=15)
    assert old.returncode == 0 and "synthetic_libllama_info:" not in old.stderr
    with pytest.raises(GateError):
        cuda_layers(old.stderr)


def test_pinned_completion_accepts_verbose_prompt_diagnostic_flag(native_probe, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("synthetic")
    arguments = completion_arguments(native_probe, "synthetic-model", str(prompt))[1:]
    result = subprocess.run([native_probe, "completion", *arguments, "--flash-attn", "off", "--verbose-prompt"],
                            text=True, capture_output=True, timeout=15, check=False)
    assert result.returncode == 0 and json.loads(result.stdout) == {"native_probe": True}

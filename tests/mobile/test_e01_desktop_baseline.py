from pathlib import Path
from types import SimpleNamespace

import pytest

from mobile.tools import e01_desktop_baseline as desktop
from mobile.tools import synth_media
from mobile.tools.e01_phone_common import image_manifest, write_json


def test_benchmark_excludes_warmup_and_keeps_each_round():
    calls, now = [], [0]

    class Runner:
        def run(self, value):
            calls.append(value)
            now[0] += 2000000

    result = desktop.benchmark(Runner(), ["a", "b"], warmup=3, samples=5, reps=2, clock=lambda: now[0])
    assert len(calls) == 16
    assert [r["warmup_calls"] for r in result["rounds"]] == [3, 3]
    assert [r["model_ms"]["n"] for r in result["rounds"]] == [5, 5]
    assert result["repeated"]["p50"] == {"values": [2, 2], "median": 2, "range": [2, 2]}


def test_host_baseline_uses_sealed_synthetic_bytes_and_reports_optional_backend(
        tmp_path, publication):
    directory = tmp_path / "phone-output"
    synth_media.write_images(directory / "synthetic_inputs", 2, 16, 8)
    files = sorted((directory / "synthetic_inputs").glob("*.png"))
    write_json(directory / "input_manifest.json", image_manifest(files, "synthetic", publication["selection_sha"]))
    args = SimpleNamespace(inputs=str(directory), publication=str(publication["root"]),
                           publication_id="pub", model="fedavg", threads=2, onnx=True,
                           warmup=1, samples=2, reps=2, out=str(tmp_path / "host.json"))
    calls = []

    class Runner:
        def __init__(self, path, threads):
            assert Path(path).name.endswith("fp32.tflite") and threads == 2

        def run(self, value):
            assert value.shape == (1, 3, 640, 640)
            calls.append(value.shape)
            return []

        def info(self):
            return {"threads": 2, "runner": "synthetic"}

    def unavailable(*args, **kwargs):
        raise ImportError("synthetic missing optional backend")

    result = desktop.run_baseline(args, factories={"tflite_fp32": Runner, "onnx_fp32": unavailable})
    assert result["platform"] == "host" and result["status"] == "ok" and len(calls) == 6
    assert result["backends"]["onnx_fp32"]["status"] == "unavailable"
    files[0].write_bytes(b"tamper")
    with pytest.raises(ValueError, match="hash mismatch"):
        desktop.run_baseline(args, factories={"tflite_fp32": Runner})


def test_host_rejects_real_inputs_before_loading_model(tmp_path):
    write_json(tmp_path / "input_manifest.json", {"schema": "nova508.e01.phone_inputs/v1", "kind": "real"})
    with pytest.raises(ValueError, match="synthetic"):
        desktop.run_baseline(SimpleNamespace(inputs=str(tmp_path)))

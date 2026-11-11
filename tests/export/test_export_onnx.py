"""단계 2: tiny 대역 · 합성 입력 · PyTorch → ONNX · ONNX Runtime 대조."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
import torch

from export import compare, runners, standin, synth, to_onnx

NC = 8


@pytest.fixture(scope="module")
def tiny_onnx(net_guard, tmp_path_factory):
    model = standin.build_tiny(nc=NC, imgsz=(64, 64), seed=0)
    path = tmp_path_factory.mktemp("onnx") / "tiny.onnx"
    info = to_onnx.export_onnx(model, imgsz=(64, 64), path=path, opset=17)
    return model, path, info


def test_tiny_raw_output_shape():
    model = standin.build_tiny(nc=NC, imgsz=(64, 96), seed=0)
    with torch.no_grad():
        y = model(torch.zeros(1, 3, 64, 96))
    anchors = sum((64 // s) * (96 // s) for s in (8, 16, 32))
    assert tuple(y.shape) == (1, 4 + NC, anchors)


def test_tiny_is_deterministic_by_seed():
    a = standin.build_tiny(nc=NC, imgsz=(64, 64), seed=3)
    b = standin.build_tiny(nc=NC, imgsz=(64, 64), seed=3)
    x = torch.from_numpy(synth.make_inputs("noise", n=1, h=64, w=64, seed=0))
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def test_tiny_output_not_degenerate():
    model = standin.build_tiny(nc=NC, imgsz=(64, 64), seed=0)
    x = torch.from_numpy(synth.make_inputs("pattern", n=4, h=64, w=64, seed=0))
    with torch.no_grad():
        y = model(x).numpy()
    groups = compare.channel_groups("raw", NC)
    for name, sl in groups.items():
        assert y[:, sl, :].std() > 1e-4, name


@pytest.mark.parametrize("kind", synth.KINDS)
def test_synth_inputs_deterministic_and_in_range(kind):
    a = synth.make_inputs(kind, n=3, h=32, w=48, seed=7)
    b = synth.make_inputs(kind, n=3, h=32, w=48, seed=7)
    assert a.dtype == np.float32 and a.shape == (3, 3, 32, 48)
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_pattern_inputs_are_asymmetric():
    # 레이아웃(NCHW↔NHWC · H↔W) 오류를 잡으려면 뒤집어도 같지 않은 입력이 필요하다.
    x = synth.make_inputs("pattern", n=1, h=48, w=48, seed=0)[0]
    assert not np.allclose(x, x.transpose(0, 2, 1))
    assert not np.allclose(x, x[:, ::-1, :])
    assert not np.allclose(x, x[:, :, ::-1])


def test_onnx_export_passes_checker(tiny_onnx):
    _, path, info = tiny_onnx
    onnx.checker.check_model(onnx.load(str(path)))
    assert info["opset"] == 17
    assert info["exporter"] == "torchscript"
    assert info["input_shape"] == [1, 3, 64, 64]


def test_ort_matches_torch_within_fp32_tolerance(tiny_onnx):
    model, path, _ = tiny_onnx
    ref, ort = runners.TorchRunner(model), runners.OrtRunner(path)
    tol = compare.load_tolerances()["onnx_fp32"]
    for kind in synth.KINDS:
        x = synth.make_inputs(kind, n=4, h=64, w=64, seed=1)
        metrics = compare.compare_batch(ref, ort, x, output_kind="raw", nc=NC)
        verdict = compare.judge(metrics, tol)
        assert verdict["pass"], (kind, verdict)


def test_rectangular_input_parity(net_guard, tmp_path):
    model = standin.build_tiny(nc=NC, imgsz=(64, 128), seed=0)
    path = tmp_path / "tiny_rect.onnx"
    to_onnx.export_onnx(model, imgsz=(64, 128), path=path, opset=17)
    x = synth.make_inputs("pattern", n=2, h=64, w=128, seed=2)
    metrics = compare.compare_batch(
        runners.TorchRunner(model), runners.OrtRunner(path), x, output_kind="raw", nc=NC
    )
    assert compare.judge(metrics, compare.load_tolerances()["onnx_fp32"])["pass"]


def test_judge_rejects_perturbed_output():
    # 음성 대조: 허용오차를 넘는 차이는 실패로 판정돼야 한다.
    rng = np.random.default_rng(0)
    ref = rng.random((2, 4 + NC, 84)).astype(np.float32)
    bad = ref.copy()
    bad[:, 0, 0] += 0.5 * np.abs(ref[:, :4]).max()
    metrics = compare.compare_arrays(ref, bad, output_kind="raw", nc=NC)
    verdict = compare.judge(metrics, compare.load_tolerances()["onnx_fp32"])
    assert not verdict["pass"]
    assert any("box" in r for r in verdict["reasons"])


def test_tolerances_are_marked_provisional():
    tol = compare.load_tolerances()
    assert set(tol) >= {"onnx_fp32", "tflite_fp32", "tflite_fp16", "tflite_int8_float_io",
                        "tflite_int8_int_io"}
    assert compare.tolerance_status() == "provisional"

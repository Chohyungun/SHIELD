"""단계 3: ONNX → onnx2tf → TFLite FP32 · FP16, LiteRT Interpreter 로 PyTorch · ONNX 와 대조."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from export import compare, runners, standin, synth, to_onnx, to_tflite

NC = 8
HW = (64, 96)  # 직사각 — H · W 를 바꿔 쓰는 레이아웃 오류가 shape 에서 드러나게


@pytest.fixture(scope="module")
def tiny_tflite(net_guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("tflite")
    model = standin.build_tiny(nc=NC, imgsz=HW, seed=0)
    onnx_path = out / "tiny.onnx"
    onnx_info = to_onnx.export_onnx(model, imgsz=HW, path=onnx_path)
    info = to_tflite.convert(onnx_path, out, stem="tiny", precisions=("fp32", "fp16"))
    return model, onnx_path, onnx_info, info


def test_artifacts_named_by_stem_and_precision(tiny_tflite):
    _, _, _, info = tiny_tflite
    assert set(info["artifacts"]) == {"fp32", "fp16"}
    for prec, path in info["artifacts"].items():
        assert path.name == f"tiny_{prec}.tflite"
        assert path.stat().st_size > 0
    # 작업 디렉터리(saved_model 등) 는 지운다
    assert sorted(p.name for p in info["artifacts"]["fp32"].parent.iterdir()) == [
        "tiny.onnx", "tiny_fp16.tflite", "tiny_fp32.tflite"]


def test_onnx_is_slimmed(tiny_tflite):
    _, _, onnx_info, _ = tiny_tflite
    assert onnx_info["onnxslim"]


def test_onnx2tf_dummy_data_is_synthetic_and_patch_restored(tiny_tflite):
    _, _, _, info = tiny_tflite
    dummy = info["onnx2tf_dummy_data"]
    assert dummy["source"] == "synthetic-pattern" and dummy["calls"] >= 1
    mod = importlib.import_module(to_tflite.O2T_MODULE)
    common = importlib.import_module("onnx2tf.utils.common_functions")
    assert mod.download_test_image_data is common.download_test_image_data


def test_tflite_io_layout(tiny_tflite):
    _, _, _, info = tiny_tflite
    r = runners.LiteRtRunner(info["artifacts"]["fp32"])
    assert r.inp["shape"].tolist() == [1, HW[0], HW[1], 3]  # NHWC
    anchors = sum((HW[0] // s) * (HW[1] // s) for s in (8, 16, 32))
    assert [o["shape"].tolist() for o in r.outs] == [[1, 4 + NC, anchors]]


@pytest.mark.parametrize("prec", ["fp32", "fp16"])
def test_tflite_matches_torch(tiny_tflite, prec):
    model, _, _, info = tiny_tflite
    tol = compare.load_tolerances()[f"tflite_{prec}"]
    ref, lite = runners.TorchRunner(model), runners.LiteRtRunner(info["artifacts"][prec])
    for kind in synth.KINDS:
        x = synth.make_inputs(kind, n=3, h=HW[0], w=HW[1], seed=11)
        verdict = compare.judge(compare.compare_batch(ref, lite, x, "raw", NC), tol)
        assert verdict["pass"], (prec, kind, verdict)


def test_tflite_matches_onnx(tiny_tflite):
    # 원인 구분용: ONNX 와도 맞으면 오차가 onnx2tf 단계에서 생기지 않았다는 뜻이다.
    _, onnx_path, _, info = tiny_tflite
    x = synth.make_inputs("pattern", n=3, h=HW[0], w=HW[1], seed=12)
    metrics = compare.compare_batch(runners.OrtRunner(onnx_path),
                                    runners.LiteRtRunner(info["artifacts"]["fp32"]), x, "raw", NC)
    assert compare.judge(metrics, compare.load_tolerances()["tflite_fp32"])["pass"]


def test_layout_error_would_be_detected(tiny_tflite):
    # 음성 대조: 좌우가 뒤집힌 입력을 넣은 것과 같은 레이아웃 오류는 허용오차에서 걸린다.
    model, _, _, info = tiny_tflite
    x = synth.make_inputs("pattern", n=1, h=HW[0], w=HW[1], seed=13)
    ref = runners.TorchRunner(model).run(x)[0]
    flipped = runners.LiteRtRunner(info["artifacts"]["fp32"]).run(np.ascontiguousarray(x[..., ::-1]))[0]
    verdict = compare.judge(compare.compare_arrays(ref, flipped, "raw", NC),
                            compare.load_tolerances()["tflite_fp32"])
    assert not verdict["pass"]


def test_runner_rejects_wrong_input_shape(tiny_tflite):
    _, _, _, info = tiny_tflite
    r = runners.LiteRtRunner(info["artifacts"]["fp32"])
    with pytest.raises(ValueError):
        r.run(np.zeros((1, 3, HW[1], HW[0]), np.float32))


def test_unknown_precision_rejected(tmp_path):
    with pytest.raises(ValueError):
        to_tflite.convert(tmp_path / "x.onnx", tmp_path, stem="x", precisions=("fp8",))

"""단계 4: INT8(합성 보정 smoke) · 보정 split 가드 · 폰 INT8 허용치의 float I/O / 정수 I/O 분리(검증 항목)."""

from __future__ import annotations

import numpy as np
import pytest

from export import calib, compare, runners, standin, synth, to_onnx, to_tflite

NC = 8
HW = (64, 96)


@pytest.fixture(scope="module")
def tiny_int8(net_guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("int8")
    model = standin.build_tiny(nc=NC, imgsz=HW, seed=0)
    onnx_path = out / "tiny.onnx"
    to_onnx.export_onnx(model, imgsz=HW, path=onnx_path)
    cal = calib.synthetic(n=8, h=HW[0], w=HW[1], seed=5)
    info = to_tflite.convert(onnx_path, out, stem="tiny", precisions=("int8",),
                             calibration=cal.data)
    return model, cal, info


def test_int8_requires_explicit_calibration(tmp_path):
    with pytest.raises(ValueError, match="calibration"):
        to_tflite.convert(tmp_path / "x.onnx", tmp_path, stem="x", precisions=("int8",))


def test_int8_produces_float_io_and_int_io_artifacts(tiny_int8):
    _, _, info = tiny_int8
    assert set(info["artifacts"]) == {"int8", "int8io"}
    f_io = runners.LiteRtRunner(info["artifacts"]["int8"])
    i_io = runners.LiteRtRunner(info["artifacts"]["int8io"])
    assert f_io.input_dtype == np.float32
    assert f_io.info()["output_dtypes"] == ["float32"]
    assert i_io.input_dtype == np.int8
    assert i_io.info()["output_dtypes"] == ["int8"]
    assert info["artifacts"]["int8"].read_bytes() != info["artifacts"]["int8io"].read_bytes()


@pytest.mark.parametrize("prec", ["int8", "int8io"])
def test_int8_smoke_runs_and_is_record_only(tiny_int8, prec):
    model, _, info = tiny_int8
    x = synth.make_inputs("pattern", n=2, h=HW[0], w=HW[1], seed=21)
    metrics = compare.compare_batch(runners.TorchRunner(model),
                                    runners.LiteRtRunner(info["artifacts"][prec]), x, "raw", NC)
    assert metrics["finite"]
    key = "tflite_int8_float_io" if prec == "int8" else "tflite_int8_int_io"
    verdict = compare.judge(metrics, compare.load_tolerances()[key])
    assert verdict == {"pass": True, "role": "record", "reasons": []}


def test_synthetic_calibration_is_marked_smoke_only(tiny_int8):
    _, cal, info = tiny_int8
    assert cal.descriptor["source"] == "synthetic"
    assert cal.descriptor["smoke_only"] is True
    assert cal.data.shape == (8, 3, *HW) and cal.data.dtype == np.float32
    assert info["calibration"]["n"] == 8


# --- 보정 split 가드 (평가 자산 격리, docs/REPRODUCIBILITY.md 불변조건 2) ---

def _records(splits):
    return [{"id": f"img{i:03d}", "split": s} for i, s in enumerate(splits)]


@pytest.mark.parametrize("bad", ["val", "test", "holdout", None, "TRAIN"])
def test_calibration_rejects_non_train(bad):
    recs = _records(["train"] * 5) + [{"id": "x", "split": bad} if bad else {"id": "x"}]
    with pytest.raises(calib.CalibrationLeakError):
        calib.check_train_only(recs)


def test_calibration_selection_deterministic_and_train_only():
    recs = _records(["train"] * 20)
    a = calib.select_ids(recs, n=5, seed=3)
    b = calib.select_ids(recs, n=5, seed=3)
    assert a == b and len(a["ids"]) == 5 and len(a["ids_sha256"]) == 64
    assert calib.select_ids(recs, n=5, seed=4)["ids"] != a["ids"]
    with pytest.raises(ValueError):
        calib.select_ids(recs, n=21, seed=0)


def test_real_data_calibration_is_fail_closed():
    with pytest.raises(calib.RealDataNotApproved):
        calib.from_manifest("anything.jsonl", n=10, seed=0)


# --- 폰 비교 허용치: float I/O 와 정수 I/O 를 나눈다 (검증 항목) ---

def test_phone_tolerance_key_routing():
    k = compare.phone_tolerance_key
    assert k("int8", "float32", "cpu") == "int8_float_io"
    assert k("int8", "int8", "nnapi") == "int8_int_io"
    assert k("fp32", "float32", "cpu") == "cpu_fp32"
    assert k("fp16", "float32", "cpu") == "cpu_fp16"
    assert k("fp32", "float32", "gpu", precision_loss_allowed=True) == "gpu_precision_loss_allowed"
    assert k("fp32", "float32", "gpu", precision_loss_allowed=False) == "cpu_fp32"


def test_phone_int8_float_io_fixture(tiny_int8):
    _, _, info = tiny_int8
    r = runners.LiteRtRunner(info["artifacts"]["int8"])
    x = synth.make_inputs("pattern", n=1, h=HW[0], w=HW[1], seed=22)
    a, b = r.run(x)[0], r.run(x)[0]
    tol = compare.load_tolerances("phone")["int8_float_io"]
    assert compare.judge(compare.compare_arrays(a, b, "raw", NC), tol)["pass"]
    bad = b.copy()
    bad[:, 0, :] += 0.05 * np.abs(a[:, :4]).max()
    assert not compare.judge(compare.compare_arrays(a, bad, "raw", NC), tol)["pass"]


def test_phone_int8_int_io_fixture(tiny_int8):
    _, _, info = tiny_int8
    r = runners.LiteRtRunner(info["artifacts"]["int8io"], raw_output=True)
    x = synth.make_inputs("pattern", n=1, h=HW[0], w=HW[1], seed=23)
    a, b = r.run(x)[0], r.run(x)[0]
    assert a.dtype == np.int8
    tol = compare.load_tolerances("phone")["int8_int_io"]
    assert compare.judge({"finite": True, "quant_steps": compare.quant_step_error(a, b)}, tol)["pass"]
    bad = np.clip(b.astype(np.int16) + 3, -128, 127).astype(np.int8)
    steps = compare.quant_step_error(a, bad)
    assert steps == 3
    assert not compare.judge({"finite": True, "quant_steps": steps}, tol)["pass"]

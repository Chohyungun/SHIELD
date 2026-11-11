"""단계 7: YOLO 대역(ultralytics YAML, 랜덤 초기화) — 출력 꼴 · 변환 · INT8 좌표 단위.

무거운 변환은 resource_heavy(검토 책임자 게이트에서만). 빠른 시험은 래퍼 · 패치 · e2e 비교 규칙만 본다.
수치는 합성 입력 · 랜덤 초기화 대역의 것이며 정확도 · 폰 성능 주장이 아니다.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from export import calib, cli, compare, runners, standin, synth, to_onnx, to_tflite

NC = 8


# --- 빠른 시험 ------------------------------------------------------------------------------

def test_normalize_coords_wrapper_divides_box_channels_only():
    tiny = standin.build_tiny(nc=NC, imgsz=(64, 96), seed=0)
    wrapped = standin.NormalizeCoords(tiny, (64, 96), end2end=False).eval()
    x = torch.from_numpy(synth.make_inputs("pattern", n=1, h=64, w=96, seed=0))
    with torch.no_grad():
        a, b = tiny(x), wrapped(x)
    scale = torch.tensor([96.0, 64.0, 96.0, 64.0]).view(1, 4, 1)
    assert torch.allclose(b[:, :4], a[:, :4] / scale)
    assert torch.equal(b[:, 4:], a[:, 4:])


def test_normalize_coords_wrapper_e2e_layout():
    class Fake(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[[64.0, 32.0, 128.0, 64.0, 0.75, 3.0]]])

    out = standin.NormalizeCoords(Fake(), (64, 128), end2end=True)(torch.zeros(1))
    assert out.tolist() == [[[0.5, 0.5, 1.0, 1.0, 0.75, 3.0]]]


def test_topk_patch_is_in_memory_and_restored():
    mod = importlib.import_module("onnx2tf.ops.TopK")
    orig = mod.make_node
    with to_tflite.topk_scalar_patch() as state:
        assert state["applied"] is True
        assert mod.make_node is not orig
    assert mod.make_node is orig
    import inspect

    assert to_tflite.TOPK_BUG in inspect.getsource(mod)  # site-packages 파일은 그대로


def test_e2e_sorted_compare_ignores_topk_order():
    rng = np.random.default_rng(0)
    ref = rng.random((1, 5, 6)).astype(np.float32)
    ref[..., 5] = np.arange(5)
    shuffled = ref[:, ::-1].copy()
    m = compare.compare_e2e_sorted(ref, shuffled)
    assert m["score_sorted_max_abs"] == 0.0 and m["class_integral"]
    assert compare.compare_arrays(ref, shuffled, "e2e", NC)["box"]["cosine"] < 0.999


def test_cli_rejects_e2e_config(tmp_path):
    cfg = cli.load_config("export/configs/standin_yolo11n_640.yaml")
    cfg["output"]["kind"] = "e2e"
    with pytest.raises(NotImplementedError):
        cli.build_model(cfg)


# --- 무거운 시험(검토 책임자 게이트) ------------------------------------------------------------------

def _convert(model, hw, out, precisions, calibration=None):
    to_onnx.export_onnx(model, hw, out / "m.onnx")
    return to_tflite.convert(out / "m.onnx", out, "m", precisions=precisions, calibration=calibration)


@pytest.mark.resource_heavy
@pytest.mark.parametrize("hw", [(640, 640), (288, 640)])
def test_yolo11n_raw_fp32_fp16_parity(net_guard, tmp_path, hw):
    model = standin.build_ultralytics("yolo11n.yaml", nc=NC, seed=0)
    info = _convert(model, hw, tmp_path, ("fp32", "fp16"))
    anchors = sum((hw[0] // s) * (hw[1] // s) for s in (8, 16, 32))
    x = synth.make_inputs("pattern", n=2, h=hw[0], w=hw[1], seed=1)
    tols = compare.load_tolerances()
    for prec in ("fp32", "fp16"):
        r = runners.LiteRtRunner(info["artifacts"][prec])
        assert [o["shape"].tolist() for o in r.outs] == [[1, 4 + NC, anchors]]
        verdict = compare.judge(compare.compare_batch(runners.TorchRunner(model), r, x, "raw", NC),
                                tols[f"tflite_{prec}"])
        assert verdict["pass"], (hw, prec, verdict)


@pytest.mark.resource_heavy
def test_yolo26n_end2end_shape_and_conversion(net_guard, tmp_path):
    # 게이트 학습 적대 검토 3: YOLO26 end2end 출력 꼴 확정(fuse 전에 end2end 를 켜야 한다).
    model = standin.build_ultralytics("yolo26n.yaml", nc=NC, seed=0, end2end=True)
    with torch.no_grad():
        assert tuple(model(torch.zeros(1, 3, 320, 320)).shape) == (1, 300, 6)
    info = _convert(model, (320, 320), tmp_path, ("fp32", "fp16"))
    assert info["onnx2tf_patches"] == ["TopK k_tensor scalar (in-memory)"]
    x = synth.make_inputs("pattern", n=2, h=320, w=320, seed=1)
    ref = np.concatenate([runners.TorchRunner(model).run(x[i:i + 1])[0] for i in range(2)])
    for prec in ("fp32", "fp16"):
        r = runners.LiteRtRunner(info["artifacts"][prec])
        assert [o["shape"].tolist() for o in r.outs] == [[1, 300, 6]]
        got = np.concatenate([r.run(x[i:i + 1])[0] for i in range(2)])
        m = compare.compare_e2e_sorted(ref, got)
        assert m["finite"] and m["class_integral"]
        assert m["score_sorted_max_abs"] < (1e-5 if prec == "fp32" else 1e-3)


@pytest.mark.resource_heavy
def test_int8_pixel_coords_collapse_scores_normalized_preserve(net_guard, tmp_path):
    # 점수를 0.5 로 둔 대역: 픽셀 좌표(0–320) 와 점수가 한 텐서면 INT8 에서 점수가 0 으로 뭉개지고,
    # 정규화 좌표(0–1) 면 점수가 보존된다(스펙 §2-7 3 · 구현 규약).
    hw = (320, 320)
    cal = calib.synthetic(n=16, h=hw[0], w=hw[1], seed=5)
    x = synth.make_inputs("pattern", n=2, h=hw[0], w=hw[1], seed=1)
    cos = {}
    for norm in (False, True):
        model = standin.build_ultralytics("yolo11n.yaml", nc=NC, seed=0, normalize_coords=norm,
                                          imgsz=hw, cls_bias=0.0)
        out = tmp_path / ("norm" if norm else "pix")
        out.mkdir()
        info = _convert(model, hw, out, ("int8",), calibration=cal.data)
        met = compare.compare_batch(runners.TorchRunner(model), runners.LiteRtRunner(info["artifacts"]["int8"]),
                                    x, "raw", NC)
        cos[norm] = (met["score"]["cosine"], met["box"]["cosine"])
    assert cos[False][0] < 0.5
    assert cos[True][0] > 0.99
    assert cos[True][1] > 0.99  # head 안 정규화(concat 전) — 상자도 보존(1102a)


@pytest.mark.resource_heavy
def test_cli_yolo11n_640(net_guard, tmp_path):
    out = tmp_path / "run"
    assert cli.main(["convert", "--config", "export/configs/standin_yolo11n_640.yaml", "--out", str(out)]) == 0
    assert cli.main(["verify", "--dir", str(out)]) == 0


@pytest.mark.parametrize("hw", [(320, 320), (288, 640)])
def test_head_normalized_coords_match_wrapper_before_concat(net_guard, hw):
    # INT8: 픽셀 상자와 점수가 head 안 concat 에서 한 scale 을 쓰면 상자가 포화된다(1102a M 모델 실측).
    # 그래서 정규화는 concat 전에(head 상자 복원 단계) 한다. float 에서는 래퍼(concat 뒤 나눔) 와 같아야 한다.
    head_norm = standin.build_ultralytics("yolo11n.yaml", nc=1, seed=0, normalize_coords=True, imgsz=hw)
    wrapped = standin.NormalizeCoords(standin.build_ultralytics("yolo11n.yaml", nc=1, seed=0), hw,
                                      end2end=False).eval()
    assert not isinstance(head_norm, standin.NormalizeCoords)
    x = torch.rand(1, 3, *hw)
    with torch.no_grad():
        a, b = head_norm(x), wrapped(x)
    assert torch.allclose(a, b, atol=1e-5)

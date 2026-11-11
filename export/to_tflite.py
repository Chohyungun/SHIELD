"""ONNX → TFLite(FP32 · FP16 · INT8) via onnx2tf.

외부 호출 차단: onnx2tf 1.28.8 은 입력이 4D · batch ≤ 20 · 채널 3 인 모델이면 INT8 여부와 상관없이
더미 추론용 COCO 표본(20×128×128×3)을 GitHub/Wasabi 에서 받는다(onnx2tf.py 1093행 → common_functions
`download_test_image_data`). 변환하는 동안 그 함수를 seed 고정 합성 배열로 바꿔 둔다. INT8 보정은 이
대체물을 쓰지 않는다 — 보정 데이터를 반드시 넘기고, 넘기지 않으면 변환 전에 거부한다.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import shutil
import tempfile
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from export import env, synth

O2T_MODULE = "onnx2tf.onnx2tf"
DUMMY_SHAPE = (20, 128, 128, 3)  # onnx2tf 가 받는 표본과 같은 꼴(NHWC)
PRECISIONS = ("fp32", "fp16", "int8")


def dummy_inference_data(seed: int = 0) -> np.ndarray:
    n, h, w, _ = DUMMY_SHAPE
    return np.ascontiguousarray(synth.make_inputs("pattern", n, h, w, seed).transpose(0, 2, 3, 1))


@contextlib.contextmanager
def offline_onnx2tf(seed: int = 0) -> Iterator[dict]:
    """onnx2tf 의 표본 다운로드 함수를 합성 배열 반환으로 바꾼다. 호출 횟수를 기록한다."""
    mod = importlib.import_module(O2T_MODULE)
    calls = {"dummy_data_calls": 0}

    def _synthetic() -> np.ndarray:
        calls["dummy_data_calls"] += 1
        return dummy_inference_data(seed)

    orig = mod.download_test_image_data
    mod.download_test_image_data = _synthetic
    try:
        yield calls
    finally:
        mod.download_test_image_data = orig


TOPK_BUG = "k_tensor = int(k_tensor) \\"
TOPK_FIX = "k_tensor = int(np.asarray(k_tensor).reshape(-1)[0]) \\"


@contextlib.contextmanager
def topk_scalar_patch() -> Iterator[dict]:
    """onnx2tf 1.28.8 TopK 변환의 `int(k_tensor)` 가 1 원소 배열에서 실패한다(YOLO26 end2end, 단계 7 시행).
    ultralytics 는 site-packages 파일을 고쳐 쓰지만(`utils/export/tensorflow.py`), 여기서는 공용 .venv 를
    건드리지 않고 변환 동안만 메모리에서 같은 수정을 적용하고 원래 함수로 되돌린다."""
    import inspect

    mod = importlib.import_module("onnx2tf.ops.TopK")
    orig = mod.make_node
    state = {"applied": False}
    src = inspect.getsource(mod)
    if TOPK_BUG in src:
        ns = dict(mod.__dict__)
        exec(compile(src.replace(TOPK_BUG, TOPK_FIX), mod.__file__, "exec"), ns)  # noqa: S102
        mod.make_node = ns["make_node"]
        state["applied"] = True
    try:
        yield state
    finally:
        mod.make_node = orig


def _calib_npy(calib_nchw: np.ndarray, work: Path) -> Path:
    if calib_nchw.ndim != 4 or calib_nchw.shape[1] != 3:
        raise ValueError(f"calibration must be NCHW [N,3,H,W], got {calib_nchw.shape}")
    path = work / "calib_nhwc.npy"
    np.save(path, np.ascontiguousarray(calib_nchw.transpose(0, 2, 3, 1), np.float32))
    return path


def convert(onnx_path: str | os.PathLike, out_dir: str | os.PathLike, stem: str,
            precisions: Sequence[str] = ("fp32", "fp16"), calibration: np.ndarray | None = None,
            quant_type: str = "per-channel", input_name: str = "images",
            dummy_seed: int = 0) -> dict:
    """onnx2tf 로 변환해 `<stem>_<precision>.tflite` 로 out_dir 에 둔다. 산출물 정보를 돌려준다.

    calibration: INT8 일 때 필수. NCHW float32 [0,1], 앱과 같은 전처리를 거친 train 범위 표본
    (1단계는 합성). INT8 산출물은 둘: `_int8`(float32 입출력, 주 산출물) · `_int8io`(int8 입출력).
    """
    unknown = set(precisions) - set(PRECISIONS)
    if unknown:
        raise ValueError(f"unknown precisions {sorted(unknown)}")
    want_int8 = "int8" in precisions
    if want_int8 and calibration is None:
        raise ValueError("INT8 requires explicit calibration data (no implicit sample download)")

    env.apply_offline_env()
    import onnx2tf  # noqa: F401  (env 를 세운 뒤 import)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="o2t_", dir=out_dir))
    kwargs = {
        "input_onnx_file_path": str(onnx_path),
        "output_folder_path": str(work / "tf"),
        "copy_onnx_input_output_names_to_tflite": True,
        "non_verbose": True,
        "not_use_onnxsim": True,  # 단순화는 to_onnx 의 onnxslim 에서 이미 했다
        "output_signaturedefs": True,  # ultralytics saved_model 경로와 같은 설정
    }
    if want_int8:
        npy = _calib_npy(calibration, work)
        kwargs.update(
            output_integer_quantized_tflite=True,
            quant_type=quant_type,
            # [입력 이름, npy, mean, std] — 이미 [0,1] 정규화된 값이므로 mean 0 · std 1
            custom_input_op_name_np_data_path=[[input_name, str(npy), [[[[0.0, 0.0, 0.0]]]],
                                                [[[[1.0, 1.0, 1.0]]]]]],
        )
    try:
        with offline_onnx2tf(dummy_seed) as calls, topk_scalar_patch() as topk, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = importlib.import_module(O2T_MODULE)
            mod.convert(**kwargs)
        produced = {p.name: p for p in (work / "tf").glob("*.tflite")}
        onnx_stem = Path(onnx_path).stem
        # 정확한 이름으로 고른다 — 접미사 비교는 _integer_quant 가 _full_integer_quant 에도 걸린다.
        names = {"fp32": "float32", "fp16": "float16", "int8": "integer_quant",
                 "int8io": "full_integer_quant"}
        wanted = [p for p in precisions if p != "int8"] + (["int8", "int8io"] if want_int8 else [])
        artifacts = {}
        for prec in wanted:
            src = produced.get(f"{onnx_stem}_{names[prec]}.tflite")
            if src is None:
                raise RuntimeError(f"onnx2tf produced no {names[prec]} (got {sorted(produced)})")
            dst = out_dir / f"{stem}_{prec}.tflite"
            shutil.copyfile(src, dst)
            artifacts[prec] = dst
    finally:
        shutil.rmtree(work, ignore_errors=True)

    import onnx2tf as _o2t
    import tensorflow as tf

    return {
        "artifacts": artifacts,
        "onnx2tf": getattr(_o2t, "__version__", "?"),
        "tensorflow": tf.__version__,
        "quant_type": quant_type if want_int8 else None,
        "onnx2tf_patches": ["TopK k_tensor scalar (in-memory)"] if topk["applied"] else [],
        "onnx2tf_dummy_data": {"source": "synthetic-pattern", "seed": dummy_seed,
                               "shape": list(DUMMY_SHAPE), "calls": calls["dummy_data_calls"]},
        "calibration": None if not want_int8 else {"n": int(calibration.shape[0]),
                                                   "shape": list(calibration.shape)},
    }

"""대조 실행기. 입력은 항상 NCHW float32 `[1, 3, H, W]`, 출력은 numpy 배열 목록.

ONNX 는 ONNX Runtime, TFLite 는 LiteRT Interpreter 로 각각 실행한다(TFLite → ONNX 역변환 없음).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


class TorchRunner:
    """기준값: PyTorch FP32 CPU(MPS 미사용)."""

    name = "torch_fp32"

    def __init__(self, model: nn.Module) -> None:
        self.model = model.eval().cpu().float()

    @torch.no_grad()
    def run(self, x: np.ndarray) -> list[np.ndarray]:
        y = self.model(torch.from_numpy(np.ascontiguousarray(x, np.float32)))
        ys = y if isinstance(y, (list, tuple)) else (y,)
        return [t.detach().cpu().numpy() for t in ys]

    def info(self) -> dict:
        return {"runner": self.name, "torch": torch.__version__, "device": "cpu"}


class OrtRunner:
    name = "onnxruntime_cpu"

    def __init__(self, path: str | os.PathLike, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.graph_opt = str(opts.graph_optimization_level)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input_name: np.ascontiguousarray(x, np.float32)})

    def info(self) -> dict:
        import onnxruntime as ort

        return {"runner": self.name, "onnxruntime": ort.__version__, "threads": self.threads,
                "graph_optimization_level": self.graph_opt}


class LiteRtRunner:
    """LiteRT Interpreter. onnx2tf 산출물은 NHWC 입력이므로 NCHW → NHWC 로 바꿔 넣는다.

    int8 · uint8 입출력이면 텐서의 scale/zero_point 로 양자화 · 역양자화한다.
    `raw_output=True` 면 정수 출력을 그대로 돌려준다(정수 I/O 의 step 비교용).
    """

    name = "litert_cpu"

    def __init__(self, path: str | os.PathLike, threads: int = 1, raw_output: bool = False) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self.path = Path(path)
        self.threads = threads
        self.raw_output = raw_output
        self.interp = Interpreter(model_path=str(self.path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()

    @property
    def input_dtype(self) -> np.dtype:
        return np.dtype(self.inp["dtype"])

    def _quantize(self, x: np.ndarray) -> np.ndarray:
        scale, zp = self.inp["quantization"]
        info = np.iinfo(self.input_dtype)
        q = np.round(x / scale + zp)
        return np.clip(q, info.min, info.max).astype(self.input_dtype)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        nhwc = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)), np.float32)
        if tuple(self.inp["shape"]) != nhwc.shape:
            raise ValueError(f"input shape {nhwc.shape} != model {tuple(self.inp['shape'])}")
        if self.input_dtype != np.float32:
            nhwc = self._quantize(nhwc)
        self.interp.set_tensor(self.inp["index"], nhwc)
        self.interp.invoke()
        results = []
        for od in self.outs:
            y = self.interp.get_tensor(od["index"]).copy()
            if y.dtype != np.float32 and not self.raw_output:
                scale, zp = od["quantization"]
                y = (y.astype(np.float32) - zp) * scale
            results.append(y)
        return results

    def output_quantization(self) -> list[tuple[float, int]]:
        return [tuple(od["quantization"]) for od in self.outs]

    def info(self) -> dict:
        import ai_edge_litert

        return {"runner": self.name, "ai_edge_litert": getattr(ai_edge_litert, "__version__", "?"),
                "threads": self.threads, "input_dtype": str(self.input_dtype),
                "output_dtypes": [str(np.dtype(o["dtype"])) for o in self.outs]}

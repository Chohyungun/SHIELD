"""PyTorch → ONNX. batch 1 정적 shape, opset 고정, TorchScript exporter(dynamo=False), onnxslim 단순화.

- dynamo exporter 는 onnxscript 가 필요한데 공용 .venv 에 없다. exporter 모드는 manifest 에 남긴다.
- onnxslim: onnx2tf 1.28.8 은 단순화하지 않은 그래프(YOLO11n 의 dbox × strides 등) 에서 3D 텐서 축을
  잘못 바꿔 실패한다(단계 3 시행). ultralytics 의 saved_model 경로도 onnxslim → onnx2tf(not_use_onnxsim)
  순서를 쓴다(`ultralytics/utils/export/tensorflow.py`).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import onnx
import torch
from torch import nn

DEFAULT_OPSET = 17


def export_onnx(model: nn.Module, imgsz: Sequence[int], path: str | os.PathLike,
                opset: int = DEFAULT_OPSET, input_name: str = "images",
                output_names: Sequence[str] = ("output0",), simplify: bool = True) -> dict:
    h, w = int(imgsz[0]), int(imgsz[1])
    path = Path(path)
    model = model.eval()
    dummy = torch.zeros(1, 3, h, w)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # TorchScript exporter 폐기 예고 경고
        torch.onnx.export(model, (dummy,), str(path), opset_version=opset, dynamo=False,
                          input_names=[input_name], output_names=list(output_names),
                          do_constant_folding=True)
    proto = onnx.load(str(path))
    slim_version = None
    if simplify:
        import onnxslim

        proto = onnxslim.slim(proto)
        onnx.save(proto, str(path))
        slim_version = onnxslim.__version__
    onnx.checker.check_model(proto)

    def _shape(v):
        return [d.dim_value for d in v.type.tensor_type.shape.dim]

    return {
        "opset": opset,
        "exporter": "torchscript",
        "input_name": input_name,
        "input_shape": _shape(proto.graph.input[0]),
        "output_names": [o.name for o in proto.graph.output],
        "output_shapes": [_shape(o) for o in proto.graph.output],
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxslim": slim_version,
    }

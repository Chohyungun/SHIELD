"""1단계 대역 모델(랜덤 초기화, 가중치 다운로드 없음).

- tiny: YOLO11 원출력 꼴 `[1, 4+nc, A]` 를 내는 작은 conv 검출기. 기본 시험용.
  좌표 4행 = cx, cy, w, h(입력 픽셀), 이어서 클래스별 점수(sigmoid). A = Σ (H/s)(W/s), s ∈ {8, 16, 32}.
- yolo11n-raw · yolo26n-e2e: ultralytics 내장 YAML 대역(build_ultralytics). 무거우므로 resource_heavy 시험만.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

STRIDES = (8, 16, 32)


class _ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, s: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class TinyDetector(nn.Module):
    """세 stride 의 head 를 앵커 축으로 이어 붙이는 작은 검출기(연산 꼴만 YOLO 와 비슷하게)."""

    def __init__(self, nc: int, imgsz: Sequence[int], width: int = 16) -> None:
        super().__init__()
        h, w = int(imgsz[0]), int(imgsz[1])
        if h % 32 or w % 32:
            raise ValueError(f"imgsz must be multiples of 32, got {(h, w)}")
        self.nc, self.imgsz = nc, (h, w)
        c = width
        self.stem = nn.Sequential(_ConvBNAct(3, c, 3, 2), _ConvBNAct(c, c, 3, 2))
        self.c3 = _ConvBNAct(c, 2 * c, 3, 2)
        self.c4 = _ConvBNAct(2 * c, 4 * c, 3, 2)
        self.c5 = _ConvBNAct(4 * c, 4 * c, 3, 2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.p4 = _ConvBNAct(8 * c, 4 * c, 1, 1)
        self.heads = nn.ModuleList(nn.Conv2d(ch, 4 + nc, 1) for ch in (2 * c, 4 * c, 4 * c))
        for i, s in enumerate(STRIDES):
            gy, gx = torch.meshgrid(torch.arange(h // s), torch.arange(w // s), indexing="ij")
            grid = torch.stack((gx, gy)).unsqueeze(0).float()  # [1, 2, h/s, w/s]
            self.register_buffer(f"offset{i}", (grid - 0.5) * s, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p3 = self.c3(self.stem(x))
        p4 = self.c4(p3)
        p5 = self.c5(p4)
        p4 = self.p4(torch.cat((p4, self.up(p5)), 1))
        outs = []
        for i, (feat, s) in enumerate(zip((p3, p4, p5), STRIDES)):
            # 좌표 복원: xy = (2σ − 0.5 + grid)·s 를 2s·σ + (grid − 0.5)·s 로 접어 상수 하나만 더한다.
            # onnx2tf 1.28.8 은 σ 뒤 Sub → Add(상수) 연속을 합치는 경로에서 상수 축을 잘못 바꿔
            # 변환이 실패한다(단계 3 시행, 보고서 §3). 수학적으로 같은 식이다.
            t_xy, t_wh, t_cls = self.heads[i](feat).split((2, 2, self.nc), 1)
            xy = t_xy.sigmoid() * (2 * s) + getattr(self, f"offset{i}")
            wh = (t_wh.sigmoid() * (2 * (4 * s) ** 0.5)) ** 2
            outs.append(torch.cat((xy, wh, t_cls.sigmoid()), 1).flatten(2))
        return torch.cat(outs, 2)


def build_tiny(nc: int = 8, imgsz: Sequence[int] = (64, 64), seed: int = 0,
               width: int = 16) -> TinyDetector:
    """seed 로 결정되는 랜덤 초기화 tiny 대역(eval 모드)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = TinyDetector(nc, imgsz, width)
    return model.eval()


@torch.no_grad()
def refresh_bn_stats(model: nn.Module, x: torch.Tensor, steps: int = 3) -> nn.Module:
    """출력이 상수로 퇴화한 랜덤 대역에서만: 합성 입력으로 BN running 통계만 갱신(가중치 불변)."""
    model.train()
    for _ in range(steps):
        model(x)
    return model.eval()


def build_ultralytics(yaml_name: str, nc: int = 8, seed: int = 0, end2end: bool = False,
                      normalize_coords: bool = False, imgsz: Sequence[int] | None = None,
                      cls_bias: float | None = None) -> nn.Module:
    """ultralytics 내장 YAML 로 랜덤 초기화 검출기를 만든다(가중치 다운로드 없음).

    export 꼴로 둔다: fuse, eval, head.export=True(단일 텐서 출력), head.format="onnx".
    end2end=True(YOLO26): fuse 전에 켠다 — fuse 가 쓰지 않는 head 를 지우므로 순서가 중요하다(단계 7 시행).
    출력은 [1, max_det, 6](x1, y1, x2, y2, score, class). False 면 [1, 4+nc, A].
    normalize_coords=True: 좌표 채널을 입력 크기로 나눈 0–1 출력(INT8 per-tensor 대비, 스펙 §2-7 3).
    cls_bias: 클래스 head 마지막 conv bias 를 이 값으로 둔다 — 랜덤 초기화 점수(~1e-3) 대신 0–1 사이 점수를
    흉내 내는 대역(INT8 점수 보존 시험 전용, 단계 7). 학습된 모델이 아니다.
    환경 변수(YOLO_OFFLINE · YOLO_AUTOINSTALL) 를 세운 뒤에 import 한다.
    """
    from export import env

    env.apply_offline_env()
    from ultralytics.nn.tasks import DetectionModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = DetectionModel(yaml_name, nc=nc, verbose=False)
    head = model.model[-1]
    if cls_bias is not None:
        for branch in (head.cv3, getattr(head, "one2one_cv3", None)):
            for seq in branch or []:
                seq[-1].bias.data.fill_(cls_bias)
    if end2end:
        head.end2end = True
    model = export_form(model, end2end=end2end, normalize_coords=normalize_coords, imgsz=imgsz)
    if end2end and not head.end2end:
        raise RuntimeError(f"{yaml_name}: model has no one-to-one head for end2end")
    return model


def export_form(model: nn.Module, end2end: bool = False, normalize_coords: bool = False,
                imgsz: Sequence[int] | None = None) -> nn.Module:
    """ultralytics DetectionModel 을 export 꼴로: fuse → eval → head.export(단일 텐서) → 선택적 좌표 정규화."""
    model = model.fuse(verbose=False).eval()
    head = model.model[-1]
    head.export = True
    head.format = "onnx"
    if normalize_coords:
        if imgsz is None:
            raise ValueError("normalize_coords needs imgsz")
        if end2end:
            return NormalizeCoords(model, imgsz, end2end).eval()
        normalize_in_head(head, imgsz)
    return model


def normalize_in_head(head: nn.Module, imgsz: Sequence[int]) -> None:
    """raw head 의 상자 복원에서 stride 대신 stride/(W, H) 를 곱해 concat 전에 0–1 좌표로 만든다.

    INT8 에서 head 안 concat(상자 · 점수) 은 한 scale 을 쓴다. 픽셀 상자(0–640) 를 concat 한 뒤 나누면(NormalizeCoords)
    점수 scale 에 맞춰 상자가 포화된다 — 1102a M 모델에서 상자 채널이 전부 0 이 됐다(좌표 규칙).
    예전 ultralytics tflite export 의 정규화와 같은 식: dist · anchor 에 stride/(W, H, W, H) 를 곱한다.
    """
    h, w = int(imgsz[0]), int(imgsz[1])
    wh = torch.tensor([w, h, w, h], dtype=torch.float32).view(1, 4, 1)

    def _get_decode_boxes(x):
        shape = x["feats"][0].shape
        if head.dynamic or head.shape != shape:
            from ultralytics.utils.tal import make_anchors

            head.anchors, head.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], head.stride, 0.5))
            head.shape = shape
        norm = head.strides / wh  # [1, 4, A]
        return head.decode_bboxes(head.dfl(x["boxes"]) * norm, head.anchors.unsqueeze(0) * norm[:, :2],
                                  x.get("angle"))

    head._get_decode_boxes = _get_decode_boxes


class NormalizeCoords(nn.Module):
    """좌표 채널을 입력 크기로 나눠 0–1 로 내보내는 export 전용 래퍼(점수 · 클래스는 그대로).

    raw [1, 4+nc, A]: 0~3 행(cx, cy, w, h) ÷ (W, H, W, H). e2e [1, K, 6]: 0~3 열(x1, y1, x2, y2) ÷ (W, H, W, H).
    앱은 sidecar output.coords="normalized" 를 보고 입력 크기를 다시 곱한다.
    """

    def __init__(self, model: nn.Module, imgsz: Sequence[int], end2end: bool) -> None:
        super().__init__()
        self.model, self.end2end = model, end2end
        h, w = int(imgsz[0]), int(imgsz[1])
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        self.register_buffer("scale", scale.view(1, 1, 4) if end2end else scale.view(1, 4, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.model(x)
        if self.end2end:
            return torch.cat((y[..., :4] / self.scale, y[..., 4:]), -1)
        return torch.cat((y[:, :4] / self.scale, y[:, 4:]), 1)

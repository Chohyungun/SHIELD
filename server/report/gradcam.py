"""Grad-CAM for individual detections from two-class YOLO11s phone models."""
from __future__ import annotations

import hashlib
import io
import platform
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageOps

MODEL_ID = "interim-fedavg-11s640-41ba5d1d512d-fp16"
MODEL_SHA = "0c5fe5694e04d6309d00e7f9293c741dc78f4ac85b67a41ba290c116b8151f1f"
CHECKPOINT_SHA = "41ba5d1d512d8f0d4239f7f1a373023a87e6e0057c0ed0c4e2508fed4d2e7e72"
METHOD = "yolo11-box-gradcam-v1"
CATEGORIES = (302, 303)
LAYERS = (16, 19, 22)


@dataclass
class Cam:
    reason: str | None = None
    layer: int | None = None
    anchor: int | None = None
    iou: float | None = None
    backend: str | None = None
    fallback: str | None = None
    pixels_sha256: str | None = None
    png_sha256: str | None = None
    png: bytes | None = None

    def facts(self):
        fields = asdict(self)
        fields.pop("png")
        return fields


class GradCam:
    def __init__(self, checkpoint: Path, backend: str = "cpu", *,
                 checkpoint_sha256: str = CHECKPOINT_SHA, input_size: tuple[int, int] = (640, 640)):
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = checkpoint_sha256
        self.input_size = input_size
        self.backend = backend
        self.models = {}

    def _model(self, backend):
        if backend not in self.models:
            import torch

            checkpoint = self.checkpoint.read_bytes()
            if hashlib.sha256(checkpoint).hexdigest() != self.checkpoint_sha256:
                raise ValueError("checkpoint_sha_mismatch")
            from ultralytics.nn.tasks import DetectionModel

            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            model = DetectionModel("yolo11s.yaml", nc=2, verbose=False)
            model.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu",
                                             weights_only=True), strict=True)
            head = model.model[23]
            if tuple(head.f) != LAYERS or head.nc != len(CATEGORIES) or head.end2end:
                raise ValueError("unexpected_detection_head")
            self.models[backend] = model.eval().requires_grad_(False).to(backend)
        return self.models[backend]

    def runtime(self):
        from importlib.metadata import version

        return {
            "backend_requested": self.backend,
            "python": platform.python_version(),
            "torch": version("torch"),
            "ultralytics": version("ultralytics"),
            "pillow": version("pillow"),
            "opencv": version("opencv-python"),
            "numpy": version("numpy"),
            "zlib": zlib.ZLIB_RUNTIME_VERSION,
            "machine": platform.machine(),
            "os": platform.platform(),
        }

    def _forward(self, image_path, backend):
        import numpy as np
        import torch

        from training.preprocess import apply_letterbox, boxes_to_original, letterbox_params

        model = self._model(backend)
        with Image.open(image_path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        h, w = rgb.shape[:2]
        geometry = letterbox_params(w, h, *self.input_size)
        canvas = apply_letterbox(rgb, geometry)
        x = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).to(backend, torch.float32)
        with torch.no_grad():
            decoded, raw = model(x.div(255))
        predictions = decoded[0].cpu().numpy()
        expected_anchors = sum((geometry.in_w // stride) * (geometry.in_h // stride)
                               for stride in (8, 16, 32))
        if predictions.shape != (6, expected_anchors) or not np.isfinite(predictions).all():
            raise ValueError("unexpected_detection_output")
        xy, wh = predictions[:2].T, predictions[2:4].T
        xyxy = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1)
        boxes = boxes_to_original(xyxy, geometry) / np.asarray((w, h, w, h))
        return model.model[23], raw["feats"], boxes, predictions[4:], geometry

    def reference_boxes(self, image_path):
        """Build a few deterministic box targets for the synthetic verification fixture."""
        _, _, boxes, scores, _ = self._forward(image_path, "cpu")
        import numpy as np

        result = []
        for category in range(len(CATEGORIES)):
            candidates = np.flatnonzero((scores.argmax(0) == category)
                                        & (boxes[:, 2] > boxes[:, 0])
                                        & (boxes[:, 3] > boxes[:, 1]))
            for anchor in sorted(candidates, key=lambda i: (-scores[category, i], i))[:2]:
                result.append({"class": CATEGORIES[category], "xyxy_norm": boxes[anchor].tolist()})
        return result

    def compute(self, image_path, targets):
        if not targets:
            return []
        if self.backend != "mps":
            return self._compute(image_path, targets, self.backend)
        import torch

        reason = "mps_unavailable"
        if torch.backends.mps.is_available():
            try:
                return self._compute(image_path, targets, "mps")
            except (RuntimeError, NotImplementedError):
                reason = "mps_operation_failed"
        results = self._compute(image_path, targets, "cpu")
        for result in results:
            result.fallback = reason
        return results

    def _compute(self, image_path, targets, backend):
        import torch

        head, features, boxes, scores, geometry = self._forward(image_path, backend)
        matches = match_boxes(targets, boxes, scores)
        results = [Cam(reason="unmatched_detection", backend=backend) for _ in targets]
        offsets = [0]
        for feat in features:
            offsets.append(offsets[-1] + feat.shape[-2] * feat.shape[-1])
        for level, activation in enumerate(features):
            selected = [(index, anchor, iou) for index, (anchor, iou) in matches.items()
                        if offsets[level] <= anchor < offsets[level + 1]]
            if not selected:
                continue
            with torch.enable_grad():
                activation = activation.detach().requires_grad_(True)
                logits = head.cv3[level](activation).flatten(2)
                for position, (index, anchor, iou) in enumerate(selected):
                    category = CATEGORIES.index(targets[index]["class"])
                    target = logits[0, category, anchor - offsets[level]]
                    gradient, = torch.autograd.grad(target, activation,
                                                    retain_graph=position < len(selected) - 1)
                    with torch.no_grad():
                        heat = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(
                            1, keepdim=True).relu()
                        result = encode_heatmap(heat, geometry)
                    result.backend = backend
                    result.layer, result.anchor, result.iou = LAYERS[level], anchor, iou
                    results[index] = result
        return results


def match_boxes(targets, predicted, scores):
    import numpy as np

    winning = scores.argmax(axis=0)
    pairs = []
    for index, box in enumerate(targets):
        category = CATEGORIES.index(box["class"])
        actual = np.asarray(box["xyxy_norm"])
        overlap = (np.minimum(predicted[:, 2:], actual[2:])
                   - np.maximum(predicted[:, :2], actual[:2])).clip(0)
        intersection = overlap.prod(axis=1)
        union = (predicted[:, 2:] - predicted[:, :2]).prod(axis=1) + (
            actual[2:] - actual[:2]).prod() - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
        pairs.extend((-float(iou[i]), -float(scores[category, i]), index, int(i))
                     for i in np.flatnonzero((winning == category) & (iou >= 0.5)))
    matches, used = {}, set()
    for negative_iou, _, index, anchor in sorted(pairs):
        if index not in matches and anchor not in used:
            matches[index] = (anchor, -negative_iou)
            used.add(anchor)
    return matches


def encode_heatmap(heat, geometry):
    import torch
    from torch.nn.functional import interpolate

    heat = interpolate(heat, size=(geometry.in_h, geometry.in_w),
                       mode="bilinear", align_corners=False)
    x, y = geometry.pad_x, geometry.pad_y
    heat = heat[:, :, y:y + geometry.new_h, x:x + geometry.new_w]
    heat = interpolate(heat, size=(geometry.h, geometry.w),
                       mode="bilinear", align_corners=False)[0, 0]
    if not torch.isfinite(heat).all():
        return Cam(reason="nonfinite_heatmap")
    maximum = heat.max().item()
    if maximum <= 0:
        return Cam(reason="empty_heatmap")
    pixels = ((heat / maximum * 255 + 0.5).floor().clamp(0, 255)
              .to(torch.uint8).cpu().numpy())
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG", compress_level=6)
    png = out.getvalue()
    return Cam(pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
               png_sha256=hashlib.sha256(png).hexdigest(), png=png)

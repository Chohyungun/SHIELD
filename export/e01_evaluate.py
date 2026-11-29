"""학습 9e24178 전·후처리/채점기를 공유하는 val-only 실행기."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from export.e01_common import check_deadline, digest
from export.e01_training import SCORER_SHA256

SILOS = ("s1", "s2", "s3")
RUNNERS = ("pytorch_fp32", "tflite_fp32", "tflite_fp16", "tflite_int8")


class PytorchRunner:
    def __init__(self, model):
        self.model = model.cpu().float().eval()

    def run(self, x):
        import torch

        with torch.inference_mode():
            raw = self.model(torch.from_numpy(x))
        if isinstance(raw, (tuple, list)):
            raw = raw[0]
        return [raw.detach().cpu().numpy()]


def checked_raw(raw, hw=(640, 640), nc=1):
    raw = np.asarray(raw)
    h, w = hw
    expected = (1, 4 + nc, sum((h // s) * (w // s) for s in (8, 16, 32)))
    if raw.shape != expected or not np.isfinite(raw).all():
        raise ValueError(f"invalid raw shape/finite values: {raw.shape}, expected {expected}")
    return raw


def input_stream(root, items, hw=(640, 640)):
    from training.data import DetectionDataset

    ds = DetectionDataset(root, items, (hw[1], hw[0]), augment=None)
    for i, it in enumerate(items):
        record = ds[(i, 0)]
        if record["image_key"] != it.image_key:
            raise ValueError("dataset image identity mismatch")
        x = record["img"].numpy()[None].astype(np.float32) / 255.0
        if x.shape != (1, 3, *hw) or not np.isfinite(x).all():
            raise ValueError("invalid preprocessed input")
        yield it, np.ascontiguousarray(x), record["letterbox"]


def require_coverage(items, predictions):
    keys = [it.image_key for it in items]
    if len(keys) != len(set(keys)) or set(predictions) != set(keys):
        raise ValueError("val predictions missing, duplicated or unexpected")


def int8_decision(sites: dict) -> dict:
    if set(sites) != set(RUNNERS):
        raise ValueError("all four validation runners are required")
    averages, sums = {}, {}
    for name, per_site in sites.items():
        if set(per_site) != set(SILOS):
            raise ValueError("all three silos are required")
        vals = [per_site[s]["contract"]["map50"] for s in SILOS]
        if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in vals):
            raise ValueError("undefined/non-finite silo mAP50")
        # 기록된 십진 원점수를 유리수로 보존한다. 합/비교에 반올림이나 epsilon 없음.
        sums[name] = sum(Fraction(str(v)) for v in vals)
        averages[name] = float(sums[name] / 3)
    difference = 100 * (sums["pytorch_fp32"] - sums["tflite_int8"])
    within = difference <= 6
    exact_drop = difference / 3
    drop = float(exact_drop)
    # float 표시가 경계로 반올림될 때만 정확값이 있는 쪽의 인접 float로 표시한다.
    # 판정은 이미 위의 정확 합계로 끝났고, 아래 표시는 한도를 바꾸지 않는다.
    if drop == 2 and exact_drop != 2:
        drop = math.nextafter(drop, -math.inf if exact_drop < 2 else math.inf)
    return {"split": "val", "aggregation": "unweighted_three_silos",
            "mean_map50": averages, "int8_drop_pt": drop, "limit_pt": 2.0,
            "int8_drop_pt_exact": {"numerator": exact_drop.numerator,
                                   "denominator": exact_drop.denominator},
            "int8_within_limit": within,
            "deployment_precision": "int8" if within else "fp16",
            "fp32_fp16_accuracy_status": "record_only_no_new_threshold"}


def evaluate(root, items, runners: dict, eval_cfg, *, expected_keys: set[str],
             deadline: float, hw=(640, 640)):
    import torch
    from training.evaluate import Detections, score_detection_set
    from training.postprocess import PostCfg, postprocess_raw, to_original_boxes

    if (not items or {it.image_key for it in items} != expected_keys
            or any(it.split != "val" or it.bucket not in SILOS for it in items)
            or {it.bucket for it in items} != set(SILOS) or set(runners) != set(RUNNERS)):
        raise ValueError("val-only, three-silo, four-runner evaluation required")
    # same ndarray object/bytes is given to every runner; each output gets identical B postprocessing.
    preds = {name: [{}, {}] for name in RUNNERS}
    input_hashes = []
    for it, x, lb in input_stream(root, items, hw):
        check_deadline(deadline)
        before = digest(x.tobytes())
        for name in RUNNERS:
            check_deadline(deadline)
            raw = checked_raw(runners[name].run(x)[0], hw).copy()
            if digest(x.tobytes()) != before:
                raise ValueError("runner mutated the shared validation input")
            if name != "pytorch_fp32":
                raw[:, :4] *= np.array([hw[1], hw[0], hw[1], hw[0]], np.float32)[None, :, None]
            for n, post in enumerate((PostCfg.eval_mode(eval_cfg), PostCfg.deploy_mode(eval_cfg))):
                boxes, scores, classes = postprocess_raw(torch.from_numpy(raw), post)[0]
                orig, keep = to_original_boxes(boxes, lb)
                if it.image_key in preds[name][n]:
                    raise ValueError("duplicate val output")
                preds[name][n][it.image_key] = Detections(orig[keep], scores[keep], classes[keep])
        input_hashes.append(before)
    sites = {}
    for name, (ev, op) in preds.items():
        require_coverage(items, ev)
        require_coverage(items, op)
        sites[name] = {}
        for silo in SILOS:
            check_deadline(deadline)
            chosen = [it for it in items if it.bucket == silo]
            sites[name][silo] = score_detection_set(
                chosen, ev, op, 1, eval_cfg.match_iou, eval_cfg.max_det_eval)
    metrics = ("map50", "map50_95", "precision", "recall", "fp_per_normal_image")
    summaries = {}
    for name in RUNNERS:
        summaries[name] = {}
        for metric in metrics:
            vals = [sites[name][s]["contract"][metric] for s in SILOS]
            summaries[name][metric] = {
                "mean": sum(vals) / 3 if all(v is not None for v in vals) else None,
                "worst": (max(vals) if metric == "fp_per_normal_image" else min(vals))
                if all(v is not None for v in vals) else None,
            }
    return {"schema": "nova508.e01.val/v1", "split": "val", "n_images": len(items),
            "scorer_sha256": SCORER_SHA256, "sites": sites, "summary": summaries,
            "input_sequence_sha256": digest("\n".join(input_hashes).encode()),
            "decision": int8_decision(sites)}

"""FP16 phone export for the interim detector and its sealed val50 reference."""
from __future__ import annotations

import argparse
import io
import re
import time
from itertools import chain, islice
from pathlib import Path

import numpy as np

from export import env, manifest, nms, synth
from export.e01_common import digest, new_json, sha256_file, strict_json, verified_published
from export.e01_convert import compare_runner

CONFIG = Path(__file__).parent / "configs/demo_yolo11s_640.yaml"
VAL_JOB = "phone-ref-e01-20261127b"
VAL_SUMS = "787be57effe24143d70cbf0a9c46ce3eb541dfed3f2358e9f30f84f05ae2e65d"
CANDIDATES = {f"{arch}-{size}": (f"yolo{arch}", size)
              for arch in ("11s", "11m") for size in (640, 960, 1280)}
TRAINING_PRECISIONS = ("fp32", "amp_bf16", "amp_fp16", "bf16", "fp16")


def published_model(report, name, checkpoint_sha):
    entry = report["checkpoint"]
    if (report["selected_checkpoint"] != name or name not in ("demo_last_raw.pt", "demo_last_ema.pt")
            or entry != report["checkpoints"][name.removeprefix("demo_last_").removesuffix(".pt")]
            or entry["path"] != name or entry["sha256"] != checkpoint_sha
            or entry["nc"] != 2 or entry["aihub_ids_in_output_order"] != [302, 303]):
        raise ValueError("selected checkpoint differs from the publication")
    arch = entry["arch_yaml"].removesuffix(".yaml")
    wh = entry["input_wh"]
    if (not isinstance(wh, list) or len(wh) != 2 or any(type(n) is not int for n in wh)
            or wh[0] != wh[1] or (arch, wh[0]) not in CANDIDATES.values()
            or entry["arch_yaml"] != f"{arch}.yaml"):
        raise ValueError("unsupported checkpoint architecture or input size")
    precision = report.get("precision")
    if "precision_arg" in report:
        arg = report["precision_arg"]
        if (arg not in TRAINING_PRECISIONS or precision not in TRAINING_PRECISIONS
                or arg.removeprefix("amp_") != precision.removeprefix("amp_")):
            raise ValueError("training precision and precision_arg disagree")
    if "arch" in report or "input_wh" in report:
        if (report.get("arch") != arch or report.get("input_wh") != wh
                or precision not in TRAINING_PRECISIONS):
            raise ValueError("training report and checkpoint dimensions or precision disagree")
    elif (arch, wh[0]) != ("yolo11s", 640):
        raise ValueError("large inputs require training report architecture and size")
    return arch, wh[0]


def load_model(arch, nc, checkpoint, file_sha):
    env.apply_offline_env()
    import torch
    from ultralytics.nn.tasks import DetectionModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = DetectionModel(f"{arch}.yaml", nc=nc, verbose=False)
    if checkpoint is None:
        return model.eval(), {"kind": "random_smoke", "seed": 0}
    if not file_sha:
        raise ValueError("checkpoint SHA-256 is required")
    data = checkpoint.read_bytes()
    if digest(data) != file_sha:
        raise ValueError("checkpoint file SHA-256 mismatch")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    load_state(model, state)
    return model.eval(), {"kind": "trained", "file": checkpoint.name, "sha256": file_sha,
                          "state_format": "plain weights_only state_dict", "state_sha256": file_sha}


def load_state(model, state):
    import torch

    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("checkpoint state keys do not match the selected model")
    for key, tensor in state.items():
        ref = expected[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != ref.shape
                or tensor.dtype != ref.dtype or not torch.isfinite(tensor).all()):
            raise ValueError(f"invalid checkpoint tensor: {key}")
    model.load_state_dict(state, strict=True)


def val50(root: Path, hw):
    """Read only the previously approved, sealed 50-image publication."""
    import cv2

    from export import realdata
    from export.e01_phone_ref import SELECTION_SHA256, source_file
    from export.e01_publish import verify

    if sha256_file(root / "SHA256SUMS") != VAL_SUMS:
        raise ValueError("val50 publication SHA-256 mismatch")
    if verify(root, VAL_JOB, scope="e01_phone")["sha256sums_sha256"] != VAL_SUMS:
        raise ValueError("val50 COMPLETE mismatch")
    labels = strict_json(source_file(root, "labels.json").read_bytes())
    if labels["selection_sha256"] != SELECTION_SHA256 or len(labels["images"]) != 50:
        raise ValueError("unexpected val50 selection")
    for alias, item in sorted(labels["images"].items()):
        if not re.fullmatch(r"[0-9a-f]{64}\.(jpg|jpeg|png)", alias):
            raise ValueError("invalid sealed val50 alias")
        path = source_file(root, f"images/{alias}")
        if sha256_file(path) != item["sha256"]:
            raise ValueError("val50 image SHA-256 mismatch")
        rgb, _ = realdata.read_label_frame(path)
        w, h = item["width"], item["height"]
        if rgb.shape != (h, w, 3):
            raise ValueError("val50 EXIF frame differs from reference")
        lb = nms.letterbox_params(w, h, hw[1], hw[0])
        canvas = np.full((*hw, 3), 114, dtype=np.uint8)
        canvas[lb.top:lb.top + lb.new_h, lb.left:lb.left + lb.new_w] = cv2.resize(
            rgb, (lb.new_w, lb.new_h), interpolation=cv2.INTER_LINEAR,
        )
        x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        yield alias, item, x


def convert(args):
    from export import cli, realdata

    cfg = cli.load_config(CONFIG)
    arch, size = CANDIDATES[args.candidate] if args.candidate else (cfg["model"]["arch"], cfg["imgsz"][0])
    if args.checkpoint is not None:
        if args.reference is None or args.approval is None:
            raise ValueError("trained export requires the sealed val50 publication and an approved root config")
        approval = realdata.load_approval(args.approval)
        args.checkpoint = realdata.require_approved(args.checkpoint, approval)
        args.reference = realdata.require_approved(args.reference, approval)
        report_path = args.checkpoint.with_name("val_report.json")
        if args.val_report_sha256 or report_path.exists():
            report = strict_json(verified_published(realdata.require_approved(report_path, approval),
                                                    args.val_report_sha256))
            arch, size = published_model(report, args.checkpoint.name, args.checkpoint_sha256)
    nc, hw = cfg["model"]["nc"], (size, size)
    cfg["imgsz"] = list(hw)
    model, source = load_model(arch, nc, args.checkpoint, args.checkpoint_sha256)
    if args.reference is not None and args.checkpoint is None:
        raise ValueError("random smoke uses synthetic inputs only")
    export_loaded(model, source, cfg, arch, args.out, reference=args.reference,
                  synthetic_ref=not args.candidate)


def export_loaded(model, source, cfg, arch, out, *, reference, synthetic_ref=False):
    """Compare an already verified model, export FP16, and write the matching reference."""
    from export import cli, compare, runners, to_onnx, to_tflite
    from export.e01_checkpoint import export_copy
    from export.e01_evaluate import PytorchRunner, checked_raw

    hw = tuple(cfg["imgsz"])
    size, nc = hw[0], cfg["model"]["nc"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "embed").mkdir()
    exp = export_copy(model, imgsz=hw)
    original, ref = PytorchRunner(model), runners.TorchRunner(exp)
    samples = val50(reference, hw) if reference else iter(())
    first = list(islice(samples, 8))
    inputs = [x for _, _, x in first] if reference else [
        x[None] for kind in synth.KINDS for x in synth.make_inputs(kind, 2, *hw)]
    deadline = time.monotonic() + 3600
    tols = compare.load_tolerances()
    shape = {"hw": hw, "nc": nc}

    class NormalizedOriginal:
        def run(self, x):
            raw = checked_raw(original.run(x)[0], **shape).copy()
            raw[:, :4] /= size
            return [raw]

    reports = {"export_bridge": compare_runner(NormalizedOriginal(), ref, inputs, tols["onnx_fp32"], deadline, **shape)}
    onnx_path = out / f"{arch}_{size}.onnx"
    to_onnx.export_onnx(exp, hw, onnx_path, opset=cfg["opset"])
    artifact = to_tflite.convert(onnx_path, out / "embed", onnx_path.stem, precisions=cfg["precisions"])["artifacts"]["fp16"]
    mobile = runners.LiteRtRunner(artifact)
    if tuple(mobile.inp["shape"]) != (1, size, size, 3):
        raise ValueError("TFLite input tensor differs from the requested phone input")
    reports["onnx_fp32"] = compare_runner(ref, runners.OrtRunner(onnx_path), inputs, tols["onnx_fp32"], deadline, **shape)
    reports["tflite_fp16"] = compare_runner(ref, mobile, inputs, tols[cli.PAIR_KEYS["fp16"]], deadline, **shape)
    new_json(out / "comparisons.json", reports)
    if not all(report["verdict"]["pass"] for report in reports.values()):
        raise ValueError("FP16 numeric gate did not pass; see comparisons.json")
    family = f"{arch}-{size}-{source['kind'].replace('_', '-')}-{cli.weights_sha256(exp)[:12]}"
    version = cfg["model"]["class_map_version"]
    side = manifest.build_sidecar(
        artifact, family=family, model_version=cfg["model"]["model_version"],
        class_map_version=version, contract_version=cfg["contract_version"], precision="fp16",
        input_spec=cli._input_spec(mobile, cfg), output_spec=cli._output_spec(mobile, cfg),
        classes=cli.class_list(version, nc, 2), thresholds=cfg["thresholds"], sidecar_version=2,
    )
    new_json(artifact.with_suffix(".json"), side)
    manifest.verify_sidecar(artifact, artifact.with_suffix(".json"))
    reference_inputs = chain(first, samples) if reference else (synthetic_reference(hw) if synthetic_ref else ())
    reference_data = reference_doc(mobile, reference_inputs, side, shape, real=bool(reference))
    reference = new_json(out / "reference_fp16.json", reference_data)
    new_json(out / "export_manifest.json", {
        "source": source, "sidecar": artifact.with_suffix(".json").name, "model_id": side["model_id"],
        "model_sha256": side["artifact_sha256"], "comparison_sha256": sha256_file(out / "comparisons.json"),
        "comparison_inputs_sha256": digest(b"".join(x.tobytes() for x in inputs)),
        "reference_sha256": reference, "reference_images": len(reference_data["images"]),
    })


def synthetic_reference(hw):
    for index in range(50):
        x = synth.make_inputs("pattern", 1, *hw, seed=index)
        sha = digest(x.tobytes())
        yield f"synthetic-{index:02d}", {"sha256": sha, "width": hw[1], "height": hw[0]}, x


def reference_doc(runner, samples, side, shape, *, real):
    from export.e01_evaluate import checked_raw
    from export.e01_phone_ref import SELECTION_SHA256

    doc = {"schema": "nova508.e01.phone_reference/v1", "frame": "exif_applied",
           "selection_sha256": SELECTION_SHA256 if real else None, "confidence": 0.25,
           "model_sha256": side["artifact_sha256"], "images": {}}
    for alias, item, x in samples:
        raw = checked_raw(runner.run(x)[0], **shape)
        threshold = side["thresholds"]
        w, h = item["width"], item["height"]
        dst_h, dst_w = shape["hw"]
        detections = nms.postprocess_raw(raw, threshold["score"], threshold["iou"], threshold["max_det"],
                                         w, h, dst_w, dst_h, coords="normalized")
        doc["images"][alias] = {"sha256": item["sha256"], "width": w, "height": h, "n_det": len(detections),
                                "dets": [[*d["bbox_xywh"], d["score"], d["class_index"]] for d in detections]}
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--random", action="store_true", help="no downloads and synthetic inputs only")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--val-report-sha256", help="seal of the selected checkpoint's val_report.json")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--candidate", choices=CANDIDATES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.candidate and not args.random:
        parser.error("candidate exports use random weights")
    convert(args)


if __name__ == "__main__":
    main()

"""Prepare numeric FedAvg-g NMS inputs and check the installed demo kernel on the same tensors."""
import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path
from zipfile import ZipFile

APP = Path(__file__).resolve().parents[2]
MODEL_SHA = "0c5fe5694e04d6309d00e7f9293c741dc78f4ac85b67a41ba290c116b8151f1f"
REFERENCE_SHA = "d6071c171e9ef9ae8dc7d431be76bcd30f21c6e3ed699538e0a043eb32a9f1dc"


def prepare(args):
    import numpy as np

    sys.path.insert(0, str(args.converter.resolve()))
    from export.demo_interim import val50
    from export.e01_evaluate import checked_raw

    from export import env, manifest
    from export.runners import LiteRtRunner

    env.apply_offline_env()
    kernel = runpy.run_path(str(APP / "export/nms.py"))["postprocess_raw"]
    model = args.conversion / "embed/yolo11s_640_fp16.tflite"
    side = manifest.verify_sidecar(model, model.with_suffix(".json"))
    stored = (args.conversion / "reference_fp16.json").read_bytes()
    if side["artifact_sha256"] != MODEL_SHA or hashlib.sha256(stored).hexdigest() != REFERENCE_SHA:
        raise ValueError("FedAvg g model/reference identity mismatch")
    original = json.loads(stored)["images"]
    floor = min(args.display or 70, 25) / 100
    policy = {"mode": args.mode, "iou": float(args.iou), "score": floor, "max_det": 300}
    runner = LiteRtRunner(model)
    inputs = [{"schema": 1, "count": 50}]
    expected = []
    for i, (name, item, tensor) in enumerate(val50(args.val50, (640, 640))):
        raw = checked_raw(runner.run(tensor)[0], (640, 640), 2)
        w, h = item["width"], item["height"]
        baseline = kernel(raw, .25, .7, 300, w, h, 640, 640, "normalized")
        base_rows = [[*d["bbox_xywh"], d["score"], d["class_index"]] for d in baseline]
        ref = original[name]["dets"]
        if len(ref) != len(base_rows) or not np.allclose(ref, base_rows, atol=1e-5, rtol=0):
            raise ValueError(f"published 25% baseline differs at row {i}")
        # No image pixels leave the host. Drop only anchors that cannot enter this policy;
        # retain their order and map expected IDs to the compact tensor's anchor indices.
        ids = np.flatnonzero(raw[0, 4:].max(axis=0).astype(np.float64) >= floor)
        anchors = {int(anchor): index for index, anchor in enumerate(ids)}
        inputs.append({"id": i, "w": w, "h": h, "size": 640, "raw": raw[0][:, ids].tolist()})
        dets = kernel(raw, floor, policy["iou"], 300, w, h, 640, 640, "normalized",
                      class_agnostic=args.mode == "agnostic")
        expected.append({"id": i, "dets": [[anchors[d["anchor_index"]], d["class_index"], d["score"],
                                         *d["bbox_xywh"]] for d in dets]})
    if len(expected) != 50:
        raise ValueError("incomplete val50")
    display_suffix = f"-display{args.display}" if args.display is not None else ""
    suffix = f"{display_suffix}-nms{args.iou[2:]}-{args.mode}"
    if getattr(args, "live_preview", None):
        suffix += "-live-" + args.live_preview
    version = "0.2.0-" + side["model_id"] + suffix
    args.out.mkdir(parents=True, exist_ok=False)
    lines = "".join(json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n" for x in inputs)
    (args.out / "numeric.jsonl").write_text(lines)
    evidence = {"model_sha256": MODEL_SHA, "numeric_sha256": hashlib.sha256(lines.encode()).hexdigest(),
                    "policy": policy, "version": version, "rows": expected}
    (args.out / "expected.json").write_text(json.dumps(evidence, allow_nan=False) + "\n")


def check(args):
    expected = json.loads((args.bundle / "expected.json").read_bytes())
    input_sha = hashlib.sha256((args.bundle / "numeric.jsonl").read_bytes()).hexdigest()
    with ZipFile(args.apk) as apk, apk.open("assets/embedded-model/yolo11s_640_fp16.tflite") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("installed APK carries a different model")
    rows = [json.loads(line) for line in args.device_output.read_text().splitlines()]
    if (expected["model_sha256"] != MODEL_SHA or expected["numeric_sha256"] != input_sha or
            len(rows) != 51 or len(expected["rows"]) != 50 or rows[0]["policy"] != expected["policy"] or
            rows[0]["version"] != expected["version"] or rows[0]["commit"] != args.commit):
        raise ValueError("policy, application revision, version or session identity differs")
    total = 0
    for i, (actual, reference) in enumerate(zip(rows[1:], expected["rows"], strict=True)):
        dets = actual["dets"]
        if actual["id"] != i or reference["id"] != i or len(dets) != len(reference["dets"]):
            raise ValueError(f"frame/count mismatch at row {i}")
        for d, e in zip(dets, reference["dets"], strict=True):
            if (len(d) != 7 or d[:3] != e[:3] or
                    not all(math.isclose(a, b, abs_tol=1e-9, rel_tol=0) for a, b in zip(d[3:], e[3:], strict=True))):
                raise ValueError(f"anchor/class/score/geometry mismatch at row {i}")
        total += len(dets)
    print(f"{len(expected['rows'])} frames, {total} ordered detections; NMS parity passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    ref = actions.add_parser("prepare")
    for key in ("converter", "conversion", "val50", "out"):
        ref.add_argument("--" + key, type=Path, required=True)
    ref.add_argument("--live-preview", choices=("plain", "2of3"))
    ref.add_argument("--iou", choices=("0.40", "0.50", "0.60", "0.70"), required=True)
    ref.add_argument("--mode", choices=("aware", "agnostic"), required=True)
    ref.add_argument("--display", choices=(*range(5, 51, 5), 70), type=int)
    gate = actions.add_parser("check")
    for key in ("bundle", "device-output", "apk"):
        gate.add_argument("--" + key, type=Path, required=True)
    gate.add_argument("--commit", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        check(args)


if __name__ == "__main__":
    main()

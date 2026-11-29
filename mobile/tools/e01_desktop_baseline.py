"""폰과 같은 합성 이미지의 호스트 CPU FP32 기준. 폰 수치와 별도로 기록한다."""
from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

from export import realdata
from mobile.tools.e01_phone_common import filename, read_json, sha, verified_model, write_json
from mobile.tools.summarize import _stats


def benchmark(runner, inputs, *, warmup=10, samples=50, reps=3, clock=time.perf_counter_ns):
    if not inputs or warmup < 0 or samples < 1 or reps < 1:
        raise ValueError("invalid benchmark bounds")
    rounds = []
    for rep in range(reps):
        for i in range(warmup):
            runner.run(inputs[i % len(inputs)])
        elapsed = []
        for i in range(samples):
            start = clock()
            runner.run(inputs[i % len(inputs)])
            elapsed.append((clock() - start) / 1e6)
        rounds.append({"rep": rep, "warmup_calls": warmup, "measured_calls": samples,
                       "model_ms": _stats(elapsed)})
    import statistics

    return {"rounds": rounds, "repeated": {
        k: {"values": [r["model_ms"][k] for r in rounds],
            "median": statistics.median(r["model_ms"][k] for r in rounds),
            "range": [min(r["model_ms"][k] for r in rounds), max(r["model_ms"][k] for r in rounds)]}
        for k in ("p50", "p95", "mean")}}


def run_baseline(args, *, factories=None):
    manifest = read_json(Path(args.inputs) / "input_manifest.json")
    if manifest.get("kind") != "synthetic" or manifest.get("schema") != "nova508.e01.phone_inputs/v1":
        raise ValueError("desktop baseline accepts sealed synthetic inputs only")
    if args.threads < 1:
        raise ValueError("positive CPU thread count required")
    bundle = verified_model(args.publication, args.publication_id, args.model, ("fp32",))
    if manifest["selection_sha256"] != bundle["selection_sha256"]:
        raise ValueError("input/publication selection binding differs")
    inputs = []
    for row in manifest["images"]:
        path = Path(args.inputs) / "synthetic_inputs" / filename(row["file"])
        if path.is_symlink() or not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError("synthetic input hash mismatch")
        rgb, _ = realdata.read_label_frame(path)
        inputs.append(realdata.letterbox_nchw(rgb, 640, 640)[0])
    if factories is None:
        from export.runners import LiteRtRunner, OrtRunner

        factories = {"tflite_fp32": LiteRtRunner, "onnx_fp32": OrtRunner}
    paths = {"tflite_fp32": bundle["artifacts"]["fp32"]["path"]}
    if args.onnx:
        onnx = bundle["manifest"]["onnx"]
        path = bundle["directory"] / filename(onnx["file"])
        if sha(path) != onnx["sha256"]:
            raise ValueError("ONNX hash mismatch")
        paths["onnx_fp32"] = path
    result = {"schema": "nova508.e01.desktop_baseline/v1", "platform": "host", "status": "ok",
              "device": {"system": platform.system(), "machine": platform.machine(),
                         "python": platform.python_version(), "logical_cpus": os.cpu_count()},
              "threads": args.threads, "input_manifest_sha256": sha(Path(args.inputs) / "input_manifest.json"),
              "input_profile": "same synthetic image bytes; PIL bilinear letterbox 640, RGB /255",
              "timing_scope": "runner.run: layout/set/invoke/get; image decode and letterbox excluded",
              "comparison_limit": "host CPU reference, not phone model-only latency or speedup",
              "backends": {}}
    for name, path in paths.items():
        try:
            runner = factories[name](path, threads=args.threads)
            result["backends"][name] = {"status": "ok", "artifact_sha256": sha(path),
                "runtime": runner.info(), **benchmark(runner, inputs, warmup=args.warmup,
                                                       samples=args.samples, reps=args.reps)}
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            result["backends"][name] = {"status": "unavailable" if isinstance(exc, ImportError) else "error",
                                         "reason": type(exc).__name__}
            if name == "tflite_fp32" or not isinstance(exc, ImportError):
                result["status"] = "error"
    write_json(args.out, result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--publication", required=True)
    ap.add_argument("--publication-id", required=True)
    ap.add_argument("--model", choices=("fedavg", "pooled"), default="fedavg")
    ap.add_argument("--inputs", required=True, help="synthetic phone job output directory")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--out", required=True)
    result = run_baseline(ap.parse_args(argv))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

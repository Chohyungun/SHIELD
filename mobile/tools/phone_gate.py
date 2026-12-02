"""Create the E02v2 phone gate from three S22+ sessions per approved candidate."""

import argparse
import json
from pathlib import Path

import yaml

from mobile.tools.phone_candidates import gate_sizes, score


def gate(runs, height, width, *, include_11s_640=False):
    if any(type(n) is not int or n <= 0 for n in (height, width)):
        raise ValueError("reference height and width must be positive integers")
    sizes = gate_sizes(include_11s_640)
    by_name = {run[0]: run for run in runs}
    if len(by_name) != len(runs) or by_name.keys() != sizes.keys():
        raise ValueError("expected one group of three sessions for each gate candidate")
    if len({run[1] for run in runs}) != len(runs):
        raise ValueError("each candidate must have its own artifact SHA-256")
    candidates = {}
    for name, side in sizes.items():
        _, sha, *sessions = by_name[name]
        stride = side * 3 // 4  # Same quarter-tile overlap as training.e02v2_eval.tile_views.
        rows, cols = (1 + (max(0, n - side) + stride - 1) // stride for n in (height, width))
        checked = score(name, sha, list(map(Path, sessions)), rows * cols)
        candidates[name] = {
            "artifact_sha256": sha,
            "session_p50_ms": [s["model_p50_ms"] for s in checked["sessions"]],
            "p50_ms": checked["session_p50_median_ms"], "tile_count": rows * cols,
        }
    return {"schema": "nova508.e02v2.phone-gate/v1", "limit_ms": 200,
            "delegate": "gpu", "precision": "fp16", "reference_image_size": [height, width],
            "candidates": candidates}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=5, action="append", required=True,
                        metavar=("CANDIDATE", "SHA256", "SESSION1", "SESSION2", "SESSION3"))
    parser.add_argument("--reference-image-size", nargs=2, type=int, required=True, metavar=("H", "W"))
    parser.add_argument("--output", type=Path, required=True, help="new local phone_gate_<date>.json")
    parser.add_argument("--approval", type=Path, help="approved JSON/YAML with optional boolean include_11s_640")
    args = parser.parse_args(argv)
    approval = yaml.safe_load(args.approval.read_bytes()) if args.approval else {}
    if not isinstance(approval, dict):
        parser.error("approval must be a mapping")
    include_640 = approval.get("include_11s_640", False)
    doc = gate(args.run, *args.reference_image_size, include_11s_640=include_640)
    with args.output.open("x", encoding="utf-8") as stream:
        # Preserve the original three-candidate bytes. The opt-in report lists candidates in approval order.
        stream.write(json.dumps(doc, indent=2, sort_keys=not include_640, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Score three S22+ GPU measurement sessions for one FP16 candidate."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from mobile.tools.phone_session import parse_delegation
from mobile.tools.summarize import load_session, validate

GATE_SIZES = {"11s-960": 960, "11m-960": 960, "11m-1280": 1280}
INPUT_SIZE = {"11s-640": 640, **GATE_SIZES}


def gate_sizes(include_11s_640: bool = False) -> dict[str, int]:
    if type(include_11s_640) is not bool:
        raise ValueError("include_11s_640 must be a boolean")
    return INPUT_SIZE if include_11s_640 else GATE_SIZES


def score(candidate: str, artifact_sha: str, sessions: list[Path], tiles: int) -> dict:
    size = INPUT_SIZE[candidate]
    if tiles < 1 or len(sessions) != 3 or not re.fullmatch(r"[a-f0-9]{64}", artifact_sha):
        raise ValueError("three sessions, a SHA-256, and a positive tile count are required")
    rows = []
    ids = set()
    models = set()
    for path in sessions:
        session = load_session(path)
        validate(session)
        head, footer = session["header"], session["footer"]
        if head["session_id"] != footer["session_id"] or head["session_id"] in ids:
            raise ValueError("session identity mismatch or duplicate")
        ids.add(head["session_id"])
        device = head["device"]
        if device.get("is_emulator") is not False or not device["model"].upper().startswith("SM-S906"):
            raise ValueError("measurement requires a Galaxy S22+")
        models.add(device["model"])
        model = head["model"]
        if (model["artifact_sha256"] != artifact_sha or model["input_hw"] != [size, size]
                or model["precision"] != "fp16"):
            raise ValueError("session used a different model artifact or input size")
        if head["conditions"].get("thermal_status_start") != 0:
            raise ValueError("measurement must start at thermal status 0")
        if head["config"].get("mode") != "measure" or footer["end_reason"] != "completed":
            raise ValueError("session did not complete measurement mode")
        runtime = head["runtime"]
        delegation = parse_delegation((path / "logcat_filtered.txt").read_text(encoding="utf-8"))
        gpu_observed = delegation["effective"] == "gpu" or (
            delegation["effective"] is None and delegation["gpu_backend"] in {"opencl", "opengl"}
        )
        if (runtime.get("accelerator_requested") != "gpu" or runtime.get("accelerator_create_ok") != "gpu"
                or runtime.get("fallback_reason") is not None or not gpu_observed):
            raise ValueError("session has no evidence of applied GPU delegation")
        values = [frame["ms"]["model"] for frame in session["frames"] if not frame["warmup"]]
        if (len(values) < 100 or len(values) != footer.get("measured_frames")
                or any(value is None or not math.isfinite(value) or value < 0 for value in values)):
            raise ValueError("at least 100 valid measured model times are required for each session")
        p50 = median(values)
        if p50 <= 0:
            raise ValueError("model p50 must be positive")
        rows.append({"session_id": head["session_id"], "measured_frames": len(values),
                     "model_p50_ms": p50})
    if len(models) != 1:
        raise ValueError("repeat on the same S22+ variant")
    central = median(row["model_p50_ms"] for row in rows)
    estimated = central * tiles
    return {"candidate": candidate, "artifact_sha256": artifact_sha, "sessions": rows,
            "session_p50_median_ms": central, "tiles": tiles, "estimated_per_image_model_ms": estimated,
            "limit_ms": 200, "pass": estimated <= 200}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=INPUT_SIZE, required=True)
    parser.add_argument("--artifact-sha256", required=True)
    parser.add_argument("--session", type=Path, action="append", required=True)
    parser.add_argument("--tiles", type=int, default=1)
    args = parser.parse_args(argv)
    result = score(args.candidate, args.artifact_sha256, args.session, args.tiles)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

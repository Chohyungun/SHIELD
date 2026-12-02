"""Compute Grad-CAM twice for the same boxes and compare the results.

With both input paths omitted, use a temporary synthetic JPEG.
Write the comparison and image hashes to stdout as JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from server.report.gradcam import CHECKPOINT_SHA, METHOD, GradCam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_SHA)
    parser.add_argument("--input-size", type=int, nargs=2, default=(640, 640),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--backend", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--boxes", type=Path,
                        help="JSON list with class and normalized [x1, y1, x2, y2] boxes in xyxy_norm")
    args = parser.parse_args()
    if bool(args.photo) != bool(args.boxes):
        parser.error("--photo and --boxes must be provided together")
    if args.photo and not args.photo.resolve().is_relative_to(
        (Path.home() / "nova508_data").resolve()
    ):
        parser.error("--photo must remain in ~/nova508_data")

    with tempfile.TemporaryDirectory() as temporary:
        photo = args.photo
        if photo is None:
            photo = Path(temporary) / "synthetic.jpg"
            image = Image.new("RGB", (640, 384))
            image.putdata([((x * 5) % 256, (y * 7) % 256, ((x ^ y) * 3) % 256)
                           for y in range(384) for x in range(640)])
            image.save(photo, quality=90)
        model_options = {"checkpoint_sha256": args.checkpoint_sha256,
                         "input_size": tuple(args.input_size)}
        first = GradCam(args.checkpoint, args.backend, **model_options)
        with redirect_stdout(sys.stderr):
            targets = (json.loads(args.boxes.read_text()) if args.boxes
                       else first.reference_boxes(photo))
            a = [cam.facts() for cam in first.compute(photo, targets)]
            second = GradCam(args.checkpoint, args.backend, **model_options)
            b = [cam.facts() for cam in second.compute(photo, targets)]
        print(json.dumps({
            "method": METHOD, "checkpoint_sha256": args.checkpoint_sha256,
            "photo_sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
            "runtime": first.runtime(), "same_results": a == b,
            "heatmaps": sum(row["png_sha256"] is not None for row in a), "results": a,
        }, ensure_ascii=False, indent=2))
        return int(a != b or not any(row["png_sha256"] for row in a)
                   or any(row["backend"] != args.backend for row in a))


if __name__ == "__main__":
    raise SystemExit(main())

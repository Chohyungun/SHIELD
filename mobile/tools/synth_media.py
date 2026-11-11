"""폰 · 에뮬레이터 논리 확인용 합성 입력(이미지 · 영상). seed 고정, 실데이터 아님.

    python -m mobile.tools.synth_media --out <디렉터리> --w 1008 --h 454 --frames 60 --fps 10

기본 크기 1008×454 는 원본 4032×1816 의 1/4(같은 가로세로비) 이다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from export import synth


def frames(n: int, w: int, h: int, seed: int) -> list[np.ndarray]:
    """pattern 합성 영상을 프레임마다 조금씩 밀어 움직임을 만든다(BGR uint8)."""
    base = synth.make_inputs("pattern", n=1, h=h, w=w, seed=seed)[0]  # [3, h, w] RGB
    rgb = (base.transpose(1, 2, 0) * 255).round().astype(np.uint8)
    out = []
    for k in range(n):
        f = np.roll(rgb, shift=(k * 2, k * 3), axis=(0, 1))
        out.append(np.ascontiguousarray(f[..., ::-1]))
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_images(d: str | Path, n: int, w: int, h: int, seed: int = 0) -> list[dict]:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for k, f in enumerate(frames(n, w, h, seed)):
        p = d / f"synth_{k:04d}.png"
        if not cv2.imwrite(str(p), f):
            raise RuntimeError(f"imwrite failed: {p.name}")
        out.append({"file": p.name, "sha256": _sha(p)})
    return out


def write_video(path: str | Path, n: int, w: int, h: int, fps: int = 10, seed: int = 0) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "mp4v"):  # H.264 가 되면 쓰고, 아니면 MPEG-4 Part 2
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if vw.isOpened():
            break
        vw.release()
    else:
        raise RuntimeError("no usable video encoder (avc1, mp4v)")
    for f in frames(n, w, h, seed):
        vw.write(f)
    vw.release()
    return {"file": path.name, "fourcc": fourcc, "frames": n, "w": w, "h": h, "fps": fps, "seed": seed,
            "sha256": _sha(path), "bytes": path.stat().st_size}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.synth_media")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1008)
    ap.add_argument("--h", type=int, default=454)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    info = {"video": write_video(out / "synth.mp4", a.frames, a.w, a.h, a.fps, a.seed),
            "images": write_images(out / "synth_images", min(a.frames, 20), a.w, a.h, a.seed)}
    (out / "synth_media.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info["video"]))

"""합성 검사 이벤트 생성기(seed 고정) — 시험 · 데모 전용, 실데이터 0.

    python -m server.tools.synth_events --seed 0 --n 20 --policy full --out .scratch/synth

같은 (seed, index, 인자) → 같은 이벤트 · 같은 이미지 바이트. 이미지는 PIL 로 만든 잡음 PNG 이며
검출 상자는 무작위다(모델 출력이 아니다). 클래스 맵은 synth-cmap-0.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

KST = timezone(timedelta(hours=9))
BASE_TIME = datetime(2026, 11, 20, 14, 0, 0, tzinfo=KST)
IMAGE_WH = (320, 144)  # 원본 4032×1816 의 가로세로비(약 2.2:1) 를 작게 흉내
SYNTH_CMAP = "synth-cmap-0"
SYNTH_MODEL = {
    "model_id": "det-synth",
    "model_version": "0.0.0-rand",
    "artifact_sha256": hashlib.sha256(b"det-synth/0.0.0-rand").hexdigest(),
    "precision": "fp32",
    "input_size": [640, 640],
    "runtime": "none",
    "delegate": "cpu",
    "class_map_version": SYNTH_CMAP,
}


@dataclass
class SynthEvent:
    event: dict
    blobs: dict[str, tuple[bytes, str]] = field(default_factory=dict)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_event(
    seed: int,
    index: int = 0,
    *,
    policy: str = "metadata",
    n_det: int | None = None,
    hold: bool = False,
    site_id: str = "silo-1",
    zone_id: str | None = None,
    model: dict | None = None,
    measurement: dict | None = None,
) -> SynthEvent:
    rng = random.Random(f"nova508-synth:{seed}:{index}")
    event_id = str(uuid.UUID(int=rng.getrandbits(128), version=4))
    w, h = IMAGE_WH
    img = Image.frombytes("RGB", (w, h), rng.randbytes(w * h * 3))
    img_bytes = _png(img)
    n = rng.randint(0, 3) if n_det is None else n_det
    dets = []
    for _ in range(n):
        ci = rng.randrange(8)
        bw, bh = rng.randint(8, 60), rng.randint(6, 40)
        x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
        dets.append({
            "class_index": ci,
            "category_id": 9000 + ci,
            "score": round(rng.uniform(0.3, 0.99), 3),
            "bbox_xywh": [float(x), float(y), float(bw), float(bh)],
        })
    blobs: dict[str, tuple[bytes, str]] = {}
    uploads = []
    if policy == "full":
        blobs[_sha(img_bytes)] = (img_bytes, "image/png")
        uploads.append({"role": "full", "sha256": _sha(img_bytes), "bytes": len(img_bytes)})
    elif policy == "roi":
        for i, d in enumerate(dets):
            x, y, bw, bh = (int(v) for v in d["bbox_xywh"])
            crop = _png(img.crop((x, y, x + bw, y + bh)))
            blobs[_sha(crop)] = (crop, "image/png")
            uploads.append({"role": "roi", "sha256": _sha(crop), "bytes": len(crop),
                            "detection_index": i, "crop_xywh": list(d["bbox_xywh"])})
    captured = BASE_TIME + timedelta(minutes=seed, seconds=7 * index)
    block = f"B{10 + seed % 5}"
    event = {
        "schema_version": "nova508.inspection_event.v0",
        "event_id": event_id,
        "data_origin": "synthetic",
        "site": {"site_id": site_id, "kind": "virtual"},
        "device": {"device_id": f"dev-synth-{seed % 3}", "model": None, "app_version": "0.0.0"},
        "capture": {
            "captured_at": captured.isoformat(timespec="milliseconds"),
            "source": "synthetic",
            "project_id": None,
            "block_id": block,
            "zone_id": zone_id or f"{block}-Z{index % 4:02d}",
            "frame_index": index,
            "media_ref": f"synth-seed-{seed}",
            "source_ref": f"synth-{seed}-{index:04d}",
        },
        "image": {"sha256": _sha(img_bytes), "width": w, "height": h,
                  "content_type": "image/png", "bytes": len(img_bytes)},
        "model": dict(model or SYNTH_MODEL),
        "postprocess": {"score_threshold": 0.25, "nms_iou": 0.7, "max_det": 100},
        "detections": dets,
        "hold": {"flag": True, "reasons": ["blur"]} if hold else {"flag": False, "reasons": []},
        "transfer": {"policy": policy, "uploads": uploads},
        "device_timings_ms": None,
        "measurement": measurement,
        "delivery": {"attempt": 1, "sent_at": (captured + timedelta(milliseconds=500))
                     .isoformat(timespec="milliseconds")},
    }
    return SynthEvent(event=event, blobs=blobs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="합성 검사 이벤트(seed 고정) 를 파일로 쓴다")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--policy", choices=["full", "roi", "metadata"], default="metadata")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "blobs").mkdir(exist_ok=True)
    lines = []
    for i in range(args.n):
        se = make_event(args.seed, i, policy=args.policy, hold=(i % 10 == 9))
        lines.append(json.dumps(se.event, ensure_ascii=False, sort_keys=True))
        for sha, (data, _ctype) in se.blobs.items():
            (args.out / "blobs" / sha).write_bytes(data)
    events_path = args.out / "events.jsonl"
    events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"seed": args.seed, "n": args.n, "policy": args.policy, "synthetic": True,
                "events_jsonl_sha256": _sha(events_path.read_bytes())}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()

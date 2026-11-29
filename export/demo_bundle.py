"""고정 합성 입력 + tiny FP32/sidecar v2. 새 폴더에만 만들며 IP 네트워크는 차단한다.

python -m export.demo_bundle build --out mobile/app/build/demoBundle
python -m export.demo_bundle verify --out mobile/app/build/demoBundle

assets/demo 만 데모 APK에 포함한다. proof의 실제 LiteRT 출력은 JVM 사건 조립 시험용이다.
검출 목록 재생 모델이 아니며 랜덤 초기화 대역의 연결 확인만을 위한 묶음이다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import socket
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from export import manifest

CONFIG = Path(__file__).parent / "configs/demo_tiny_v2.yaml"
PIN = Path(__file__).parent / "configs/demo_bundle_v1.json"
MODEL = "tiny_demo_fp32.tflite"
SIDECAR = "tiny_demo_fp32.json"
INPUT_NAMES = ("01-grid.png", "02-stripes.png", "03-dark.png")
ASSET_PATHS = (f"models/{MODEL}", f"models/{SIDECAR}",
               *(f"inputs/demo-fixed/{name}" for name in INPUT_NAMES))


@contextlib.contextmanager
def no_ip_network():
    """변환 라이브러리의 실수도 즉시 거부. AF_UNIX 프로세스 내부 통신만 허용한다."""
    attempts = []
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def blocked(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("IP network disabled for synthetic demo bundle")

    def guarded(sock, address):
        return connect(sock, address) if sock.family == socket.AF_UNIX else blocked()

    def guarded_ex(sock, address):
        return connect_ex(sock, address) if sock.family == socket.AF_UNIX else blocked()

    with patch.object(socket, "getaddrinfo", blocked), patch.object(socket, "create_connection", blocked), \
            patch.object(socket.socket, "connect", guarded), patch.object(socket.socket, "connect_ex", guarded_ex):
        yield
    if attempts:
        raise RuntimeError("a library attempted IP network access")


def write_inputs(out: Path) -> None:
    """정수 수식으로 RGB 세 장을 만든다. EXIF 없음, 원본과 모델 크기가 같아 리사이즈 없음."""
    out.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((64, 96))
    grid = np.stack((32 + (x // 8 % 2) * 160, 48 + (y // 8 % 2) * 144,
                     40 + ((x + y) // 8 % 2) * 152), axis=-1).astype(np.uint8)
    stripes = np.stack((40 + (x % 16) * 10, 32 + (y % 16) * 12,
                        48 + ((x + 2 * y) % 16) * 9), axis=-1).astype(np.uint8)
    dark = np.full((64, 96, 3), 8, dtype=np.uint8)  # 보류도 숨기지 않는 고정 입력
    for name, pixels in zip(INPUT_NAMES, (grid, stripes, dark)):
        path = out / name
        if path.exists():
            raise FileExistsError(path.name)
        Image.fromarray(pixels).save(path, format="PNG", compress_level=9)


def build(out: Path) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("demo output must be empty")
    out.mkdir(parents=True, exist_ok=True)
    with no_ip_network():
        # heavy imports도 네트워크 차단 안에서 한다. 설치·체크포인트 다운로드 경로 없음.
        from export import cli, nms, runners

        converted = out / "export"
        args = argparse.Namespace(config=str(CONFIG), out=str(converted), checkpoint=None,
                                  checkpoint_sha256=None, calib_dir=None, compare_dir=None, run_id=None)
        if cli.convert(args) != 0:
            raise RuntimeError("tiny conversion comparison failed; stop before Android implementation")
        root = out / "assets/demo"
        (root / "models").mkdir(parents=True)
        for name in (MODEL, SIDECAR):
            shutil.copyfile(converted / name, root / "models" / name)
        write_inputs(root / "inputs/demo-fixed")
        side = manifest.verify_sidecar(root / "models" / MODEL, root / "models" / SIDECAR)
        lite = runners.LiteRtRunner(root / "models" / MODEL)
        if lite.inp["shape"].tolist() != [1, 64, 96, 3] or \
                len(lite.outs) != 1 or lite.outs[0]["shape"].tolist() != [1, 12, 126]:
            raise ValueError("demo model shape mismatch")
        frames = []
        for name in INPUT_NAMES:
            path = root / "inputs/demo-fixed" / name
            with Image.open(path) as image:
                pixels = np.asarray(image, dtype=np.int32)
            x = pixels.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            luma = (299 * pixels[..., 0] + 587 * pixels[..., 1] + 114 * pixels[..., 2]) // 1000
            raw = lite.run(x)[0]
            t = side["thresholds"]
            dets = nms.postprocess_raw(raw, t["score"], t["iou"], t["max_det"], 96, 64, 96, 64)
            if not np.isfinite(raw).all() or not dets:
                raise ValueError("fixed synthetic input must yield finite raw output and detections")
            frames.append({"file": name, "png_sha256": manifest.sha256_file(path),
                           "raw": raw.reshape(-1).tolist(), "luma": luma.reshape(-1).tolist(),
                           "detections": dets})
        proof = {"artifact_sha256": side["artifact_sha256"], "runner": lite.info(), "frames": frames}
        (out / "proof").mkdir()
        manifest.write_json(out / "proof/litert_outputs.json", proof)
        doc = {"bundle_version": 1, "data_origin": "synthetic", "model_kind": "random-standin",
               "model_file": MODEL, "input_dir": "demo-fixed", "input_count": 3,
               "artifact_sha256": side["artifact_sha256"], "config_sha256": manifest.sha256_file(CONFIG),
               "files": [{"path": p, "sha256": manifest.sha256_file(root / p),
                          "bytes": (root / p).stat().st_size} for p in ASSET_PATHS]}
        manifest.check_no_abs_paths(doc)
        manifest.write_json(root / "bundle.json", doc)
        return verify(out)


def verify(out: Path) -> dict:
    root = Path(out) / "assets/demo"
    doc = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if doc["bundle_version"] != 1 or doc["data_origin"] != "synthetic" or \
            doc["model_kind"] != "random-standin" or doc["config_sha256"] != manifest.sha256_file(CONFIG):
        raise ValueError("demo bundle identity mismatch")
    if [f["path"] for f in doc["files"]] != list(ASSET_PATHS):
        raise ValueError("demo asset list mismatch")
    for f in doc["files"]:
        p = root / f["path"]
        if p.stat().st_size != f["bytes"] or manifest.sha256_file(p) != f["sha256"]:
            raise ValueError(f"demo asset hash/size mismatch: {p.name}")
    side = manifest.verify_sidecar(root / "models" / MODEL, root / "models" / SIDECAR)
    if side["artifact_sha256"] != doc["artifact_sha256"]:
        raise ValueError("demo model hash mismatch")
    if doc != json.loads(PIN.read_text(encoding="utf-8")):
        raise ValueError("demo bundle differs from pinned version 1")
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = build(args.out) if args.command == "build" else verify(args.out)
    print(json.dumps({"bundle": "verified", "artifact_sha256": doc["artifact_sha256"]}))


if __name__ == "__main__":
    main()

"""Kotlin 단위시험이 읽는 공용 fixture 생성기(두 구현 일치 확인용).

    python -m mobile.tools.fixtures --write

- percentile_cases.json: numpy.percentile(linear) 기대값 — 앱의 화면 표시용 Stats 가 같은 값을 내는지.
- sidecar_identity_cases.json: export/manifest.py 의 sidecar → header → 서버 이벤트 model 블록 사상(게이트 X1).
- nms_cases.json 은 export/nms.py 가 만든다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from export import manifest

RES = Path("mobile/app/src/test/resources")


def percentile_cases() -> dict:
    rng = np.random.default_rng(7)
    arrays = [[12.5], [3.0, 1.0], [5.0, 1.0, 4.0, 2.0, 3.0]]
    for n in (31, 300, 1000):
        arrays.append(np.round(rng.lognormal(3.0, 0.4, n), 6).tolist())
    arrays.append([7.0] * 10)
    qs = [0.0, 25.5, 50.0, 90.0, 95.0, 99.0, 100.0]
    cases = [{"values": a, "expected": [float(np.percentile(np.asarray(a), q)) for q in qs]}
             for a in arrays]
    return {"fixture_version": 2, "generator": "mobile/tools/fixtures.py", "method": "numpy linear",
            "numpy": np.__version__, "qs": qs, "cases": cases}


def _sidecar(precision: str, h: int, w: int, in_dtype: str) -> dict:
    fam = "tiny-synth0-000000000000"
    return {
        "sidecar_version": 1, "model_id": f"{fam}-{precision}", "model_version": "0.0.0-synth",
        "artifact_sha256": (precision.encode().hex() * 64)[:64], "class_map_version": "synth-cmap-0",
        "family": fam, "artifact_file": f"tiny_{precision}.tflite", "artifact_bytes": 1000,
        "contract_version": "nova508.model_io/v0", "precision": precision,
        "input": {"h": h, "w": w, "layout": "NHWC", "dtype": in_dtype},
        "output": {"kind": "raw", "shape": [1, 12, 84], "dtype": "float32", "coords": "input_pixels"},
        "classes": [{"index": i, "class_id": i, "name": f"합성결함{i}"} for i in range(8)],
        "thresholds": {"score": 0.25, "iou": 0.7, "max_det": 100, "status": "provisional"},
    }


def sidecar_identity_cases() -> dict:
    specs = [("fp32", 64, 96, "float32", "cpu"), ("fp16", 640, 640, "float32", "gpu"),
             ("int8", 288, 640, "float32", "cpu"), ("int8io", 288, 640, "int8", "other")]
    cases = []
    for prec, h, w, dt, delegate in specs:
        side = _sidecar(prec, h, w, dt)
        header = manifest.header_model_block(side, file_bytes=123456)
        event = manifest.event_model_block(header, runtime="litert", delegate=delegate)
        cases.append({"sidecar": side, "file_bytes": 123456, "runtime": "litert", "delegate": delegate,
                      "expected_header": header, "expected_event": event})
    return {"fixture_version": 1, "generator": "mobile/tools/fixtures.py", "cases": cases}


FIXTURES = {"percentile_cases.json": percentile_cases,
            "sidecar_identity_cases.json": sidecar_identity_cases}


def write_all(res: Path = RES) -> list[Path]:
    res.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in FIXTURES.items():
        p = res / name
        indent = None if name == "percentile_cases.json" else 1  # 긴 수치 배열은 한 줄로
        p.write_text(json.dumps(fn(), ensure_ascii=False, indent=indent, sort_keys=True) + "\n",
                     encoding="utf-8")
        out.append(p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m mobile.tools.fixtures")
    ap.add_argument("--write", action="store_true")
    if ap.parse_args().write:
        for p in write_all():
            print(p)

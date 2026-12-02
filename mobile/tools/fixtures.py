"""Kotlin 단위시험의 Python 참조 fixture를 만든다.

    python -m mobile.tools.fixtures --write

percentile_cases.json은 numpy.percentile(linear) 기대값이다.
sidecar_identity_cases.json은 export/manifest.py로 sidecar 판 2, 측정 header와 사건의 모델 필드를 만든다.
합성 맵은 synth-cmap-0(category 9000+i)이다. nms_cases.json은 export/nms.py가 만든다.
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


def _sidecar(precision: str, h: int, w: int, in_dtype: str, box_units: str) -> dict:
    fam = "yolo11n-synth0-000000000000"
    nc = 8
    return manifest.sidecar_doc(
        f"synth_{precision}.tflite", (precision.encode().hex() * 64)[:64], 1000, family=fam,
        model_version="0.0.0-synth", class_map_version="synth-cmap-0",
        contract_version="nova508.model_io/v0", precision=precision,
        input_spec={"h": h, "w": w, "layout": "NHWC", "dtype": in_dtype, "frame": "exif_applied"},
        output_spec={"kind": "raw", "box_format": "cxcywh", "box_units": box_units, "score": "sigmoid",
                     "shape": [1, 4 + nc, manifest.anchors(h, w)], "dtype": "float32"},
        classes=manifest.sidecar_classes("synth-cmap-0", nc),
        thresholds={"score": 0.25, "iou": 0.7, "max_det": 100, "status": "provisional"},
        sidecar_version=2)


def sidecar_identity_cases() -> dict:
    specs = [("fp32", 64, 96, "float32", "cpu", "input_px"), ("fp16", 640, 640, "float32", "gpu", "normalized_input"),
             ("int8", 288, 640, "float32", "cpu", "normalized_input"), ("int8io", 288, 640, "int8", "other", "input_px")]
    cases = []
    for prec, h, w, dt, delegate, units in specs:
        side = _sidecar(prec, h, w, dt, units)
        header = manifest.header_model_block(side, file_bytes=123456)
        event = manifest.event_model_block(header, runtime="litert", delegate=delegate)
        cases.append({"sidecar": side, "file_bytes": 123456, "runtime": "litert", "delegate": delegate,
                      "expected_header": header, "expected_event": event})
    return {"fixture_version": 2, "generator": "mobile/tools/fixtures.py", "cases": cases}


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

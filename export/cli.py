"""export 단일 진입점.

    python -m export.cli convert --config export/configs/standin_tiny.yaml --out <새 디렉터리>
    python -m export.cli verify --dir <변환 디렉터리>

    python -m export.cli convert --config export/configs/e01_yolo11n_640.yaml --out <새 디렉터리> \
        --run-id <E01 실행 run_id> --checkpoint <last.pt> --checkpoint-sha256 <기록 sha> \
        --calib-dir <yolo/train/images> --compare-dir <yolo/val/images>

Mac(합성 · 소형) 과 Colab(실 체크포인트) 이 같은 명령을 쓴다. 실 체크포인트(model.kind=checkpoint) 는
ultralytics .pt 를 sha256 대조 뒤 적재한다(1102a). 실데이터 경로(--calib-dir · --compare-dir) 는 로컬 승인
설정(configs/local/realdata.yaml) 아래만 허용한다. 출력 디렉터리는 비어 있어야 한다(append-only, 덮어쓰기 없음).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from export import (
    calib,
    checkpoint,
    compare,
    env,
    manifest,
    realdata,
    runners,
    standin,
    synth,
    to_onnx,
    to_tflite,
)

PAIR_KEYS = {"fp32": "tflite_fp32", "fp16": "tflite_fp16", "int8": "tflite_int8_float_io",
             "int8io": "tflite_int8_int_io"}


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalized_output(cfg: dict) -> bool:
    """출력 좌표가 0–1 정규화인지. v2 설정은 output.box_units, v1 은 output.coords(둘 다 있으면 거부)."""
    out = cfg["output"]
    if ("box_units" in out) == ("coords" in out):
        raise ValueError("output needs exactly one of box_units (sidecar v2) or coords (v1)")
    return manifest.output_coords(out, 2 if "box_units" in out else 1) == "normalized"


def build_model(cfg: dict, args: argparse.Namespace | None = None):
    m = cfg["model"]
    hw = tuple(cfg["imgsz"])
    if m["kind"] == "checkpoint":
        if args is None or not args.checkpoint or not args.checkpoint_sha256:
            raise ValueError("model.kind=checkpoint needs --checkpoint and --checkpoint-sha256")
        if cfg["output"]["kind"] != "raw":
            raise NotImplementedError("CLI compares raw outputs only")
        return checkpoint.load_ultralytics(args.checkpoint, args.checkpoint_sha256, nc=m["nc"],
                                           normalize_coords=normalized_output(cfg),
                                           imgsz=hw)
    if args is not None and args.checkpoint:
        raise ValueError(f"--checkpoint given but model.kind={m['kind']!r}")
    if m["kind"] == "tiny":
        return standin.build_tiny(nc=m["nc"], imgsz=hw, seed=m["seed"])
    if m["kind"] == "ultralytics":
        if cfg["output"]["kind"] != "raw":
            raise NotImplementedError("CLI compares raw outputs only; e2e is covered by tests (단계 7)")
        return standin.build_ultralytics(m["yaml"], nc=m["nc"], seed=m["seed"],
                                         normalize_coords=normalized_output(cfg),
                                         imgsz=hw)
    raise ValueError(f"unknown model kind {m['kind']!r}")


def class_list(class_map_version: str, nc: int, sidecar_version: int = 1) -> list[dict]:
    """sidecar classes. v2 는 E 등록 맵 사본의 행(category_id), 미등록 맵은 거부. v1 은 예전 꼴(측정 전용)."""
    if sidecar_version == 2:
        return manifest.sidecar_classes(class_map_version, nc)
    if class_map_version == "synth-cmap-0":  # v1(측정 전용) 예전 꼴 — 사건을 만들지 않는다
        return [{"index": i, "class_id": i, "name": f"합성결함{i}"} for i in range(nc)]
    if class_map_version == "m507-scratch-nc1" and nc == 1:  # 중간 과제 단일 클래스(data.yaml names)
        return [{"index": 0, "class_id": 0, "name": "scratch"}]
    raise NotImplementedError(f"class map {class_map_version!r}: A 의 class_map 계약 파일 소비 전")


def resolve_run_id(cfg: dict, args: argparse.Namespace) -> None:
    """설정의 model.run_id 가 null 이면(E01 — 비교군 · 시드마다 다름) --run-id 가 필요하다. 둘 다 있으면 거부."""
    m = cfg["model"]
    given = getattr(args, "run_id", None)
    if m.get("run_id") is None:
        if not given:
            raise ValueError("model.run_id is null in config: pass --run-id")
        m["run_id"] = given
    elif given:
        raise ValueError(f"--run-id given but config fixes model.run_id={m['run_id']!r}")


def weights_sha256(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def compare_inputs(cfg: dict, args: argparse.Namespace, approval: dict | None) -> tuple[dict, dict]:
    """대조 입력: 합성 kind 들, 그리고 kinds 에 image_dir 가 있으면 --compare-dir 에서 seed 고정 n 장."""
    h, w = cfg["imgsz"]
    c = cfg["compare"]
    xs, desc = {}, {}
    for kind in c["kinds"]:
        if kind == "image_dir":
            if approval is None or not getattr(args, "compare_dir", None):
                raise realdata.RealDataNotApproved("compare kind image_dir needs --compare-dir and approval")
            d = realdata.require_approved(args.compare_dir, approval)
            sel = realdata.select_files(d, c["n"], c["seed"])
            xs[kind] = realdata.load_inputs(sel["files"], (h, w))
            desc[kind] = {"split": d.parent.name if d.name == "images" else d.name, "n": c["n"],
                          "seed": c["seed"], "candidates": sel["candidates"], "ids_sha256": sel["ids_sha256"]}
        else:
            xs[kind] = synth.make_inputs(kind, n=c["n"], h=h, w=w, seed=c["seed"])
            desc[kind] = {"synthetic": True, "n": c["n"], "seed": c["seed"]}
    return xs, desc


def _compare_pair(name: str, ref, test, cfg: dict, tol: dict, xs: dict) -> dict:
    per_kind, reasons, ok = {}, [], True
    for kind, x in xs.items():
        met = compare.compare_batch(ref, test, x, cfg["output"]["kind"], cfg["model"]["nc"])
        v = compare.judge(met, tol)
        per_kind[kind] = met
        ok &= v["pass"]
        reasons += [f"{kind}: {r}" for r in v["reasons"]]
    return {"pair": name, "per_kind": per_kind,
            "verdict": {"pass": ok, "role": tol.get("role", "pass"), "reasons": reasons}}


def _input_spec(r: runners.LiteRtRunner, cfg: dict) -> dict:
    h, w = cfg["imgsz"]
    scale, zp = r.inp["quantization"]
    spec = {"h": h, "w": w, "layout": "NHWC", "dtype": str(r.input_dtype),
            **cfg["preprocess"]}
    if r.input_dtype != np.float32:
        spec["quant"] = {"scale": float(scale), "zero_point": int(zp)}
    return spec


def _output_spec(r: runners.LiteRtRunner, cfg: dict) -> dict:
    od = r.outs[0]
    spec = {**cfg["output"], "shape": od["shape"].tolist(), "dtype": str(np.dtype(od["dtype"]))}
    if np.dtype(od["dtype"]) != np.float32:
        scale, zp = od["quantization"]
        spec["quant"] = {"scale": float(scale), "zero_point": int(zp)}
    return spec


def convert(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    resolve_run_id(cfg, args)
    if args.checkpoint and cfg["model"]["kind"] != "checkpoint":
        raise ValueError(f"--checkpoint given but model.kind={cfg['model']['kind']!r}")
    real = cfg["model"]["kind"] == "checkpoint" or cfg.get("calibration", {}).get("source") == "image_dir" \
        or "image_dir" in cfg["compare"]["kinds"]
    approval = realdata.load_approval(realdata.LOCAL_CONFIG) if real else None
    frame = cfg.get("preprocess", {}).get("frame")
    if frame not in (None, "exif_applied"):
        # D19: realdata.read_label_frame 은 EXIF 를 적용한다. 다른 프레임을 선언한 설정(예: M507 v3 의
        # stored_no_exif_rotation)으로 다시 변환하면 sidecar 선언과 실제 입력이 어긋나므로 거부한다.
        raise ValueError(f"preprocess.frame {frame!r} not supported since D19 (exif_applied only)")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory not empty (append-only): {out.name}")
    out.mkdir(parents=True, exist_ok=True)
    env.apply_offline_env()

    m = cfg["model"]
    stem, hw = cfg["stem"], tuple(cfg["imgsz"])
    if args.checkpoint:
        realdata.require_approved(args.checkpoint, approval)
    model = build_model(cfg, args)
    xs, compare_desc = compare_inputs(cfg, args, approval)
    onnx_path = out / f"{stem}.onnx"
    onnx_info = to_onnx.export_onnx(model, hw, onnx_path, opset=cfg["opset"])

    cal = None
    if "int8" in cfg["precisions"]:
        c = cfg["calibration"]
        if c["source"] == "image_dir":
            if not getattr(args, "calib_dir", None):
                raise realdata.RealDataNotApproved("calibration source image_dir needs --calib-dir")
            cal = calib.from_image_dir(args.calib_dir, n=c["n"], seed=c["seed"], hw=hw, approval=approval)
        elif c["source"] == "synthetic":
            cal = calib.synthetic(n=c["n"], h=hw[0], w=hw[1], seed=c["seed"])
        else:
            cal = calib.from_manifest(c)  # A manifest 소비 전에는 거부(fail-closed)
    tfl = to_tflite.convert(onnx_path, out, stem, precisions=cfg["precisions"],
                            calibration=None if cal is None else cal.data,
                            quant_type=cfg.get("quant_type", "per-channel"))

    tols = compare.load_tolerances()
    ref = runners.TorchRunner(model)
    comparisons = [_compare_pair("onnx_fp32", ref, runners.OrtRunner(onnx_path), cfg,
                                 tols["onnx_fp32"], xs)]
    family = f"{m['arch']}-{m['run_id']}-{weights_sha256(model)[:12]}"
    artifacts, lite_info = [], None
    for prec, path in tfl["artifacts"].items():
        r = runners.LiteRtRunner(path)
        lite_info = r.info()
        comparisons.append({**_compare_pair(PAIR_KEYS[prec], ref, r, cfg, tols[PAIR_KEYS[prec]], xs),
                            "artifact": path.name})
        side = manifest.build_sidecar(
            path, family=family, model_version=m["model_version"],
            class_map_version=m["class_map_version"], contract_version=cfg["contract_version"],
            precision=prec, input_spec=_input_spec(r, cfg), output_spec=_output_spec(r, cfg),
            classes=class_list(m["class_map_version"], m["nc"], cfg.get("sidecar_version", 1)),
            thresholds=cfg["thresholds"], sidecar_version=cfg.get("sidecar_version", 1))
        side_path = out / f"{path.stem}.json"
        side_sha = manifest.write_json(side_path, side)
        artifacts.append({"file": path.name, "precision": prec, "bytes": path.stat().st_size,
                          "sha256": side["artifact_sha256"], "model_id": side["model_id"],
                          "sidecar": side_path.name, "sidecar_sha256": side_sha})

    import ai_edge_litert
    import onnxruntime

    doc = {
        "manifest_version": 1,
        "created_utc": manifest.utc_now(),
        "repo_commit": manifest.git_commit(),
        "host": manifest.host_info(),
        "config": {"file": Path(args.config).name,
                   "sha256": manifest.sha256_file(args.config)},
        "family": family,
        "source": {"run_id": m["run_id"], "weights_sha256": weights_sha256(model),
                   "kind": m["kind"], "arch": m["arch"],
                   "checkpoint": None if not args.checkpoint else {
                       "file": Path(args.checkpoint).name, "sha256": args.checkpoint_sha256}},
        "compare_inputs": compare_desc,
        "real_data_approval": None if approval is None else approval["approval"],
        "onnx": {"file": onnx_path.name, "sha256": manifest.sha256_file(onnx_path),
                 "bytes": onnx_path.stat().st_size,
                 **{k: onnx_info[k] for k in ("opset", "exporter", "input_shape", "output_shapes")}},
        "tools": {"torch": onnx_info["torch"], "onnx": onnx_info["onnx"],
                  "onnxslim": onnx_info["onnxslim"], "onnxruntime": onnxruntime.__version__,
                  "onnx2tf": tfl["onnx2tf"], "tensorflow": tfl["tensorflow"],
                  "ai_edge_litert": getattr(ai_edge_litert, "__version__", None)
                  or (lite_info or {}).get("ai_edge_litert", "?")},
        "onnx2tf": {"quant_type": tfl["quant_type"], "not_use_onnxsim": True,
                    "output_signaturedefs": True},
        "onnx2tf_dummy_data": tfl["onnx2tf_dummy_data"],
        "calibration": None if cal is None else cal.descriptor,
        "artifacts": artifacts,
        "comparisons": comparisons,
        "tolerance_status": compare.tolerance_status(),
    }
    manifest.check_no_abs_paths(doc)
    manifest.write_json(out / "export_manifest.json", doc)
    failed = [c["pair"] for c in comparisons if not c["verdict"]["pass"]]
    for c in comparisons:
        print(f"{c['pair']:<22} {'PASS' if c['verdict']['pass'] else 'FAIL'} "
              f"({c['verdict']['role']})")
    return 1 if failed else 0


def verify(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    doc = json.loads((d / "export_manifest.json").read_text(encoding="utf-8"))
    problems = []
    if manifest.sha256_file(d / doc["onnx"]["file"]) != doc["onnx"]["sha256"]:
        problems.append(doc["onnx"]["file"])
    for a in doc["artifacts"]:
        try:
            if manifest.sha256_file(d / a["file"]) != a["sha256"]:
                problems.append(a["file"])
            if manifest.sha256_file(d / a["sidecar"]) != a["sidecar_sha256"]:
                problems.append(a["sidecar"])
            manifest.verify_sidecar(d / a["file"], d / a["sidecar"])
        except (OSError, manifest.ArtifactMismatch) as e:
            problems.append(f"{a['file']}: {e}")
    for p in problems:
        print(f"MISMATCH {p}")
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m export.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="PyTorch → ONNX → TFLite 변환 · 대조 · sidecar · manifest")
    c.add_argument("--config", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--checkpoint", default=None)
    c.add_argument("--checkpoint-sha256", default=None)
    c.add_argument("--calib-dir", default=None)
    c.add_argument("--compare-dir", default=None)
    c.add_argument("--run-id", default=None, help="설정의 model.run_id 가 null 일 때만(E01 비교군 · 시드)")
    v = sub.add_parser("verify", help="manifest 의 sha256 재계산 · sidecar 대조")
    v.add_argument("--dir", required=True)
    args = ap.parse_args(argv)
    return convert(args) if args.cmd == "convert" else verify(args)


if __name__ == "__main__":
    sys.exit(main())

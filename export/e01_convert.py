"""기존 변환 엔진을 조합하는 E01 전용 경로. 기존 CLI/데모 파일은 변경하지 않는다."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from export.e01_checkpoint import export_copy
from export.e01_common import check_deadline, digest, new_json, sha256_file
from export.e01_evaluate import PytorchRunner, checked_raw, evaluate, input_stream


def compare_runner(ref, other, inputs, tolerance, deadline, *, hw=(640, 640), nc=1):
    from export import compare

    refs, tests = [], []
    for x in inputs:
        check_deadline(deadline)
        refs.append(checked_raw(ref.run(x)[0], hw, nc))
        tests.append(checked_raw(other.run(x)[0], hw, nc))
    metrics = compare.compare_arrays(np.concatenate(refs), np.concatenate(tests), "raw", nc)
    return {"metrics": metrics, "verdict": compare.judge(metrics, tolerance)}


def convert_model(model, train_cfg, source: dict, prepared, out: Path, approval: dict,
                  code_info: dict, *, deadline: float) -> dict:
    from export import calib, cli, compare, manifest, realdata, runners, to_onnx, to_tflite
    from export.e01_common import strict_json

    check_deadline(deadline)
    t0 = time.monotonic()
    config_file = Path(__file__).parent / "configs/e01_yolo11n_640.yaml"
    cfg = cli.load_config(config_file)
    if cfg["sidecar_version"] != 2 or cfg["imgsz"] != [640, 640]:
        raise ValueError("E01 export config changed")
    cfg["model"]["run_id"] = source["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    stem, hw = cfg["stem"], (640, 640)
    exp = export_copy(model)
    ref = runners.TorchRunner(exp)
    original = PytorchRunner(model)
    inputs = [x for _, x, _ in input_stream(prepared.index.root, prepared.choices["compare"])]
    tols = compare.load_tolerances()
    # 원본 → 융합/정규화 연결 검사. 가장 엄격한 기존 FP32 허용치를 그대로 사용.
    class NormalizedOriginal:
        def run(self, x):
            raw = checked_raw(original.run(x)[0]).copy()
            raw[:, :4] /= np.array([640, 640, 640, 640], np.float32)[None, :, None]
            return [raw]

    comparisons = {"export_bridge": compare_runner(
        NormalizedOriginal(), ref, inputs, tols["onnx_fp32"], deadline)}
    if not comparisons["export_bridge"]["verdict"]["pass"]:
        new_json(out / "failed_comparisons.json", comparisons)
        raise ValueError("unfused/export-form bridge failed")
    onnx_path = out / f"{stem}.onnx"
    info = to_onnx.export_onnx(exp, hw, onnx_path, opset=cfg["opset"])
    check_deadline(deadline)
    cal = calib.from_image_dir(prepared.index.root / "train/images", 128, 0, hw, approval)
    selected = strict_json(prepared.private_file.read_bytes())["selected"]["calibration"]
    if cal.descriptor["ids_sha256"] != digest("\n".join(selected).encode()):
        raise ValueError("calibration differs from the sealed selection")
    tfl = to_tflite.convert(onnx_path, out, stem, precisions=cfg["precisions"],
                            calibration=cal.data, quant_type=cfg["quant_type"])
    check_deadline(deadline)
    comparisons["onnx_fp32"] = compare_runner(
        ref, runners.OrtRunner(onnx_path), inputs, tols["onnx_fp32"], deadline)
    family = f"yolo11n-{source['run_id']}-{cli.weights_sha256(exp)[:12]}"
    artifacts, validation_runners = [], {"pytorch_fp32": original}
    for precision, path in tfl["artifacts"].items():
        r = runners.LiteRtRunner(path)
        pair = cli.PAIR_KEYS[precision]
        comparisons[pair] = compare_runner(ref, r, inputs, tols[pair], deadline)
        side = manifest.build_sidecar(
            path, family=family, model_version=cfg["model"]["model_version"],
            class_map_version=cfg["model"]["class_map_version"],
            contract_version=cfg["contract_version"], precision=precision,
            input_spec=cli._input_spec(r, cfg), output_spec=cli._output_spec(r, cfg),
            classes=cli.class_list(cfg["model"]["class_map_version"], 1, 2),
            thresholds=cfg["thresholds"], sidecar_version=2)
        sidepath = path.with_suffix(".json")
        sidesha = new_json(sidepath, side)
        artifacts.append({"file": path.name, "precision": precision,
                          "bytes": path.stat().st_size, "sha256": side["artifact_sha256"],
                          "sidecar": sidepath.name, "sidecar_sha256": sidesha,
                          "model_id": side["model_id"], "auxiliary": precision == "int8io"})
        if precision != "int8io":
            validation_runners[f"tflite_{precision}"] = r
    new_json(out / "comparisons.json", comparisons)
    if not all(v["verdict"]["pass"] for v in comparisons.values()):
        raise ValueError("conversion numeric tolerance failure; see comparisons.json")
    private = strict_json(prepared.private_file.read_bytes())
    val_keys = {r["image_key"] for r in private["rows"] if r["split"] == "val"}
    validation = evaluate(prepared.index.root, prepared.val, validation_runners, train_cfg.eval,
                          expected_keys=val_keys, deadline=deadline)
    validation["data_selection"] = prepared.summary
    val_sha = new_json(out / "val_report.json", validation)
    doc = {"manifest_version": 1, "schema": "nova508.e01.export/v1",
           "created_utc": manifest.utc_now(), "repo_commit": code_info["export_commit"],
           "code": code_info, "host": manifest.host_info(), "family": family,
           "config": {"file": config_file.name, "sha256": sha256_file(config_file)},
           "source": {k: v for k, v in source.items() if k != "inputs"},
           "weights_sha256": cli.weights_sha256(exp), "data": prepared.summary,
           "real_data_approval": approval["approval"], "calibration": cal.descriptor,
           "compare_input_sha256": digest(b"".join(x.tobytes() for x in inputs)),
           "preprocess_profiles": {"calibration": "export.PIL_bilinear",
                                   "comparison_and_val": "training.9e24178.cv2_INTER_LINEAR"},
           "onnx": {"file": onnx_path.name, "sha256": realdata.sha256_file(onnx_path),
                    "bytes": onnx_path.stat().st_size, **info},
           "artifacts": artifacts, "comparisons": comparisons,
           "tolerance_status": compare.tolerance_status(),
           "val": {"file": "val_report.json", "sha256": val_sha,
                   "decision": validation["decision"]},
           "elapsed_s": time.monotonic() - t0}
    manifest.check_no_abs_paths(doc)
    new_json(out / "export_manifest.json", doc)
    # 해시 검증 CLI를 출력 파싱 없이 함수로 재사용한다.
    from argparse import Namespace

    if cli.verify(Namespace(dir=out)) != 0:
        raise ValueError("final export verification failed")
    return validation["decision"]

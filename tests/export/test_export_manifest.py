"""단계 5: export CLI · manifest · 산출물별 sidecar(게이트 C2) · 모델 식별 4요소 일치(게이트 X1)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from export import cli, manifest, realdata

CONFIG = Path("export/configs/standin_tiny.yaml")
GOLDEN_DIR = Path("tests/fixtures/contracts")  # B · 지식 모듈 골든 fixture 배포 위치(검토 지정 전 가정)


@pytest.fixture(scope="module")
def run_dir(net_guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("cli")
    assert cli.main(["convert", "--config", str(CONFIG), "--out", str(out)]) == 0
    return out


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_writes_artifacts_sidecars_and_manifest(run_dir):
    names = sorted(p.name for p in run_dir.iterdir())
    for stem in ("tiny_fp32", "tiny_fp16", "tiny_int8", "tiny_int8io"):
        assert f"{stem}.tflite" in names and f"{stem}.json" in names
    assert "tiny.onnx" in names and "export_manifest.json" in names


def test_one_sidecar_per_artifact_with_identity(run_dir):
    m = _load(run_dir / "export_manifest.json")
    ids = set()
    for art in m["artifacts"]:
        side = _load(run_dir / art["sidecar"])
        assert Path(art["sidecar"]).stem == Path(art["file"]).stem
        assert side["artifact_sha256"] == manifest.sha256_file(run_dir / art["file"])
        for key in manifest.IDENTITY_KEYS:
            assert isinstance(side[key], str) and side[key]
        assert side["class_map_version"] == "synth-cmap-0"
        assert side["family"] == m["family"]
        ids.add(side["model_id"])
    assert len(ids) == len(m["artifacts"])  # model_id 는 산출물(정밀도) 마다 유일


def test_sidecar_tamper_detected(run_dir, tmp_path):
    for name in ("tiny_fp32.tflite", "tiny_fp32.json"):
        shutil.copy(run_dir / name, tmp_path / name)
    manifest.verify_sidecar(tmp_path / "tiny_fp32.tflite", tmp_path / "tiny_fp32.json")
    data = bytearray((tmp_path / "tiny_fp32.tflite").read_bytes())
    data[-1] ^= 0xFF
    (tmp_path / "tiny_fp32.tflite").write_bytes(bytes(data))
    with pytest.raises(manifest.ArtifactMismatch):
        manifest.verify_sidecar(tmp_path / "tiny_fp32.tflite", tmp_path / "tiny_fp32.json")


def test_manifest_hashes_recompute(run_dir):
    m = _load(run_dir / "export_manifest.json")
    for art in m["artifacts"]:
        assert manifest.sha256_file(run_dir / art["file"]) == art["sha256"]
        assert (run_dir / art["file"]).stat().st_size == art["bytes"]
        assert manifest.sha256_file(run_dir / art["sidecar"]) == art["sidecar_sha256"]
    assert manifest.sha256_file(run_dir / m["onnx"]["file"]) == m["onnx"]["sha256"]


def test_manifest_records_tools_calibration_and_comparisons(run_dir):
    m = _load(run_dir / "export_manifest.json")
    for tool in ("torch", "onnx", "onnxruntime", "onnxslim", "onnx2tf", "tensorflow", "ai_edge_litert"):
        assert m["tools"][tool]
    assert m["onnx"]["exporter"] == "torchscript" and m["onnx"]["opset"] == 17
    assert m["calibration"]["source"] == "synthetic" and m["calibration"]["smoke_only"] is True
    assert m["onnx2tf_dummy_data"]["source"] == "synthetic-pattern"
    roles = {c["pair"]: c["verdict"]["role"] for c in m["comparisons"]}
    assert roles["onnx_fp32"] == "pass" and roles["tflite_int8_float_io"] == "record"
    assert all(c["verdict"]["pass"] for c in m["comparisons"])
    assert m["tolerance_status"] == "provisional"


def test_manifest_has_no_absolute_paths(run_dir):
    text = (run_dir / "export_manifest.json").read_text(encoding="utf-8")
    for side in run_dir.glob("*.json"):
        text += side.read_text(encoding="utf-8")
    for bad in ("/Users/", "/home/", "/content/drive", "/private/", str(Path.home())):
        assert bad not in text, bad
    manifest.check_no_abs_paths(json.loads((run_dir / "export_manifest.json").read_text()))
    with pytest.raises(ValueError):
        manifest.check_no_abs_paths({"a": ["ok", {"b": "/tmp/x"}]})


def test_identity_carried_sidecar_to_header_to_event(run_dir):
    # 게이트 X1: sidecar → 측정 세션 header → D 이벤트 model 블록이 4요소를 같은 값으로 나른다.
    for art in _load(run_dir / "export_manifest.json")["artifacts"]:
        side = _load(run_dir / art["sidecar"])
        header = manifest.header_model_block(side, file_bytes=art["bytes"])
        event = manifest.event_model_block(header, runtime="litert", delegate="cpu")
        assert manifest.identity(side) == manifest.identity(header) == manifest.identity(event)
        # D 스키마 v0 model 블록의 필드 · 값 범위
        assert set(event) == {"model_id", "model_version", "artifact_sha256", "precision",
                              "input_size", "runtime", "delegate", "class_map_version"}
        assert event["precision"] in {"fp32", "fp16", "int8"}
        assert event["delegate"] in {"nnapi", "gpu", "cpu", "other"}
        assert event["input_size"] == [side["input"]["w"], side["input"]["h"]]  # D 는 [w, h]


def test_event_block_rejects_unknown_delegate(run_dir):
    side = _load(run_dir / "tiny_fp32.json")
    with pytest.raises(ValueError):
        manifest.event_model_block(manifest.header_model_block(side, file_bytes=1),
                                   runtime="litert", delegate="tpu")


def test_cli_verify_passes_then_fails_after_tamper(run_dir, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    assert cli.main(["verify", "--dir", str(copy)]) == 0
    (copy / "tiny_fp16.tflite").write_bytes(b"tampered")
    assert cli.main(["verify", "--dir", str(copy)]) != 0


def test_cli_refuses_checkpoint_for_standin_config(tmp_path):
    with pytest.raises(ValueError, match="model.kind"):
        cli.main(["convert", "--config", str(CONFIG), "--out", str(tmp_path),
                  "--checkpoint", "x.pt", "--checkpoint-sha256", "0" * 64])


def test_cli_checkpoint_config_fails_closed_without_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(realdata, "LOCAL_CONFIG", tmp_path / "missing.yaml")
    with pytest.raises(realdata.RealDataNotApproved):
        cli.main(["convert", "--config", "export/configs/m507_yolo11n_640.yaml", "--out", str(tmp_path / "o"),
                  "--checkpoint", "x.pt", "--checkpoint-sha256", "0" * 64])
    assert not (tmp_path / "o").exists()


def test_cli_refuses_non_d19_frame_config(tmp_path, monkeypatch):
    # D19(검증 규칙): M507 v3 설정(frame: stored_no_exif_rotation)은 다시 변환하지 않는다 — 승인이 있어도 거부.
    import yaml

    cfg = tmp_path / "realdata.yaml"
    cfg.write_text(yaml.safe_dump({"approval": "test", "approved_roots": [str(tmp_path)]}), encoding="utf-8")
    monkeypatch.setattr(realdata, "LOCAL_CONFIG", cfg)
    with pytest.raises(ValueError, match="D19"):
        cli.main(["convert", "--config", "export/configs/m507_yolo11n_640.yaml", "--out", str(tmp_path / "o"),
                  "--checkpoint", str(tmp_path / "x.pt"), "--checkpoint-sha256", "0" * 64])
    assert not (tmp_path / "o").exists()


def test_cli_refuses_existing_run_dir(run_dir):
    # append-only: 이미 산출물이 있는 디렉터리에는 덮어쓰지 않는다.
    with pytest.raises(FileExistsError):
        cli.main(["convert", "--config", str(CONFIG), "--out", str(run_dir)])


@pytest.mark.skipif(not (GOLDEN_DIR / "golden_event_v0.json").exists(),
                    reason="B golden_detections_v0 · D golden_event_v0 미배포(게이트 X1 공용 fixture 대기)")
def test_golden_event_identity_roundtrip():
    event = _load(GOLDEN_DIR / "golden_event_v0.json")
    assert len(manifest.identity(event["model"])) == 4

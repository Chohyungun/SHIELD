"""sidecar 판 2 · 등록 클래스 맵 소비(검증 규칙 · 조건 4 · 9, 미니스펙 §8)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from export import cli, manifest, realdata

E01 = Path("export/configs/e01_yolo11n_640.yaml")
M507 = Path("export/configs/m507_yolo11n_640.yaml")


def _v2(**over) -> dict:
    kw = {"family": "yolo11n-r-000000000000", "model_version": "0.0.0", "class_map_version": "e01-scratch-nc1-v1",
          "contract_version": "nova508.model_io/v0", "precision": "fp32",
          "input_spec": {"h": 640, "w": 640, "layout": "NHWC", "dtype": "float32", "frame": "exif_applied"},
          "output_spec": {"kind": "raw", "box_format": "cxcywh", "box_units": "normalized_input",
                          "score": "sigmoid", "shape": [1, 5, 8400], "dtype": "float32"},
          "classes": manifest.sidecar_classes("e01-scratch-nc1-v1", 1),
          "thresholds": {"score": 0.25, "iou": 0.7, "max_det": 300}, "sidecar_version": 2}
    kw.update(over)
    return manifest.sidecar_doc("m.tflite", "a" * 64, 10, **kw)


def test_map_copies_are_byte_identical_to_registered_files():
    # 사본 sha256 을 먼저 대조(서버 e93faa6 의 등록 파일 값) — 그다음에만 행을 읽는다
    for version, (name, sha) in manifest.CLASS_MAPS.items():
        assert hashlib.sha256((manifest.CLASS_MAP_DIR / name).read_bytes()).hexdigest() == sha
        assert manifest.load_class_map(version)["version"] == version
    assert manifest.load_class_map("e01-scratch-nc1-v1")["classes"] == [(0, 302, "scratch")]
    synth = manifest.load_class_map("synth-cmap-0")["classes"]
    assert [(i, c) for i, c, _ in synth] == [(i, 9000 + i) for i in range(8)]


def test_tampered_map_copy_is_refused(tmp_path, monkeypatch):
    name, _ = manifest.CLASS_MAPS["e01-scratch-nc1-v1"]
    (tmp_path / name).write_bytes((manifest.CLASS_MAP_DIR / name).read_bytes().replace(b"302", b"303"))
    monkeypatch.setattr(manifest, "CLASS_MAP_DIR", tmp_path)
    with pytest.raises(manifest.ArtifactMismatch):
        manifest.load_class_map("e01-scratch-nc1-v1")


def test_unregistered_map_makes_no_v2_sidecar():
    # 조건 9: M507 맵은 사건을 만들지 않는다 → v2 sidecar 를 만들지 않는다(v1 측정 전용은 그대로)
    with pytest.raises(manifest.UnregisteredClassMap):
        manifest.sidecar_classes("m507-scratch-nc1", 1)
    with pytest.raises(manifest.UnregisteredClassMap):
        cli.class_list("m507-scratch-nc1", 1, sidecar_version=2)
    assert cli.class_list("m507-scratch-nc1", 1) == [{"index": 0, "class_id": 0, "name": "scratch"}]


def test_v2_sidecar_blocks():
    doc = _v2()
    assert doc["sidecar_version"] == 2
    assert doc["model_io"] == {"version": "v0.1", "geometry_golden_sha256": manifest.GEOMETRY_GOLDEN_SHA256}
    assert doc["contract_version"] == "nova508.model_io/v0"  # B 레코드 문자열 그대로(Q6)
    assert "nova508.model_io/v0.1" not in repr(doc)
    assert doc["class_map_sha256"] == manifest.CLASS_MAPS["e01-scratch-nc1-v1"][1]
    assert doc["classes"] == [{"index": 0, "category_id": 302, "name_en": "scratch"}]
    assert manifest.output_coords(doc["output"], 2) == "normalized"
    assert manifest.output_coords({"box_units": "input_px"}, 2) == "input_pixels"
    assert manifest.output_coords({"coords": "normalized"}, 1) == "normalized"  # v1
    with pytest.raises(ValueError):
        manifest.output_coords({}, 1)  # v1 기본값 없음(앱과 같음, 검증 규칙)


@pytest.mark.parametrize("over", [
    {"output_spec": {"kind": "raw", "box_units": "pixels", "shape": [1, 5, 8400]}},
    {"output_spec": {"kind": "raw", "coords": "normalized", "shape": [1, 5, 8400]}},
    {"output_spec": {"kind": "raw", "box_units": "input_px", "coords": "input_pixels", "shape": [1, 5, 8400]}},
    {"output_spec": {"kind": "e2e", "box_units": "input_px", "shape": [1, 300, 6]}},
    {"output_spec": {"kind": "e2e", "box_units": "input_px", "shape": [1, 5, 8400]}},  # kind 만 틀림
    {"output_spec": {"kind": "raw", "box_units": "input_px", "shape": [1, 300, 6]}},
    {"output_spec": {"kind": "raw", "box_units": "input_px", "shape": [1, 8400, 5]}},
    {"output_spec": {"kind": "raw", "box_units": "input_px", "shape": [1, 6, 8400]}},
    {"input_spec": {"h": 640, "w": 640, "layout": "NHWC", "dtype": "float32", "frame": "stored_no_exif_rotation"}},
    {"input_spec": {"h": 640, "w": 640, "layout": "NHWC", "dtype": "float32"}},
    {"classes": [{"index": 0, "class_id": 0, "name": "scratch"}]},
    {"classes": [{"index": 0, "category_id": 6, "name_en": "scratch"}]},
    {"class_map_version": "synth-cmap-0"},  # 맵 8 클래스 ≠ shape nc 1
])
def test_v2_sidecar_rejects(over):
    with pytest.raises(ValueError):
        _v2(**over)


def test_anchor_count():
    assert manifest.anchors(640, 640) == 8400
    assert manifest.anchors(288, 640) == 3780
    assert manifest.anchors(64, 96) == 126


def test_e01_config_declares_v2():
    cfg = cli.load_config(E01)
    assert cfg["sidecar_version"] == 2
    assert cfg["model"]["class_map_version"] == "e01-scratch-nc1-v1" and cfg["model"]["nc"] == 1
    assert cfg["model"]["run_id"] is None
    assert cfg["preprocess"]["frame"] == "exif_applied"
    assert cfg["output"]["box_units"] == "normalized_input" and "coords" not in cfg["output"]
    assert cfg["contract_version"] == "nova508.model_io/v0"
    assert cli.normalized_output(cfg) is True
    assert cli.class_list("e01-scratch-nc1-v1", 1, 2) == [{"index": 0, "category_id": 302, "name_en": "scratch"}]
    # 원문에 Drive ID · 개인 절대경로 없음
    text = E01.read_text(encoding="utf-8")
    assert "/Users/" not in text and "drive.google" not in text


def test_normalized_output_needs_exactly_one_key():
    assert cli.normalized_output({"output": {"coords": "input_pixels"}}) is False
    with pytest.raises(ValueError):
        cli.normalized_output({"output": {}})
    with pytest.raises(ValueError):
        cli.normalized_output({"output": {"coords": "normalized", "box_units": "normalized_input"}})


def test_run_id_rules():
    cfg = cli.load_config(E01)
    with pytest.raises(ValueError, match="--run-id"):
        cli.resolve_run_id(cfg, argparse.Namespace(run_id=None))
    cli.resolve_run_id(cfg, argparse.Namespace(run_id="e01-local-s0"))
    assert cfg["model"]["run_id"] == "e01-local-s0"
    fixed = cli.load_config(M507)
    with pytest.raises(ValueError, match="fixes model.run_id"):
        cli.resolve_run_id(fixed, argparse.Namespace(run_id="other"))
    cli.resolve_run_id(fixed, argparse.Namespace(run_id=None))


def test_e01_convert_needs_run_id_then_fails_closed(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--run-id"):
        cli.main(["convert", "--config", str(E01), "--out", str(tmp_path / "a"),
                  "--checkpoint", "x.pt", "--checkpoint-sha256", "0" * 64])
    monkeypatch.setattr(realdata, "LOCAL_CONFIG", tmp_path / "missing.yaml")
    with pytest.raises(realdata.RealDataNotApproved):
        cli.main(["convert", "--config", str(E01), "--out", str(tmp_path / "b"), "--run-id", "e01-local-s0",
                  "--checkpoint", "x.pt", "--checkpoint-sha256", "0" * 64])
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_map_yaml_rows_match_kotlin_constants():
    # ClassMaps.kt 상수와 같은 값(Kotlin ClassMapTest 가 같은 사본을 따로 읽는다)
    src = Path("mobile/app/src/main/java/org/nova508/ondevice/model/ClassMaps.kt").read_text(encoding="utf-8")
    for version, (_, sha) in manifest.CLASS_MAPS.items():
        assert f'"{version}"' in src and f'"{sha}"' in src
    assert yaml.safe_load((manifest.CLASS_MAP_DIR / "e01-scratch-nc1-v1.yaml").read_text(encoding="utf-8"))


SIDECAR_COORDS_CASES = Path("mobile/app/src/test/resources/sidecar_coords_cases.json")


def test_sidecar_coords_cases_match_kotlin():
    """Kotlin SidecarReaderAlignmentTest 와 같은 사례 파일(검증 규칙): 두 언어가 같은 결과(값 또는 거부)를 낸다."""
    doc = json.loads(SIDECAR_COORDS_CASES.read_text(encoding="utf-8"))
    assert doc["schema"] == "c1116c-sidecar-coords-cases-v1" and len(doc["cases"]) >= 14
    for c in doc["cases"]:
        if c["expect"] is None:
            with pytest.raises(ValueError):
                manifest.output_coords(c["output"], c["sidecar_version"])
        else:
            assert manifest.output_coords(c["output"], c["sidecar_version"]) == c["expect"], c["id"]

"""연결 데모: 실제 변환·LiteRT 실행과 고정 합성 입력, 등록 맵을 한 묶음으로 검증한다."""

import json

import numpy as np
import pytest
from PIL import Image

from export import demo_bundle, manifest, nms, runners


@pytest.fixture(scope="module")
def bundle(net_guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("demo") / "bundle"
    demo_bundle.build(out)
    return out


def test_real_tflite_pair_can_produce_detections(bundle):
    root = bundle / "assets/demo"
    side = manifest.verify_sidecar(root / "models/tiny_demo_fp32.tflite",
                                   root / "models/tiny_demo_fp32.json")
    assert side["sidecar_version"] == 2
    assert side["model_io"]["version"] == "v0.1"
    assert side["class_map_version"] == "synth-cmap-0"
    assert side["classes"] == manifest.sidecar_classes("synth-cmap-0", 8)
    assert side["class_map_sha256"] == manifest.load_class_map("synth-cmap-0")["sha256"]
    assert "random-standin" in side["model_id"]
    assert "random-standin" in side["model_version"]
    assert side["input"]["frame"] == "exif_applied"
    assert side["output"]["box_units"] == "input_px"
    lite = runners.LiteRtRunner(root / "models/tiny_demo_fp32.tflite")
    assert lite.inp["shape"].tolist() == [1, 64, 96, 3]
    assert lite.outs[0]["shape"].tolist() == [1, 12, 126]
    outputs = []
    for p in sorted((root / "inputs/demo-fixed").glob("*.png")):
        with Image.open(p) as image:
            assert image.size == (96, 64) and image.mode == "RGB"
            assert not image.getexif()
            x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        raw = lite.run(x)[0]
        assert np.isfinite(raw).all()
        t = side["thresholds"]
        assert nms.postprocess_raw(raw, t["score"], t["iou"], t["max_det"], 96, 64, 96, 64)
        outputs.append(raw)
    assert len(outputs) == 3
    assert not np.array_equal(outputs[0], outputs[1])  # 실행 결과를 고정 검출 목록으로 대신하지 않음


def test_bundle_hashes_and_execution_proof(bundle):
    doc = demo_bundle.verify(bundle)
    assert doc["data_origin"] == "synthetic"
    assert doc["model_kind"] == "random-standin"
    assert len(doc["files"]) == 5
    manifest.check_no_abs_paths(doc)
    proof = json.loads((bundle / "proof/litert_outputs.json").read_text())
    assert proof["artifact_sha256"] == doc["artifact_sha256"]
    assert len(proof["frames"]) == 3
    assert all(len(f["raw"]) == 12 * 126 and f["detections"] for f in proof["frames"])
    lite = runners.LiteRtRunner(bundle / "assets/demo/models/tiny_demo_fp32.tflite")
    for frame in proof["frames"]:
        with Image.open(bundle / "assets/demo/inputs/demo-fixed" / frame["file"]) as image:
            pixels = np.asarray(image, dtype=np.int32)
        luma = (299 * pixels[..., 0] + 587 * pixels[..., 1] + 114 * pixels[..., 2]) // 1000
        assert frame["luma"] == luma.reshape(-1).tolist()
        raw = lite.run(pixels.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)[0]
        np.testing.assert_array_equal(frame["raw"], raw.reshape(-1))


def test_fixed_input_bytes_reproduce(bundle, tmp_path):
    demo_bundle.write_inputs(tmp_path)
    for p in tmp_path.glob("*.png"):
        assert p.read_bytes() == (bundle / "assets/demo/inputs/demo-fixed" / p.name).read_bytes()


def test_refuses_nonempty_output(bundle):
    before = (bundle / "assets/demo/bundle.json").read_bytes()
    with pytest.raises(FileExistsError):
        demo_bundle.build(bundle)
    assert (bundle / "assets/demo/bundle.json").read_bytes() == before


def test_modified_asset_is_rejected(bundle, tmp_path):
    import shutil

    copy = tmp_path / "tampered"
    shutil.copytree(bundle, copy)
    with (copy / "assets/demo/inputs/demo-fixed/01-grid.png").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash|size"):
        demo_bundle.verify(copy)


def test_self_consistent_asset_change_does_not_redefine_fixed_bundle(bundle, tmp_path):
    import shutil

    copy = tmp_path / "changed"
    shutil.copytree(bundle, copy)
    root = copy / "assets/demo"
    changed = root / "inputs/demo-fixed/01-grid.png"
    changed.write_bytes(changed.read_bytes() + b"changed")
    doc = json.loads((root / "bundle.json").read_text())
    doc["files"][2].update(bytes=changed.stat().st_size, sha256=manifest.sha256_file(changed))
    manifest.write_json(root / "bundle.json", doc)
    with pytest.raises(ValueError, match="pinned"):
        demo_bundle.verify(copy)

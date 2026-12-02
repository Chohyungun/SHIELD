from pathlib import Path

import numpy as np
import pytest

from export import manifest
from export.demo_interim import load_model, published_model, reference_doc
from export.e01_common import sha256_file


@pytest.mark.parametrize(("arch", "size"), [("yolo11s", 960), ("yolo11s", 1280), ("yolo11m", 960)])
def test_published_training_size(arch, size):
    name, sha = "demo_last_raw.pt", "a" * 64
    item = {"path": name, "sha256": sha, "arch_yaml": arch + ".yaml", "input_wh": [size, size],
            "nc": 2, "aihub_ids_in_output_order": [302, 303]}
    report = {"selected_checkpoint": name, "checkpoint": item, "checkpoints": {"raw": item},
              "arch": arch, "input_wh": [size, size], "precision": "amp_bf16"}
    for precision, arg in (("fp32", "fp32"), ("bf16", "amp_bf16"), ("fp16", "amp_fp16"),
                           ("amp_bf16", "bf16"), ("amp_fp16", "fp16")):
        assert published_model({**report, "precision": precision}, name, sha) == (arch, size)
        assert published_model({**report, "precision": precision, "precision_arg": arg}, name, sha) == (arch, size)
    for arg in ("int8", "amp_fp16", None):
        with pytest.raises(ValueError, match="precision_arg"):
            published_model({**report, "precision_arg": arg}, name, sha)
    with pytest.raises(ValueError, match="disagree"):
        published_model({**report, "input_wh": [640, 640]}, name, sha)
    with pytest.raises(ValueError, match="selected checkpoint"):
        published_model(report, name, "b" * 64)


def test_export_uses_the_sealed_e02_rows_without_changing_e01():
    version = manifest.E02_PHONE_CLASS_MAP
    assert manifest.load_class_map(version)["sha256"] == (
        "8705d93abbe211a0ffb2e3d08b7b5bfbd4ec7f3e5d592397e5fa2f56461e9376"
    )
    assert manifest.sidecar_classes(version, 2) == [
        {"index": 0, "category_id": 302, "name_en": "scratch"},
        {"index": 1, "category_id": 303, "name_en": "flaking"},
    ]
    assert manifest.sidecar_classes("e01-scratch-nc1-v1", 1) == [
        {"index": 0, "category_id": 302, "name_en": "scratch"},
    ]


def test_reference_uses_original_frame_coordinates_and_keeps_second_class():
    raw = np.zeros((1, 6, 84), dtype=np.float32)
    raw[0, :, 0] = (.5, .5, .25, .25, .1, .9)

    class Runner:
        def run(self, _):
            return [raw]

    sample = ("synth", {"sha256": "a" * 64, "width": 64, "height": 64}, None)
    side = {"artifact_sha256": "b" * 64, "thresholds": {"score": .25, "iou": .7, "max_det": 300}}
    result = reference_doc(Runner(), [sample], side, {"hw": (64, 64), "nc": 2}, real=False)
    assert result["images"]["synth"]["dets"][0] == pytest.approx([24, 24, 16, 16, .9, 1])


@pytest.mark.resource_heavy
def test_yolo11s_checkpoint_uses_explicit_hash_and_tensor_mapping(tmp_path: Path):
    import torch

    model, _ = load_model("yolo11s", 2, None, None)
    target = tmp_path / "test.pt"
    torch.save(model.state_dict(), target)
    checkpoint_sha = sha256_file(target)
    _, source = load_model("yolo11s", 2, target, checkpoint_sha)
    assert source["state_sha256"] == checkpoint_sha
    assert source["kind"] == "trained"
    with pytest.raises(ValueError, match="file SHA-256"):
        load_model("yolo11s", 2, target, "a" * 64)

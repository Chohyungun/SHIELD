from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from server.report.gradcam import Cam, GradCam
from server.tools import gradcam_test_eval as gct


def test_pointing_ties_energy_and_inclusive_boundary():
    heatmap = np.array([[0, 8, 0, 0], [0, 0, 8, 0], [0, 0, 0, 4]])
    assert gct.measure_heatmap(heatmap, [1, 0, 2, 1], 4, 3) == (
        "ok", True, 0.8, 1 / 12)
    assert gct.measure_heatmap(heatmap, [2, 1, 3, 2], 4, 3) == (
        "ok", False, 0.6, 1 / 12)
    assert gct.measure_heatmap(heatmap, [0.2, 0, 1.5, 1], 4, 3) == (
        "ok", True, 0.4, 1.3 / 12)


def test_zero_and_failure_remain_in_the_tp_denominator():
    gt = [0, 0, 1, 1]
    cases = (np.zeros((2, 2)), None, np.array([[1, 0], [0, 0]]))
    rows = []
    for heatmap in cases:
        status, hit, energy, area = gct.measure_heatmap(heatmap, gt, 2, 2)
        rows.append({"status": status, "hit": hit, "box_energy_ratio": energy,
                     "box_area_ratio": area})
    result = gct.summarize(rows)
    assert result == {
        "tp": 3, "hits": 1, "pointing": 1 / 3, "zero_heatmaps": 1, "failed_heatmaps": 1,
        "energy": 1 / 3, "area": 1 / 4, "energy_gt_area_fraction": 1 / 3,
    }


def test_cuda_uses_the_same_cam_compute_path(monkeypatch):
    cam = GradCam(Path("unused"), "cuda")
    monkeypatch.setattr(cam, "_compute", lambda path, boxes, backend: (path, boxes, backend))
    targets = [{"class": 302}]
    assert cam.compute("image", targets) == ("image", targets, "cuda")


def test_first_50_six_failures_abort_without_scores(monkeypatch, capsys):
    import io

    from PIL import Image

    item = SimpleNamespace(image_key="synthetic", rel_path="unused", width=2, height=2)
    box = np.array([0, 0, 1, 1])
    prediction = SimpleNamespace(boxes_xyxy=np.tile(box, (51, 1)), det_index=np.zeros(51))
    image = io.BytesIO()
    Image.new("L", (2, 2), 10).save(image, format="PNG")
    maps = ([Cam(reason="unmatched_detection")] * 3 + [Cam(reason="nonfinite_heatmap")] * 3
            + [Cam(png=image.getvalue())] * 45)
    cam = SimpleNamespace(compute=lambda *_: maps)
    samples = gct._image_samples(cam, Path("."), item, prediction, [(i, box) for i in range(51)])
    monkeypatch.setattr(gct, "measure_heatmap", lambda *_: pytest.fail("metrics ran during probe"))
    with pytest.raises(RuntimeError, match="GCT_PLUMBING_ABORT g"):
        gct._check_plumbing("g", samples)
    assert next(samples).status == "ok"
    assert capsys.readouterr().out == (
        "GCT_PLUMBING_ABORT g failed=6 zero=0 "
        "reasons=Counter({'unmatched_detection': 3, 'nonfinite_heatmap': 3})\n")


def test_tp_pairs_use_test_matcher_and_fail_on_count_mismatch():
    from training.scoring import greedy_match, iou_matrix

    item = SimpleNamespace(image_key="synthetic",
                           boxes=((0, 0, 0, 4, 4), (1, 0, 0, 4, 4), (0, 5, 5, 4, 4)))
    prediction = SimpleNamespace(
        boxes_xyxy=np.array([[0, 0, 4, 4], [0, 0, 4, 4], [0, 0, 4, 4], [5, 5, 9, 9]]),
        scores=np.array([0.25, 0.25, 0.9, 0.24]),
        det_index=np.array([0, 0, 1, 0]),
    )
    gt = np.array([[0, 0, 4, 4], [0, 0, 4, 4], [5, 5, 9, 9]])
    expected = greedy_match(iou_matrix(prediction.boxes_xyxy[:3], gt), prediction.scores[:3],
                            prediction.det_index[:3, None] == np.array([0, 1, 0]), 0.5)
    pairs = gct.tp_matches(item, prediction, 0.25, 0.5)
    assert [(idx, box.tolist()) for idx, box in pairs] == [
        (idx, gt[match].tolist()) for idx, match in enumerate(expected) if match >= 0]
    stub = SimpleNamespace(OPERATING={"conf": 0.25, "match_iou": 0.5},
                           box_level=lambda *_: {"tp": 2})
    with pytest.raises(RuntimeError, match="GCT_TP_MISMATCH g"):
        gct._prediction_matches(stub, [item], {"synthetic": prediction}, "g", expected_tp=3)


def test_plan_checks_the_digest_and_requires_explicit_model_pins(tmp_path):
    import hashlib
    import json

    path = tmp_path / "plan.json"
    plan = {
        "test_commit": "a" * 40,
        "test_manifest_sha256": "b" * 64,
        "minimum_pointing": 0.5,
        "models": {"synthetic": {"expected_tp": 2, "checkpoint_sha256": "c" * 64}},
    }
    path.write_text(json.dumps(plan))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert gct.read_plan(path, digest).models["synthetic"].expected_tp == 2
    with pytest.raises(PermissionError, match="SHA-256"):
        gct.read_plan(path, "d" * 64)
    del plan["models"]["synthetic"]["checkpoint_sha256"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="model plan"):
        gct.read_plan(path, hashlib.sha256(path.read_bytes()).hexdigest())

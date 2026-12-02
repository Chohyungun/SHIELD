from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import e02v2_eval, e02v2_noise
from training.checkpoint import model_state_sha256
from training.config import EvalCfg, load_config
from training.data import Item
from training.e02v2_arrivals import SILOS
from training.e02v2_benchmark import approved_candidates
from training.e02v2_cache import V2DetectionDataset
from training.e02v2_eval import (
    MACRO_F1_POINT,
    MACRO_F1_RULE,
    check_phone_gate,
    choose_candidate,
    choose_view,
    merge_tiles,
    participation,
    predict_protocol,
    score_once,
    score_raw_personalization,
    shapley,
    shapley_utility,
    size_recall,
    tile_views,
)
from training.evaluate import Detections, DuplicateFinalEval, read_access_log, read_ledger
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.postprocess import PostCfg
from training.preprocess import apply_letterbox, letterbox_params
from training.seed import derive_seed


def _pred(boxes, scores, classes):
    return Detections(np.array(boxes, float), np.array(scores, float), np.array(classes, np.int64))


def test_size_bins_use_640_scaling_and_one_match_per_prediction():
    item = Item(
        "test",
        "a.png",
        1280,
        640,
        "s1",
        "test",
        "g",
        False,
        ((0, 30, 30, 60, 60), (0, 200, 200, 64, 64), (1, 500, 500, 192, 192 / 2)),
    )
    matches = _pred(
        [[30, 30, 90, 90], [30, 30, 90, 90], [200, 200, 264, 264]], [0.8, 0.6, 0.5], [0, 0, 1]
    )
    v = size_recall([item], {item.image_key: matches})
    assert v["all"]["small"] == {"gt": 1, "tp": 1, "fn": 0, "limited": True, "recall": 1.0}
    assert v["all"]["medium"]["gt"] == 2 and v["all"]["medium"]["tp"] == 0
    assert v["all"]["large"]["recall"] is None


def test_pilot_and_rehearsal_report_matching_diagnostics(monkeypatch):
    cfg = load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])
    item = Item("x", "x.jpg", 640, 640, "s1", "val", "g", False, ((0, 10, 10, 10, 10),))
    prediction = {
        "x": _pred([[10, 10, 20, 20], [10, 10, 20, 20]], [0.8, 0.6], [0, 0]),
    }

    def predict(_model, items, *args, **kwargs):
        assert [it.split for it in items] == ["val"]
        return prediction, prediction

    monkeypatch.setattr(e02v2_eval, "predict_protocol", predict)
    cases = {f"aihub-{s}": (Path("."), [item]) for s in SILOS}
    pilot = e02v2_eval.score_validation(None, cfg, cases, "cpu", None, policies=("whole",))
    # Sealed validation JSON from 1f4d5ff, before the opt-in rule.
    assert sha256_bytes(pretty_json_bytes(pilot)) == (
        "d846752f963706e2828304af7f19a32a83148749ca626add6e588dfeb9d6ddfa"
    )
    assert pilot["whole"]["selection_metrics"] == {
        "map50": None,
        "defect_photo_match": 3,
        "defect_photos": 3,
        "defect_photo_match_rate": 1.0,
    }
    rehearsal = e02v2_eval.score_test_cases(
        None, cfg, cases, "cpu", policy="whole", noise=None, split="val"
    )
    for name in cases:
        for mode in ("clean", "noisy"):
            diagnostics = pilot["whole"]["cohorts"][name][mode]
            assert diagnostics["precision_per_class"] == [0.5, None]
            assert diagnostics["photo"]["action_match_rate"] == 1.0
            assert all(rehearsal[name][mode][k] == v for k, v in diagnostics.items())
            assert ("precision/scratch", 0.5) in list(e02v2_eval.diagnostic_rows(diagnostics))
    with pytest.raises(ValueError, match="cohort"):
        e02v2_eval.score_test_cases(
            None,
            cfg,
            cases | {"r0": cases["aihub-s1"]},
            "cpu",
            policy="whole",
            noise=None,
            split="val",
        )


def test_tile_coverage_and_classwise_dedup():
    image = np.zeros((32, 72, 3), dtype=np.uint8)
    assert [(x, y, im.shape) for im, x, y in tile_views(image, (32, 32))] == [
        (0, 0, (32, 32, 3)),
        (24, 0, (32, 32, 3)),
        (40, 0, (32, 32, 3)),
    ]
    a = _pred([[27, 2, 31, 8], [27, 2, 31, 8]], [0.8, 0.6], [0, 1])
    b = _pred([[27, 2, 31, 8]], [0.9], [0])
    merged = merge_tiles([a, b], PostCfg("deploy", 0.25, 0.7, 8))
    np.testing.assert_array_equal(merged.det_index, [0, 1])
    np.testing.assert_allclose(merged.scores, [0.9, 0.6])


class _CaptureInputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frames = []

    def forward(self, inputs):
        self.frames.extend(inputs.mul(255).round().to(torch.uint8).cpu().numpy())
        return inputs.new_zeros((len(inputs), 6, 1))


@pytest.mark.parametrize("side", [960, 1280])
def test_eval_noise_matches_training_on_the_candidate_canvas(side, tmp_path, monkeypatch):
    frame = np.full((1080, 1920, 3), 128, np.uint8)
    item = Item("image", "synthetic", 1920, 1080, "s1", "val", "group", True, ())
    size = (side, side)
    lb = letterbox_params(item.width, item.height, *size)
    clean = apply_letterbox(frame, lb)
    cfg = load_config(
        [Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")],
        [f"model.imgsz=[{side},{side}]"],
    )
    sample_seed = derive_seed(derive_seed(cfg.seed, item.bucket, 0, item.image_key), "field-noise")
    monkeypatch.setattr(e02v2_eval, "decode_rgb", lambda *_: frame)
    monkeypatch.setattr(e02v2_eval, "derive_seed", lambda *_: sample_seed)
    monkeypatch.setattr(e02v2_noise, "plan_noise", lambda *a, **k: [("sensor_noise", 12.0)])
    monkeypatch.setattr(
        V2DetectionDataset,
        "__getitem__",
        lambda *_: {
            "img": torch.from_numpy(clean.transpose(2, 0, 1).copy()),
            "bboxes": torch.empty(0, 4),
            "cls": torch.empty(0, 1),
        },
    )
    profile = {"photometric": {"sensor_noise": [12.0, 12.0]}}
    dataset = e02v2_noise.FieldNoiseDataset(
        [item], cfg, SimpleNamespace(root=tmp_path), profile, {}
    )
    capture = _CaptureInputs()
    predict_protocol(
        capture,
        [item],
        tmp_path,
        size,
        EvalCfg(),
        torch.device("cpu"),
        1,
        policy="whole",
        noise=(profile, {}, 5),
    )
    expected = dataset[(0, 0, 0)]["img"].numpy()
    np.testing.assert_array_equal(capture.frames[0], expected)
    content = capture.frames[0][:, lb.pad_y : lb.pad_y + lb.new_h, lb.pad_x : lb.pad_x + lb.new_w]
    assert content.std() == pytest.approx(12.0, abs=0.05)


def test_tile_noise_runs_on_each_letterboxed_crop(tmp_path, monkeypatch):
    frame = np.full((15, 70, 3), 128, np.uint8)
    item = Item("wide", "synthetic", 70, 15, "s1", "val", "g", True, ())
    shapes = []

    def degrade(canvas, *_):
        shapes.append(canvas.shape)
        return canvas

    monkeypatch.setattr(e02v2_eval, "decode_rgb", lambda *_: frame)
    monkeypatch.setattr(e02v2_eval, "degrade_image", degrade)
    capture = _CaptureInputs()
    predict_protocol(
        capture,
        [item],
        tmp_path,
        (32, 32),
        EvalCfg(),
        torch.device("cpu"),
        2,
        policy="tiles",
        noise=({}, {}, 1),
    )
    assert shapes == [(32, 32, 3)] * 3
    assert len(capture.frames) == 3


def _phone(*times, tiles=1):
    return {
        arc: {"p50_ms": ms, "tile_count": tiles}
        for arc, ms in zip(("11s-960", "11m-960", "11m-1280"), times, strict=True)
    }


FAST = _phone(60.0, 90.0, 150.0)
ONE = {"p50_ms": 60.0, "tile_count": 1}


def _gate(**changes):
    rows = {
        arc: {
            "artifact_sha256": "a" * 64,
            "session_p50_ms": [ms + 2, ms - 1, ms],
            "p50_ms": ms,
            "tile_count": tiles,
        }
        for arc, ms, tiles in (("11s-960", 61.5, 6), ("11m-960", 95.0, 6), ("11m-1280", 180.0, 2))
    }
    return {
        "schema": "nova508.e02v2.phone-gate/v1",
        "limit_ms": 200,
        "delegate": "gpu",
        "precision": "fp16",
        "reference_image_size": [1080, 1920],
        "candidates": rows,
    } | changes


def test_phone_gate_recomputes_median_and_tile_count():
    assert check_phone_gate(_gate()) == {
        "11s-960": {"p50_ms": 61.5, "tile_count": 6},
        "11m-960": {"p50_ms": 95.0, "tile_count": 6},
        "11m-1280": {"p50_ms": 180.0, "tile_count": 2},
    }
    square = _gate(reference_image_size=[960, 960])
    for arc in square["candidates"]:
        square["candidates"][arc] = square["candidates"][arc] | {"tile_count": 1}
    assert {r["tile_count"] for r in check_phone_gate(square).values()} == {1}

    def row(arc, **changes):
        doc = _gate()
        doc["candidates"][arc] = doc["candidates"][arc] | changes
        return doc

    without = _gate()
    del without["candidates"]["11m-960"]
    refused = [
        _gate(schema="nova508.e02v2.phone-gate/v0"),
        _gate(limit_ms=250),
        _gate(delegate="cpu"),
        _gate(precision="int8"),
        _gate(reference_image_size=[1080]),
        _gate(reference_image_size=[1080.0, 1920]),
        without,
        row("11s-960", p50_ms=60.5),
        row("11s-960", tile_count=1),
        row("11m-1280", tile_count=True),
        row("11m-960", session_p50_ms=[95.0, 96.0]),
        row("11m-960", session_p50_ms=[95.0, float("inf"), 94.0]),
        row("11m-960", session_p50_ms=[95.0, 0.0, 94.0]),
        row("11m-1280", artifact_sha256="short"),
    ]
    for doc in refused:
        with pytest.raises(PermissionError, match="Phone measurement"):
            check_phone_gate(doc)


def test_640_phone_report_requires_exact_set_and_recomputes_eight_tiles():
    candidates = approved_candidates({"include_11s_640": True})
    gate = _gate()
    with pytest.raises(PermissionError, match="Phone measurement"):
        check_phone_gate(gate, candidates=candidates)
    gate["candidates"]["11s-640"] = {
        "artifact_sha256": "a" * 64,
        "session_p50_ms": [28.0, 24.0, 25.0],
        "p50_ms": 25.0,
        "tile_count": 8,
    }
    with pytest.raises(PermissionError, match="Phone measurement"):
        check_phone_gate(gate)
    phone = check_phone_gate(gate, candidates=candidates)
    assert tuple(phone) == ("11s-640", "11s-960", "11m-960", "11m-1280")
    assert tuple(row["tile_count"] for row in phone.values()) == (8, 6, 6, 2)
    val = {"whole": _candidate(0.7, 0.8, 800), "tiles": _candidate(0.9, 0.8, 800)}
    assert choose_view(val, phone["11s-640"]) == "tiles"
    assert choose_view(val, phone["11s-640"] | {"p50_ms": 25.01}) == "whole"
    gate["candidates"]["11s-640"]["tile_count"] = 6
    with pytest.raises(PermissionError, match="another median or tile count"):
        check_phone_gate(gate, candidates=candidates)


@pytest.mark.parametrize("row", [None, [], "bad", 1])
def test_phone_gate_refuses_a_candidate_that_is_not_an_object(row):
    doc = _gate()
    doc["candidates"]["11s-960"] = row
    with pytest.raises(PermissionError, match="must be an object"):
        check_phone_gate(doc)


def test_phone_limit_restricts_candidates_and_falls_back_to_the_fastest():
    clock = {"seed0_finish": "2026-12-04T11:59:59+09:00", "fp_per_normal": 0.10}
    rows = {
        "11s-960": clock | {"small_recall": 0.70, "noise_recall": 0.80},
        "11m-960": clock | {"small_recall": 0.74, "noise_recall": 0.80},
        "11m-1280": clock | {"small_recall": 0.90, "noise_recall": 0.90},
    }
    within = choose_candidate(rows, FAST)
    assert (within["candidate"], within["phone_condition"]) == ("11m-1280", "met")
    assert within["phone_p50_ms"] == {"11s-960": 60.0, "11m-960": 90.0, "11m-1280": 150.0}
    assert within["phone_limit_ms"] == 200
    assert choose_candidate(rows, _phone(60.0, 90.0, 200.0))["candidate"] == "11m-1280"
    slow_best = choose_candidate(rows, _phone(60.0, 90.0, 200.5))
    assert (slow_best["candidate"], slow_best["phone_condition"]) == ("11m-960", "met")
    none = choose_candidate(rows, _phone(320.0, 260.0, 410.0))
    assert (none["candidate"], none["phone_condition"]) == ("11m-960", "unmet")
    assert choose_candidate(rows, _phone(300.0, 300.0, 300.0))["candidate"] == "11s-960"
    rows["11m-960"] = rows["11m-960"] | {"fp_per_normal": 0.2}
    late = choose_candidate(rows, _phone(320.0, 260.0, 410.0))
    assert (late["candidate"], late["phone_condition"]) == ("11s-960", "unmet")


def test_tiles_need_the_phone_time_of_every_tile_within_the_limit():
    whole = {"small_recall": 0.70, "noise_recall": 0.80, "fp_per_normal": 0.10}
    val = {"whole": whole, "tiles": whole | {"small_recall": 0.76}}
    assert e02v2_eval.view_by_validation(val) == "tiles"
    assert choose_view(val, {"p50_ms": 100.0, "tile_count": 2}) == "tiles"
    assert choose_view(val, {"p50_ms": 100.5, "tile_count": 2}) == "whole"
    assert choose_view(val, {"p50_ms": 60.0, "tile_count": 6}) == "whole"
    only_tiles = {"whole": whole | {"fp_per_normal": 0.11}, "tiles": val["tiles"]}
    assert choose_view(only_tiles, ONE) == "tiles"
    with pytest.raises(ValueError, match="Tiles exceed the phone limit"):
        choose_view(only_tiles, {"p50_ms": 60.0, "tile_count": 6})


def test_candidate_validation_constraints_and_sub_one_point_tie():
    clock = {"seed0_finish": "2026-12-04T11:59:59+09:00", "fp_per_normal": 0.10}
    s = clock | {"small_recall": 0.70, "noise_recall": 0.80}
    m = clock | {"small_recall": 0.718, "noise_recall": 0.80}
    large = clock | {"small_recall": 0.99, "noise_recall": 0.88, "fp_per_normal": 0.11}
    rows = {"11s-960": s, "11m-960": m, "11m-1280": large}
    assert choose_candidate(rows, FAST)["candidate"] == "11s-960"
    assert choose_candidate(rows, FAST)["phone_condition"] == "met"
    rows["11m-960"] = m | {"small_recall": 0.72}
    assert choose_candidate(rows, FAST)["candidate"] == "11m-960"
    rows["11m-960"]["seed0_finish"] = "2026-12-04T12:00:00+09:00"
    assert choose_candidate(rows, FAST)["candidate"] == "11s-960"
    assert choose_view({"whole": s, "tiles": large}, ONE) == "whole"
    with pytest.raises(ValueError, match="No candidate"):
        choose_candidate({"11s-960": s | {"fp_per_normal": None}}, FAST)
    with pytest.raises(TypeError):
        choose_candidate(rows)


def test_view_selection_uses_both_recalls_and_ties_prefer_whole():
    whole = {"small_recall": 0.70, "noise_recall": 0.80, "fp_per_normal": 0.10}
    tiles = whole | {"small_recall": 0.90, "noise_recall": 0.58}
    assert choose_view({"whole": whole, "tiles": tiles}, ONE) == "whole"
    assert choose_view({"whole": whole, "tiles": whole | {"small_recall": 0.718}}, ONE) == "whole"
    assert choose_view({"whole": whole, "tiles": whole | {"small_recall": 0.72}}, ONE) == "tiles"
    assert choose_view({"whole": whole, "tiles": whole | {"noise_recall": None}}, ONE) == "whole"
    with pytest.raises(ValueError, match="Neither inference method"):
        choose_view(
            {"whole": whole | {"fp_per_normal": 0.11}, "tiles": tiles | {"fp_per_normal": None}},
            ONE,
        )


def test_pilot_pools_two_category_ap_and_defect_photo_counts_without_new_inference(monkeypatch):
    cfg = load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])
    scratch = Item("x", "x.jpg", 640, 640, "s1", "val", "g1", False, ((0, 10, 10, 10, 10),))
    flaking = replace(scratch, image_key="y", group_id="g2", boxes=((1, 10, 10, 10, 10),))
    normal = replace(scratch, image_key="z", group_id="g3", boxes=(), is_normal=True)
    passes = []

    def predict(_model, items, *args, **kwargs):
        passes.append((kwargs["policy"], [it.image_key for it in items], "noise" in kwargs))
        predictions = {
            it.image_key: _pred([[10, 10, 20, 20]], [0.8], [0])
            if it.image_key == "x"
            else Detections.empty()
            for it in items
        }
        return predictions, predictions

    monkeypatch.setattr(e02v2_eval, "predict_protocol", predict)
    cases = {"s1": (Path("."), [scratch, normal]), "s2": (Path("."), [flaking])}
    pilot = e02v2_eval.score_validation(None, cfg, cases, "cpu", None)
    assert len(passes) == 8
    for row in pilot.values():
        assert row["selection_metrics"] == {
            "map50": pytest.approx(0.5),
            "defect_photo_match": 1,
            "defect_photos": 2,
            "defect_photo_match_rate": 0.5,
        }
        assert row["cohorts"]["s1"]["clean"]["photo"]["action_match_rate"] == 1.0


def _candidate(recall, ap, diagnosis, *, fp=0.1, finish="2026-12-04T11:59:59+09:00"):
    matched = round(recall * 1000)
    counts = {"tp": matched, "fp": 1000 - matched, "fn": 1000 - matched}
    return {
        "small_recall": recall,
        "noise_recall": recall,
        "fp_per_normal": fp,
        "seed0_finish": finish,
        "selection_metrics": {
            "map50": ap,
            "defect_photo_match": diagnosis,
            "defect_photos": 1000,
            MACRO_F1_RULE: {
                "operating_point": MACRO_F1_POINT,
                "by_category": {"scratch": counts, "flaking": dict(counts)},
            },
        },
    }


@pytest.mark.parametrize("rule", e02v2_eval.SELECTION_RULES)
def test_640_precedes_960_within_strict_tie_band(rule):
    candidates = approved_candidates({"include_11s_640": True})
    phone = FAST | {"11s-640": {"p50_ms": 25.0, "tile_count": 8}}
    rows = {
        "11s-640": _candidate(0.7, 0.7, 700),
        "11s-960": _candidate(0.709, 0.709, 709),
    }
    assert choose_candidate(rows, phone, selection_rule=rule)["candidate"] == "11s-960"
    assert (
        choose_candidate(rows, phone, selection_rule=rule, candidates=candidates)["candidate"]
        == "11s-640"
    )
    rows["11s-960"] = _candidate(0.71, 0.71, 710)
    assert (
        choose_candidate(rows, phone, selection_rule=rule, candidates=candidates)["candidate"]
        == "11s-960"
    )


def test_opt_in_rules_can_reverse_candidate_and_view_rankings():
    rows = dict(
        zip(
            e02v2_eval.MODEL_ORDER,
            (_candidate(0.90, 0.60, 600), _candidate(0.70, 0.90, 800), _candidate(0.55, 0.71, 990)),
            strict=True,
        )
    )
    assert choose_candidate(rows, FAST)["candidate"] == "11s-960"
    mean = choose_candidate(rows, FAST, selection_rule="four_metric_mean")
    assert mean["candidate"] == "11m-960" and mean["scores"]["11m-960"] == pytest.approx(0.775)
    first = choose_candidate(rows, FAST, selection_rule="diagnosis_first")
    assert first["candidate"] == "11m-1280" and first["scores"]["11m-1280"] == [0.99, 0.71, 0.55]
    val = {"whole": rows["11s-960"], "tiles": rows["11m-960"]}
    assert choose_view(val, ONE) == "whole"
    for rule in ("four_metric_mean", "diagnosis_first"):
        assert choose_view(val, ONE, selection_rule=rule) == "tiles"
        assert choose_view(val, {"p50_ms": 100.01, "tile_count": 2}, selection_rule=rule) == "whole"


def test_opt_in_tie_boundaries_use_component_maximum_and_whole_preference():
    whole = _candidate(0.7, 0.8, 800)
    near = _candidate(0.7, 0.8, 839)
    at_boundary = _candidate(0.7, 0.8, 840)
    assert (
        choose_view({"whole": whole, "tiles": near}, ONE, selection_rule="four_metric_mean")
        == "whole"
    )
    assert (
        choose_view({"whole": whole, "tiles": at_boundary}, ONE, selection_rule="four_metric_mean")
        == "tiles"
    )
    # Diagnosis is compared first. Only values below the strict 1pp distance proceed to AP.
    better_ap = _candidate(0.6, 0.85, 800)
    assert (
        choose_view(
            {"whole": better_ap, "tiles": _candidate(0.9, 0.7, 809)},
            ONE,
            selection_rule="diagnosis_first",
        )
        == "whole"
    )
    assert (
        choose_view(
            {"whole": better_ap, "tiles": _candidate(0.9, 0.7, 810)},
            ONE,
            selection_rule="diagnosis_first",
        )
        == "tiles"
    )
    # The smaller candidate is 1.8pp below the highest diagnosis score, though each adjacent gap is 0.9pp.
    rows = {
        "11s-960": _candidate(0.7, 0.95, 800),
        "11m-960": _candidate(0.7, 0.90, 809),
        "11m-1280": _candidate(0.7, 0.89, 818),
    }
    assert choose_candidate(rows, FAST, selection_rule="diagnosis_first")["candidate"] == "11m-960"


def test_macro_f1_counts_clean_duplicate_and_wrong_class_false_positives(monkeypatch):
    cfg = load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])
    scratch = Item("x", "x.jpg", 640, 640, "s1", "val", "g1", False, ((0, 10, 10, 10, 10),))
    flaking = replace(scratch, image_key="y", group_id="g2", boxes=((1, 10, 10, 10, 10),))
    calls = []

    def predict(_, items, *a, **kw):
        calls.append(kw.get("noise"))
        predictions = {it.image_key: Detections.empty() for it in items}
        if "x" in predictions and "noise" not in kw:
            predictions["x"] = _pred(
                [[10, 10, 20, 20], [9, 9, 22, 22], [10, 10, 20, 20]], [0.9, 0.6, 0.25], [0, 0, 1]
            )
        return predictions, predictions

    monkeypatch.setattr(e02v2_eval, "predict_protocol", predict)
    cases = {"s1": (Path("."), [scratch]), "s2": (Path("."), [flaking])}
    base = e02v2_eval.score_validation(None, cfg, cases, "cpu", None, policies=("whole",))
    out = e02v2_eval.score_validation(
        None, cfg, cases, "cpu", None, policies=("whole",), selection_rule=MACRO_F1_RULE
    )
    panel = out["whole"]["selection_metrics"].pop(MACRO_F1_RULE)
    assert out == base and len(calls) == 8
    assert panel["operating_point"] == MACRO_F1_POINT
    assert panel["by_category"]["scratch"] == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
        "precision": 0.5,
        "recall": 1.0,
        "f1": 2 / 3,
    }
    assert panel["by_category"]["flaking"] == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert panel["macro_f1"] == 1 / 3 and panel["overall"]["f1"] == 0.4
    changed = cfg.eval.model_copy(update={"nms_iou": 0.6})
    with pytest.raises(ValueError, match="Macro F1 requires"):
        e02v2_eval.score_validation(
            None,
            cfg.model_copy(update={"eval": changed}),
            cases,
            "cpu",
            None,
            selection_rule=MACRO_F1_RULE,
        )


def test_macro_f1_defers_without_both_ground_truth_denominators_and_keeps_gates():
    only = _candidate(0.8, 0.8, 800)
    aside = _candidate(0.9, 0.9, 900, fp=0.1001)
    assert (
        choose_candidate({"11s-960": only, "11m-960": aside}, FAST, selection_rule=MACRO_F1_RULE)[
            "candidate"
        ]
        == "11s-960"
    )
    assert (
        choose_view(
            {"whole": only, "tiles": _candidate(0.9, 0.9, 900)},
            {"p50_ms": 100.01, "tile_count": 2},
            selection_rule=MACRO_F1_RULE,
        )
        == "whole"
    )
    panel = only["selection_metrics"][MACRO_F1_RULE]
    for row in ({"tp": 0, "fp": 6, "fn": 0}, {"tp": True, "fp": 0, "fn": 1}):
        panel["by_category"]["flaking"] = row
        with pytest.raises(ValueError, match="No candidate"):
            choose_candidate({"11s-960": only}, FAST, selection_rule=MACRO_F1_RULE)
    panel["by_category"]["flaking"] = {"tp": 0, "fp": 6, "fn": 1}
    result = choose_candidate({"11s-960": only}, FAST, selection_rule=MACRO_F1_RULE)
    assert result["scores"] == {"11s-960": 0.4}


@pytest.mark.parametrize("rule", ["four_metric_mean", "diagnosis_first"])
def test_opt_in_needs_finite_scores_and_passes_phone_schedule_and_false_positive_gates(rule):
    rows = {
        "11s-960": _candidate(0.64, 0.70, 700),
        "11m-960": _candidate(0.90, 0.95, 950, fp=0.1001),
        "11m-1280": _candidate(0.90, 0.99, 999, finish="2026-12-04T12:00:00+09:00"),
    }
    assert choose_candidate(rows, FAST, selection_rule=rule)["candidate"] == "11s-960"
    rows["11m-960"] = _candidate(0.65, 0.71, 710)
    selected = choose_candidate(rows, _phone(280.0, 350.0, 400.0), selection_rule=rule)
    assert (selected["candidate"], selected["phone_condition"]) == ("11s-960", "unmet")
    for patch in ({"map50": float("nan")}, {"defect_photos": 0}, {"defect_photo_match": 1001}):
        row = rows["11s-960"]
        row = row | {"selection_metrics": row["selection_metrics"] | patch}
        with pytest.raises(ValueError, match="No candidate"):
            choose_candidate({"11s-960": row}, FAST, selection_rule=rule)


def test_failed_or_completed_model_cannot_open_tests_again(tmp_path):
    ledger, output, ckpt = tmp_path / "ledger.jsonl", tmp_path / "eval", tmp_path / "model.pt"
    ckpt.write_bytes(b"synthetic")
    identities = {"campaign": "e02v2-synthetic", "assets": {}, "holdout": False}

    def approve(state, *names):
        descriptor = {
            "checkpoint_sha256": sha256_file(ckpt),
            "model_state_sha256": model_state_sha256(state),
        }
        return {"identities": identities, "models": {n: descriptor for n in names}}

    good, bad = {"bias": torch.tensor(1.0)}, {"bias": torch.tensor(2.0)}
    first, alias, failed = "e02v2-first", "e02v2-alias", "e02v2-failed"

    def score(state):
        assert read_access_log(ledger)[-1]["event"] == "claim"
        return {"score": float(state["bias"])}

    permit = approve(good, first, alias)
    with pytest.raises(PermissionError, match="approval"):
        score_once(
            ledger, output, permit, first, ckpt, good, identities | {"holdout": True}, pytest.fail
        )
    score_once(ledger, output, permit, first, ckpt, good, identities, score)
    with pytest.raises(DuplicateFinalEval):
        score_once(ledger, output, permit, alias, ckpt, good, identities, pytest.fail)

    def interrupted(_state):
        raise RuntimeError("lost runtime")

    with pytest.raises(RuntimeError, match="lost runtime"):
        score_once(ledger, output, approve(bad, failed), failed, ckpt, bad, identities, interrupted)
    with pytest.raises(DuplicateFinalEval):
        score_once(ledger, output, approve(bad, failed), failed, ckpt, bad, identities, pytest.fail)
    assert [r["event"] for r in read_access_log(ledger)] == ["claim", "complete", "claim"]


def test_interrupted_score_can_reopen_once_with_exact_approved_claim(tmp_path):
    ledger, ckpt = tmp_path / "ledger.jsonl", tmp_path / "registered.pt"
    ckpt.write_bytes(b"synthetic")
    state = {"w": torch.tensor(0.7)}
    mid = "e02v2-interrupted"
    identities = {"holdout": False}
    pins = {
        "identities": identities,
        "models": {
            mid: {
                "checkpoint_sha256": sha256_file(ckpt),
                "model_state_sha256": model_state_sha256(state),
            }
        },
    }

    def fail(_state):
        raise RuntimeError("interrupted")

    args = (ledger, tmp_path / "scores", pins, mid, ckpt, state, identities)
    with pytest.raises(RuntimeError, match="interrupted"):
        score_once(*args, fail)
    _, claim = read_ledger(ledger)[-1]
    with pytest.raises(DuplicateFinalEval, match="resume is invalid"):
        score_once(*args, pytest.fail, resume_claim="0" * 64)
    with pytest.raises(RuntimeError, match="interrupted"):
        score_once(*args, fail, resume_claim=claim)
    _, latest = read_ledger(ledger)[-1]
    with pytest.raises(DuplicateFinalEval):
        score_once(*args, pytest.fail, resume_claim=latest)


def test_shapley_all_eight_utilities_and_benefit_deltas():
    marginal = {"s1": 0.2, "s2": 0.3, "s3": -0.1}
    u = {c: 0.2 + sum(marginal[s] for s in c) for n in range(4) for c in combinations(SILOS, n)}
    results = shapley(u)
    assert results["phi"] == pytest.approx(marginal)
    assert results["remove_one"] == pytest.approx(marginal)
    assert results["efficiency_error"] == pytest.approx(0)
    not_full = u.copy()
    not_full.pop(())
    with pytest.raises(ValueError, match="eight"):
        shapley(not_full)
    test = {
        f"aihub-{s}": {"clean": {"recall_per_class": [x, None]}}
        for s, x in zip(SILOS, (0.3, 0.4, 0.8), strict=True)
    }
    assert shapley_utility(test) == 0.5
    delta = participation(
        {"s1": {"map50": 0.7, "recall_macro": 0.8}},
        {"s1": {"map50": 0.6, "recall_macro": 0.6}},
    )
    assert delta["s1"]["global_minus_local"] == pytest.approx({"ap50": 0.1, "recall": 0.2})


def test_personalization_scores_all_three_raw_states_once():
    def checkpoint(value, arm, **provenance):
        raw = {"w": torch.tensor(value, dtype=torch.float64)}
        return {
            "round": 20,
            "model_state": raw,
            "model_state_sha256": model_state_sha256(raw),
            "ema_state": {"shadow": {"w": torch.tensor(0.01)}},
            "inputs": {"arm": arm, **provenance},
        }

    global_ck = checkpoint(0.60, "fedavg")
    local_ck = {"s1": checkpoint(0.55, "local-s1"), "s2": checkpoint(0.65, "local-s2")}
    personal_ck = {
        s: checkpoint(
            value, f"personalized-{s}", source_model_state_sha256=global_ck["model_state_sha256"]
        )
        for s, value in (("s1", 0.80), ("s2", 0.90))
    }
    seen = []

    def score(ck, state):
        assert ck["model_state"] is state
        value = state["w"].item()
        seen.append(value)
        return {silo: {"map50": value, "recall_macro": value} for silo in ("s1", "s2")}

    table = score_raw_personalization(global_ck, local_ck, personal_ck, score)
    assert table["label"] == "raw 기준" and table["weight_basis"] == "raw"
    assert seen == [0.60, 0.55, 0.80, 0.65, 0.90]
    assert table["per_silo"]["s1"]["personalized_minus_global"] == pytest.approx(
        {"ap50": 0.2, "recall": 0.2}
    )
    assert table["per_silo"]["s2"]["personalized_minus_local"] == pytest.approx(
        {"ap50": 0.25, "recall": 0.25}
    )
    corrupted = {
        "s1": personal_ck["s1"] | {"model_state_sha256": "invalid"},
        "s2": personal_ck["s2"],
    }
    with pytest.raises(ValueError, match="frozen raw state"):
        score_raw_personalization(global_ck, local_ck, corrupted, pytest.fail)
    with pytest.raises(ValueError, match="full FedAvg"):
        score_raw_personalization(
            checkpoint(0.6, "fedavg-s1-s2"), local_ck, personal_ck, pytest.fail
        )
    with pytest.raises(ValueError, match="corresponding Local"):
        score_raw_personalization(
            global_ck, local_ck | {"s1": local_ck["s2"]}, personal_ck, pytest.fail
        )
    wrong_parent = checkpoint(0.8, "personalized-s1", source_model_state_sha256="0" * 64)
    with pytest.raises(ValueError, match="source differs"):
        score_raw_personalization(
            global_ck, local_ck, personal_ck | {"s1": wrong_parent}, pytest.fail
        )

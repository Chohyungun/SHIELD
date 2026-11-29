import copy

import pytest

from mobile.tools.e01_phone_agreement import compare, correspond, iou, label_counts


def records():
    names = [f"image-{i}.png" for i in range(50)]
    images = [{"file": name, "sha256": f"{i:064x}", "bytes": 1} for i, name in enumerate(names)]
    inputs = {"schema": "nova508.e01.phone_inputs/v1", "kind": "real",
              "selection_sha256": "a" * 64, "images": images}
    phone = {"schema": "nova508.e01.phone_detections/v1", "kind": "real",
             "model_sha256": "b" * 64, "selection_sha256": "a" * 64,
             "frames": [{"i": i, "warmup": i < 10, "src": {"ref": name, "w": 100, "h": 100},
                         "n_det": 1, "dets": [[0, 0, 10, 10, .9, 0]]} for i, name in enumerate(names)]}
    reference = {"schema": "nova508.e01.phone_reference/v1", "frame": "exif_applied",
                 "model_sha256": "b" * 64, "selection_sha256": "a" * 64, "confidence": .25,
                 "images": {row["file"]: {"sha256": row["sha256"], "width": 100, "height": 100,
                                          "n_det": 1, "dets": [[0, 0, 10, 10, .8, 0]]} for row in images}}
    labels = {"schema": "nova508.e01.phone_labels/v1", "frame": "exif_applied",
              "selection_sha256": "a" * 64,
              "images": {row["file"]: {"sha256": row["sha256"], "width": 100, "height": 100,
                                       "boxes": [[0, 0, 10, 10, 0]]} for row in images}}
    return phone, inputs, reference, labels


def test_full_comparison_counts_scores_and_operating_point():
    result = compare(*records())
    assert result["totals_uncapped"] == {"images_included": 50, "phone_detections": 50,
                                         "reference_detections": 50, "matched": 50}
    assert result["score_delta"]["signed_mean"] == pytest.approx(.1)
    assert result["operating_point_uncapped"]["phone"] == {
        "tp": 50, "fp": 0, "fn": 0, "precision": 1, "recall": 1}
    assert result["map_computed"] is False


def test_log_cap_excluded_even_when_later_repeat_is_capped():
    phone, inputs, ref, labels = records()
    first = phone["frames"][0]
    later = copy.deepcopy(first)
    later.update(i=50, n_det=51, dets=[[0, 0, 10, 10, .8, 0]] * 50)
    phone["frames"].append(later)
    result = compare(phone, inputs, ref, labels)
    assert result["excluded_capped"] == ["image-0.png"]
    assert result["totals_uncapped"]["images_included"] == 49
    assert result["operating_point_uncapped"]["phone"]["tp"] == 49
    assert result["images"][0]["status"] == "excluded_log_cap"


def test_matching_is_one_to_one_and_iou_half_inclusive():
    a = [0, 0, 10, 10, .9, 0]
    b = [0, 0, 5, 10, .8, 0]
    assert iou(a, b) == .5
    pairs = correspond([a, a], [b])
    assert len(pairs) == 1 and pairs[0]["phone_index"] == 0
    assert label_counts([a, a], [b]) == {"tp": 1, "fp": 1, "fn": 0}


def test_missing_reference_is_reported_not_invented():
    phone, inputs, _, labels = records()
    result = compare(phone, inputs, labels=labels)
    assert result["reference_status"] == "없음"
    assert result["totals_uncapped"]["matched"] is None
    assert result["score_delta"]["n"] == 0
    assert "reference" not in result["operating_point_uncapped"]


@pytest.mark.parametrize("field", ["sha", "model", "selection", "dimensions", "frame"])
def test_reference_binding_refuses_mismatches(field):
    phone, inputs, ref, labels = records()
    if field == "sha":
        ref["images"]["image-0.png"]["sha256"] = "0" * 63 + "f"
    elif field == "dimensions":
        ref["images"]["image-0.png"]["width"] = 99
    elif field == "frame":
        ref["frame"] = "stored_pixels"
    else:
        ref[field + "_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        compare(phone, inputs, ref, labels)


def test_confidence_threshold_and_missing_images_are_explicit():
    phone, inputs, ref, labels = records()
    phone["frames"][0]["dets"] += [[20, 20, 5, 5, .249, 0], [30, 30, 5, 5, .25, 0]]
    phone["frames"][0]["n_det"] = 3
    phone["frames"].pop()
    result = compare(phone, inputs, ref, labels)
    assert result["status"] == "incomplete_phone_coverage" and result["missing_images"] == ["image-49.png"]
    assert result["operating_point_uncapped"]["phone"]["fp"] == 1

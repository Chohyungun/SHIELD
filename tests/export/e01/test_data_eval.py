import time

import numpy as np
import pytest

from export.e01_common import strict_json
from export.e01_data import check_isolation, prepare, verify_source_identity
from export.e01_evaluate import RUNNERS, checked_raw, evaluate, int8_decision, require_coverage


def test_selective_extraction_and_repeatable_selection(
        subset_factory, train_cfg, tmp_path, monkeypatch):
    import tarfile

    from training.data import data_inputs, load_index

    root, rows = subset_factory()
    excluded = next(r for r in rows if r["split"] == "val"
                    and r["image_sha256"] == rows[-2]["image_sha256"])
    forbidden = {r["tar_member"] for r in [*rows[-2:], excluded]}
    original_extract = tarfile.TarFile.extractfile

    def checked_extract(tf, member):
        assert member.name not in forbidden
        return original_extract(tf, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", checked_extract)
    a = prepare(root, tmp_path / "a", train_cfg, None, deadline=time.monotonic() + 30)
    b = prepare(root, tmp_path / "b", train_cfg, None, deadline=time.monotonic() + 30)
    assert a.summary == b.summary
    assert {k: len(v) for k, v in a.choices.items()} == {"calibration": 128, "compare": 8, "phone": 50}
    assert all(it.split == "train" for it in a.choices["calibration"])
    for r in [*rows[-2:], excluded]:
        assert not (a.index.root / r["tar_member"]).exists()
    private = strict_json(a.private_file.read_bytes())
    assert len(private["rows"]) == 188
    assert all(r["image_key"] not in str(a.summary) for r in rows)
    assert excluded["image_key"] not in {it.image_key for it in a.index.items}
    assert excluded["image_key"] not in {r["image_key"] for r in private["rows"]}
    assert a.summary["val_before_exclusion"] == 61
    assert a.summary["val"] == 60
    assert a.summary["val_exclusion"]["count"] == 1
    assert strict_json((a.index.root / "preparation.json").read_bytes()) == a.summary
    intersections = a.summary["cross_split_intersections"]
    assert intersections["before_exclusion"]["val/test"]["image_sha256"] == 1
    assert all(n == 0 for pair in intersections["after_exclusion"].values() for n in pair.values())
    verify_source_identity(a.identity, a.identity)
    assert a.identity == data_inputs(load_index(
        root, train_cfg.data.scheme, train_cfg.data.det_classes, train_cfg.data.train_exclude))
    with pytest.raises(ValueError, match="identity"):
        verify_source_identity(a.identity, {})


@pytest.mark.parametrize("count", [0, 2])
def test_wrong_exclusion_count_stops_before_extraction(subset_factory, train_cfg, tmp_path, count):
    def mutate(rows):
        vals = [r for r in rows if r["split"] == "val"]
        if count == 0:
            rows[-2]["image_sha256"] = rows[-1]["image_sha256"]
            # Keep test/holdout distinct; another scheme is not part of this test.
            rows.pop()
        else:
            vals[1]["image_sha256"] = rows[-2]["image_sha256"]

    root, _ = subset_factory(mutate)
    dst = tmp_path / "not-created"
    with pytest.raises(ValueError, match="val exclusion count"):
        prepare(root, dst, train_cfg, None, deadline=time.monotonic() + 30)
    assert not dst.exists()


def test_additional_common_holdout_match_counts_and_stops(subset_factory, train_cfg, tmp_path):
    def mutate(rows):
        rows[-1].update(scheme="common", image_sha256=rows[128]["image_sha256"])

    root, _ = subset_factory(mutate)
    with pytest.raises(ValueError, match="val exclusion count: 2"):
        prepare(root, tmp_path / "not-created", train_cfg, None, deadline=time.monotonic() + 30)
    assert not (tmp_path / "not-created").exists()


def test_one_common_holdout_match_excludes_like_test(subset_factory, train_cfg, tmp_path):
    def mutate(rows):
        rows[-2]["image_sha256"], rows[-1]["image_sha256"] = (
            rows[-1]["image_sha256"], rows[-2]["image_sha256"])
        rows[-1]["scheme"] = "common"

    root, rows = subset_factory(mutate)
    p = prepare(root, tmp_path / "prepared", train_cfg, None, deadline=time.monotonic() + 30)
    assert p.summary["val_exclusion"]["matches_by_split"] == {"test": 0, "holdout": 1}
    protected = {r["image_sha256"] for r in rows if r["split"] in {"test", "holdout"}}
    assert not protected & {r["image_sha256"] for r in strict_json(p.private_file.read_bytes())["rows"]}


@pytest.mark.parametrize("key", ["image_key", "image_sha256", "group_id"])
def test_train_val_leakage_still_stops(subset_factory, train_cfg, tmp_path, key):
    root, _ = subset_factory(lambda rows: rows[128].update({key: rows[0][key]}))
    with pytest.raises(ValueError, match="leakage|duplicate"):
        prepare(root, tmp_path / "not-created", train_cfg, None, deadline=time.monotonic() + 30)
    assert not (tmp_path / "not-created").exists()


@pytest.mark.parametrize("key", ["image_key", "group_id"])
def test_excluded_val_cannot_hide_identity_leakage(subset_factory, train_cfg, tmp_path, key):
    def mutate(rows):
        excluded = next(r for r in rows if r["split"] == "val"
                        and r["image_sha256"] == rows[-2]["image_sha256"])
        rows[-2][key] = excluded[key]

    root, _ = subset_factory(mutate)
    with pytest.raises(ValueError, match="leakage|duplicate"):
        prepare(root, tmp_path / "not-created", train_cfg, None, deadline=time.monotonic() + 30)
    assert not (tmp_path / "not-created").exists()


def test_same_split_bytes_kept_in_val_but_unique_in_choices(subset_factory, train_cfg, tmp_path):
    def mutate(rows):
        vals = [r for r in rows if r["split"] == "val" and r["bucket"] == "s3"]
        for r in vals[1:12]:
            r["image_sha256"] = vals[0]["image_sha256"]
        duplicate_test = dict(rows[-2], image_key="synthetic-test-copy",
                              tar_member="images/test-copy.png", category_ids="101")
        rows.append(duplicate_test)

    root, rows = subset_factory(mutate)
    # 60 retained rows but only 49 unique hashes: 50-phone selection must fail.
    with pytest.raises(ValueError, match="insufficient selection"):
        prepare(root, tmp_path / "too-few", train_cfg, None, deadline=time.monotonic() + 30)

    def one_pair(rows):
        rows[129]["image_sha256"] = rows[128]["image_sha256"]
        rows.append(dict(rows[-2], image_key="synthetic-test-copy",
                         tar_member="images/test-copy.png", category_ids="101"))

    root, rows = subset_factory(one_pair)
    p = prepare(root, tmp_path / "prepared", train_cfg, None, deadline=time.monotonic() + 30)
    assert len(p.val) == 60
    assert p.summary["same_split_duplicate_sha256_rows"]["val"] == 1
    assert p.summary["same_split_duplicate_sha256_rows"]["test"] == 1
    assert p.summary["val_exclusion"]["count"] == 1
    keys = {it.image_key for it in p.val}
    assert {rows[128]["image_key"], rows[129]["image_key"]} <= keys
    by_key = {r["image_key"]: r["image_sha256"] for r in rows}
    for choice in ("compare", "phone"):
        selected = p.choices[choice]
        assert len({by_key[it.image_key] for it in selected}) == len(selected)


@pytest.mark.parametrize("counts,valid", [((182, 192, 228), True), ((20, 21, 20), False)])
def test_approved_val_counts_with_synthetic_bytes(
        subset_factory, train_cfg, tmp_path, monkeypatch, counts, valid):
    from training import paths

    root, _ = subset_factory(val_counts=counts)
    monkeypatch.setattr(paths, "check_data_source", lambda *args: "approved")
    if not valid:
        with pytest.raises(ValueError, match="E01 val counts"):
            prepare(root, tmp_path / "out", train_cfg, None, deadline=time.monotonic() + 30)
        assert not (tmp_path / "out").exists()
        return
    p = prepare(root, tmp_path / "out", train_cfg, None, deadline=time.monotonic() + 30)
    assert p.summary["val"] == 601
    assert p.summary["val_by_silo"] == {"s1": 182, "s2": 191, "s3": 228}
    assert p.summary["val_note"] == "val 602장 중 test 와 바이트가 같은 1장 제외"


@pytest.mark.parametrize("key", ["image_key", "image_sha256", "group_id"])
def test_cross_split_leakage_before_extraction(subset_factory, train_cfg, tmp_path, key):
    root, _ = subset_factory(lambda rows: rows[-2].update({key: rows[0][key]}))
    dst = tmp_path / "not-created"
    with pytest.raises(ValueError, match="leakage|duplicate"):
        prepare(root, dst, train_cfg, None, deadline=time.monotonic() + 30)
    assert not dst.exists()


def test_missing_split(subset_factory):
    _, rows = subset_factory()
    rows[0]["split"] = ""
    with pytest.raises(ValueError):
        check_isolation(rows)


def test_common_holdout_in_other_scheme_still_checked(subset_factory, train_cfg, tmp_path):
    def mutate(rows):
        rows[-1].update(scheme="common", group_id=rows[0]["group_id"])

    root, _ = subset_factory(mutate)
    with pytest.raises(ValueError, match="leakage"):
        prepare(root, tmp_path / "out", train_cfg, None, deadline=time.monotonic() + 30)


@pytest.mark.parametrize("bad", [np.zeros((1, 5, 22)), np.full((1, 5, 21), np.nan)])
def test_shape_and_finite_before_record_only(bad):
    with pytest.raises(ValueError):
        checked_raw(bad, (32, 32))


def test_missing_val_prediction():
    from types import SimpleNamespace

    items = [SimpleNamespace(image_key="a"), SimpleNamespace(image_key="b")]
    with pytest.raises(ValueError, match="missing"):
        require_coverage(items, {"a": []})


def sites(values):
    return {n: {s: {"contract": {"map50": values[n][i]}} for i, s in enumerate(("s1", "s2", "s3"))}
            for n in RUNNERS}


@pytest.mark.parametrize("drop,precision", [(0.01, "int8"), (0.03, "fp16")])
def test_unweighted_int8_gate(drop, precision):
    values = {n: [0.5, 0.6, 0.7] for n in RUNNERS}
    values["tflite_int8"] = [v - drop for v in values["pytorch_fp32"]]
    decision = int8_decision(sites(values))
    assert decision["int8_drop_pt"] == pytest.approx(100 * drop)
    assert decision["deployment_precision"] == precision


def test_missing_silo_denied():
    doc = sites({n: [0.5] * 3 for n in RUNNERS})
    del doc["tflite_int8"]["s3"]
    with pytest.raises(ValueError):
        int8_decision(doc)


def test_exact_two_point_boundary():
    values = {n: [0.5, 0.6, 0.7] for n in RUNNERS}
    values["tflite_int8"] = [0.48, 0.58, 0.68]
    assert int8_decision(sites(values))["int8_within_limit"] is True


@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (1, 0, 2),
                                   (1, 2, 0), (2, 0, 1), (2, 1, 0)])
@pytest.mark.parametrize("pt,quantized", [([0.10, 0.10, 0.12], [0.08, 0.08, 0.10]),
                                         ([0.02, 0.50, 1.0], [0.0, 0.48, 0.98])])
def test_repeating_mean_exact_boundary(pt, quantized, order):
    values = {n: [pt[i] for i in order] for n in RUNNERS}
    values["tflite_int8"] = [quantized[i] for i in order]
    result = int8_decision(sites(values))
    assert result["int8_drop_pt"] == 2.0
    assert result["int8_within_limit"] is True
    assert result["deployment_precision"] == "int8"


@pytest.mark.parametrize("last,within", [(0.10000000000000002, True),
                                       (0.09999999999999999, False)])
def test_exact_boundary_adjacent_values(last, within):
    values = {n: [0.1, 0.1, 0.12] for n in RUNNERS}
    values["tflite_int8"] = [0.08, 0.08, last]
    result = int8_decision(sites(values))
    assert result["int8_within_limit"] is within
    assert (result["int8_drop_pt"] <= 2) is within
    assert result["deployment_precision"] == ("int8" if within else "fp16")


def test_exact_boundary_report_preserves_comparison_below_float_resolution():
    values = {n: [0.06, 0.0, 1e-30] for n in RUNNERS}
    values["tflite_int8"] = [0.0, 0.0, 0.0]
    result = int8_decision(sites(values))
    assert result["int8_within_limit"] is False
    assert result["int8_drop_pt"] > 2


def test_shared_b_preprocess_and_scorer(subset_factory, train_cfg, tmp_path):
    root, _ = subset_factory(lambda rows: rows[129].update(
        image_sha256=rows[128]["image_sha256"]))
    p = prepare(root, tmp_path / "prepared", train_cfg, None, deadline=time.monotonic() + 30)
    calls = []

    class Runner:
        def __init__(self, name):
            self.name = name

        def run(self, x):
            calls.append((self.name, id(x), x.tobytes()))
            raw = np.zeros((1, 5, 21), np.float32)
            raw[0, :, 0] = [12, 12, 16, 16, 0.9]
            if self.name != "pytorch_fp32":
                raw[:, :4] /= 32
            return [raw]

    runners = {n: Runner(n) for n in RUNNERS}
    keys = {it.image_key for it in p.val}
    result = evaluate(p.index.root, p.val, runners, train_cfg.eval, expected_keys=keys,
                      deadline=time.monotonic() + 30, hw=(32, 32))
    assert result["n_images"] == 60
    assert result["decision"]["int8_drop_pt"] == 0
    for i in range(0, len(calls), 4):
        assert len({(x[1], x[2]) for x in calls[i:i+4]}) == 1
    with pytest.raises(ValueError, match="val-only"):
        evaluate(p.index.root, p.val[:-1], runners, train_cfg.eval, expected_keys=keys,
                 deadline=time.monotonic() + 30, hw=(32, 32))

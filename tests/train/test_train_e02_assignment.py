from collections import Counter, defaultdict
from datetime import datetime, timedelta

from training.e02_assignment import Baseline, Candidate, Capture, Cell, _reference_diffs, assign

EPOCH = datetime(2022, 1, 1)
CABIN = "선실"


def capture(name, minute, *, series="12", part=CABIN, polygon=""):
    return Capture(f"303_{series}_{name}.jpg", part, EPOCH + timedelta(minutes=minute), polygon)


def candidate(name, minute, **kwargs):
    return Candidate(capture(name, minute, **kwargs), name, "", 80, 80, (303,), (), None)


def test_e01_time_boundary_and_polygon_match():
    train = Cell("train", "s1", "g1")
    holdout = Cell("holdout", "holdout", "g2")
    base = Baseline(
        [
            (capture("a", 0), train),
            (capture("b", 60, polygon="shared"), holdout),
        ]
    )
    at_boundary = candidate("boundary", 30)
    r4 = candidate("r4", 151, part="외판", series="15", polygon="shared")
    plus_r4 = candidate("both", 1, polygon="shared")
    assert base.matches(at_boundary.capture) == {train, holdout}
    assert base.matches(capture("other_series", 0, series="15")) == set()
    got, rejected = assign([r4, at_boundary, plus_r4], base, defaultdict(Counter))
    assert got == {"r4": holdout}
    assert rejected == dict.fromkeys(("boundary", "both"), "multiple_e01_groups")


def test_new_groups_follow_time_order_and_largest_deficit():
    # Equal 15% deficits are resolved in train, val, R0 order.
    across_midnight = [candidate("a", 1438, part="외판"), candidate("b", 1460, part="외판")]
    rest = [candidate(str(i), 1500 + i * 60, part="외판") for i in range(8)]
    inputs = across_midnight + rest
    grouped, rejected = assign(inputs[::-1], Baseline([]), defaultdict(Counter))
    assert not rejected
    assert grouped["a"] == grouped["b"]
    assert {cell.bucket for cell in grouped.values()} == {"s3"}
    assert Counter(c.split for c in grouped.values()) == {"train": 7, "val": 2, "r0": 1}
    again, _ = assign(inputs, Baseline([]), defaultdict(Counter))
    assert grouped == again


def test_cabin_silo_balances_class_and_r4_group_is_atomic():
    candidates = [
        candidate("a", 100, polygon="same"),
        candidate("b", 200, polygon="same"),
        candidate("c", 250),
        candidate("d", 300),
    ]
    counts = defaultdict(Counter, {"s1": Counter({303: 3}), "s2": Counter({303: 1, 302: 90})})
    got, rejected = assign(candidates, Baseline([]), counts)
    assert not rejected
    assert got["a"] == got["b"]
    assert [got[key].bucket for key in ("a", "c", "d")] == ["s2", "s1", "s2"]


def test_reference_reports_split_bucket_and_group_differences():
    x = candidate("a", 0)
    baseline = Baseline([(x.capture, Cell("val", "s2", "g_1"))])
    ref = {
        "review_id": x.review_id,
        "image_key": x.capture.image_key,
        "decision": "O",
        "split": "val",
        "bucket": "s2",
        "group_id": "g_1",
    }
    assert _reference_diffs([x], baseline, [ref], {x.review_id: "O"}) == []
    out = _reference_diffs([x], baseline, [{**ref, "group_id": "g_2"}], {x.review_id: "O"})
    assert out == [
        {
            "review_id": x.review_id,
            "expected": {"split": "val", "bucket": "s2", "group_id": "g_2"},
            "actual": [{"split": "val", "bucket": "s2", "group_id": "g_1"}],
        }
    ]

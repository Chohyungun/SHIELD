import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
from flwr.app import (
    Array,
    ArrayRecord,
    ConfigRecord,
    Error,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.supercore.task_identity import TaskIdentity

from fl.aggregate import fedavg
from fl.strategy import RoundFailure, StrictFedAvg
from training.checkpoint import COUNTERS_SCHEMA

TEMPLATE = {"w": np.zeros((2, 2), np.float32), "b": np.zeros(3, np.float32)}
N_K = {0: 8, 1: 8, 2: 9}


@pytest.fixture(autouse=True)
def _task_identity(monkeypatch):
    monkeypatch.setattr(TaskIdentity, "_run_id", 1)
    monkeypatch.setattr(TaskIdentity, "_node_id", 0)
    monkeypatch.setattr(TaskIdentity, "_task_id", 0)


def _src():
    return Message(
        content=RecordDict({"config": ConfigRecord({})}),
        dst_node_id=5,
        message_type=MessageType.TRAIN,
    )


def _state(pid):
    return {k: np.full(v.shape, pid + 1.0, np.float32) for k, v in TEMPLATE.items()}


def _train_reply(pid, *, n=None, arrays=None, **metrics):
    arrays = _state(pid) if arrays is None else arrays
    m = {
        "num-examples": N_K.get(pid, 1) if n is None else n,
        "partition-id": pid,
        "samples-processed": 16,
        "samples-updated": 16,
        "optimizer-steps": 4,
        "train-start": 10.0 * pid,
        "train-end": 10.0 * pid + 5,
        **metrics,
    }
    content = RecordDict(
        {
            "arrays": ArrayRecord({k: Array(v) for k, v in arrays.items()}),
            "metrics": MetricRecord(m),
            "details": ConfigRecord({"counter-schema": COUNTERS_SCHEMA}),
        }
    )
    return Message(content=content, reply_to=_src())


def _eval_reply(pid, score):
    content = RecordDict(
        {
            "metrics": MetricRecord({"num-examples": 3, "partition-id": pid}),
            "details": ConfigRecord(
                {"metrics-json": json.dumps({"map50_95": score, "n_images": 3})}
            ),
        }
    )
    return Message(content=content, reply_to=_src())


def _strategy(offset=0):
    return StrictFedAvg(expected_n_k=N_K, template=TEMPLATE, round_offset=offset)


def test_valid_round_aggregates_in_partition_order():
    replies = [_train_reply(p) for p in (2, 0, 1)]
    random.Random(0).shuffle(replies)
    s = _strategy(offset=3)
    arrays, metrics = s.aggregate_train(1, replies)
    expected = fedavg([_state(0), _state(1), _state(2)], [8, 8, 9])
    for k in TEMPLATE:
        assert np.array_equal(arrays[k].numpy(), expected[k])
    assert s.last_train["round"] == 4  # round_offset + server_round
    assert [c["partition_id"] for c in s.last_train["clients"]] == [0, 1, 2]
    assert s.last_train["up_bytes_calc"] == 3 * sum(v.nbytes for v in TEMPLATE.values())
    assert metrics["samples-processed"] == 48
    assert metrics["samples-updated"] == 48
    assert all(client["counter_schema"] == COUNTERS_SCHEMA for client in s.last_train["clients"])


def _bad(case):
    r = [_train_reply(p) for p in range(3)]
    if case == "error":
        r[1] = Message(Error(code=0, reason="client exploded"), reply_to=_src())
    elif case == "missing":
        r = r[:2]
    elif case == "duplicate":
        r[2] = _train_reply(1)
    elif case == "extra":
        r.append(_train_reply(3, n=4))
    elif case == "n_k":
        r[0] = _train_reply(0, n=16)  # 처리 샘플 수를 가중치로 보낸 경우
    elif case == "shape":
        r[1] = _train_reply(
            1, arrays={"w": np.zeros((2, 3), np.float32), "b": np.zeros(3, np.float32)}
        )
    elif case == "key":
        r[1] = _train_reply(1, arrays={"w": np.zeros((2, 2), np.float32)})
    elif case == "dtype":
        r[1] = _train_reply(
            1, arrays={"w": np.zeros((2, 2), np.float64), "b": np.zeros(3, np.float32)}
        )
    elif case == "nan":
        st = _state(1)
        st["b"][0] = np.nan
        r[1] = _train_reply(1, arrays=st)
    return r


@pytest.mark.parametrize(
    "case", ["error", "missing", "duplicate", "extra", "n_k", "shape", "key", "dtype", "nan"]
)
def test_incomplete_or_inconsistent_round_fails(case):
    s = _strategy(offset=1)
    with pytest.raises(RoundFailure) as ei:
        s.aggregate_train(1, _bad(case))
    assert ei.value.round == 2 and ei.value.phase == "train" and ei.value.reasons
    assert s.last_train is None


def test_evaluate_requires_all_partitions_and_averages_unweighted():
    s = _strategy()
    m = s.aggregate_evaluate(1, [_eval_reply(p, sc) for p, sc in ((1, 0.2), (0, 0.4), (2, 0.6))])
    assert m["score"] == pytest.approx(0.4)
    assert s.last_eval["score"] == pytest.approx(0.4)
    assert set(s.last_eval["per_silo"]) == {0, 1, 2}
    with pytest.raises(RoundFailure) as ei:
        s.aggregate_evaluate(1, [_eval_reply(0, 0.1), _eval_reply(1, 0.1)])
    assert ei.value.phase == "evaluate"


@pytest.mark.parametrize("phase", ["train", "evaluate"])
@pytest.mark.parametrize("value", [0.9, 0.0, -1, True, "0", [0], None, float("nan"), float("inf")])
def test_partition_type_is_rejected_before_conversion(phase, value):
    strategy = _strategy()
    invalid = SimpleNamespace(
        has_error=lambda: False,
        content=SimpleNamespace(metric_records={"metrics": {"partition-id": value}}),
    )
    with pytest.raises(RoundFailure, match="partition-id"):
        getattr(strategy, f"aggregate_{phase}")(1, [invalid])
    assert strategy.last_train is strategy.last_eval is None


@pytest.mark.parametrize(
    "value", [1.9, 8.0, 0, -1, True, "8", [8], None, float("nan"), float("inf")]
)
def test_weight_type_is_rejected_before_conversion(value):
    strategy = _strategy()
    replies = [_train_reply(partition) for partition in range(3)]
    replies[0] = SimpleNamespace(
        has_error=lambda: False,
        content=SimpleNamespace(
            metric_records={"metrics": {"partition-id": 0, "num-examples": value}}
        ),
    )
    with pytest.raises(RoundFailure, match="num-examples"):
        strategy.aggregate_train(1, replies)
    assert strategy.last_train is None


def test_missing_weight_fails_as_round_failure():
    replies = [_train_reply(partition) for partition in range(3)]
    del replies[0].content["metrics"]["num-examples"]
    with pytest.raises(RoundFailure, match="num-examples"):
        _strategy().aggregate_train(1, replies)


def test_fractional_flower_records_reproduce_original_failures():
    replies = [_train_reply(partition) for partition in range(3)]
    replies[0].content["metrics"]["partition-id"] = 0.9
    with pytest.raises(RoundFailure, match="partition-id"):
        _strategy().aggregate_train(1, replies)
    replies[0].content["metrics"]["partition-id"] = 0
    replies[0].content["metrics"]["num-examples"] = 8.9
    with pytest.raises(RoundFailure, match="num-examples"):
        _strategy().aggregate_train(1, replies)


@pytest.mark.parametrize("field", ["samples-updated", "counter-schema"])
def test_legacy_counter_reply_fails(field):
    replies = [_train_reply(partition) for partition in range(3)]
    record = "details" if field == "counter-schema" else "metrics"
    del replies[0].content[record][field]
    with pytest.raises(RoundFailure):
        _strategy().aggregate_train(1, replies)


@pytest.mark.parametrize("phase", ["train", "evaluate"])
@pytest.mark.parametrize(
    ("alias", "value"),
    [
        ("n-k", 16),
        ("partition_id", 0.9),
        ("samples_updated", 1.9),
        ("n_k", 16),
        ("num_examples", 16),
        ("counter-schema", 999),
        ("counter_schema", 999),
        ("up-bytes-calc", 999),
        ("up_bytes_calc", 999),
        ("up-serialized-bytes", 999),
        ("up_serialized_bytes", 999),
        ("samples_processed", 999),
        ("optimizer_steps", 999),
        ("skipped_steps", 999),
        ("train_seconds", 999),
        ("train_start", 999),
        ("train_end", 999),
        ("host_rss_peak", 999),
        ("device_allocated_peak", 999),
        ("unknown-extension", 999),
    ],
)
def test_metric_aliases_cannot_override_validated_fields(phase, alias, value):
    strategy = _strategy()
    replies = [
        _train_reply(partition) if phase == "train" else _eval_reply(partition, 0.25)
        for partition in range(3)
    ]
    replies[0].content["metrics"][alias] = value
    with pytest.raises(RoundFailure, match="허용하지 않는") as caught:
        getattr(strategy, f"aggregate_{phase}")(1, replies)
    assert any(alias in reason for reason in caught.value.reasons)
    assert caught.value.phase == phase
    assert strategy.last_train is strategy.last_eval is None


@pytest.mark.parametrize("phase", ["train", "evaluate"])
def test_multiple_metric_records_are_rejected(phase):
    strategy = _strategy()
    replies = [
        _train_reply(partition) if phase == "train" else _eval_reply(partition, 0.25)
        for partition in range(3)
    ]
    replies[0].content["extra"] = MetricRecord({"partition_id": 0.9})
    with pytest.raises(RoundFailure, match="MetricRecord 수"):
        getattr(strategy, f"aggregate_{phase}")(1, replies)
    assert strategy.last_train is strategy.last_eval is None


def test_canonical_metric_fields_are_preserved_without_overriding_server_values():
    strategy = _strategy()
    replies = [
        _train_reply(
            partition,
            **{
                "skipped-steps": 1,
                "train-seconds": 2.5,
                "host-rss-peak": 1024,
                "device-allocated-peak": 2048,
            },
        )
        for partition in range(3)
    ]
    _, totals = strategy.aggregate_train(1, replies)
    assert totals["skipped-steps"] == 3
    assert totals["train-seconds"] == 7.5
    for client in strategy.last_train["clients"]:
        assert client["n_k"] == N_K[client["partition_id"]]
        assert client["counter_schema"] == COUNTERS_SCHEMA
        assert client["host_rss_peak"] == 1024
        assert client["device_allocated_peak"] == 2048
        assert client["up_bytes_calc"] == sum(value.nbytes for value in TEMPLATE.values())

import numpy as np
import pytest
from flwr.app import Array, ArrayRecord, MetricRecord, RecordDict
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

from fl.aggregate import fedavg, nbytes_calc, serialized_nbytes
from training.config import LossCfg
from training.model import build_model, float_state


def test_fedavg_hand_computed():
    a = {"w": np.array([1.0, 2.0], np.float32)}
    b = {"w": np.array([3.0, 6.0], np.float32)}
    out = fedavg([a, b], [1, 3])
    assert out["w"].dtype == np.float32
    assert out["w"].tolist() == [2.5, 5.0]


def test_fedavg_matches_flower_aggregate_arrayrecords():
    rng = np.random.default_rng(0)
    keys = {"conv.weight": (16, 3, 3, 3), "bn.running_var": (16,), "head.bias": (12,)}
    states = [{k: rng.normal(size=s).astype(np.float32) for k, s in keys.items()} for _ in range(3)]
    n_k = [8, 8, 9]
    ours = fedavg(states, n_k)
    records = [
        RecordDict(
            {
                "arrays": ArrayRecord({k: Array(v) for k, v in st.items()}),
                "metrics": MetricRecord({"num-examples": n}),
            }
        )
        for st, n in zip(states, n_k, strict=True)
    ]
    theirs = aggregate_arrayrecords(records, "num-examples")
    for k in keys:
        assert np.allclose(ours[k], theirs[k].numpy(), rtol=1e-6, atol=1e-7), k


@pytest.mark.parametrize(
    ("states", "weights"),
    [
        ([{"w": np.zeros(2, np.float32)}, {"v": np.zeros(2, np.float32)}], [1, 1]),
        ([{"w": np.zeros(2, np.float32)}, {"w": np.zeros(3, np.float32)}], [1, 1]),
        ([{"w": np.zeros(2, np.float32)}, {"w": np.zeros(2, np.float64)}], [1, 1]),
        ([{"w": np.zeros(2, np.float32)}, {"w": np.zeros(2, np.float32)}], [1, 0]),
        ([{"w": np.zeros(2, np.float32)}], [1, 1]),
        ([], []),
    ],
    ids=["keys", "shape", "dtype", "zero-weight", "length", "empty"],
)
def test_fedavg_rejects_inconsistent_inputs(states, weights):
    with pytest.raises(ValueError):
        fedavg(states, weights)


def test_byte_counts():
    st = {"a": np.zeros((2, 3), np.float32), "b": np.zeros(5, np.float32)}
    assert nbytes_calc(st) == (6 + 5) * 4
    rec = ArrayRecord({k: Array(v) for k, v in st.items()})
    assert serialized_nbytes(rec) == sum(len(a.data) for a in rec.values()) > nbytes_calc(st)


def test_yolo11n_transfer_size_matches_spec():
    model = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    st = float_state(model)
    ints = [k for k, v in model.state_dict().items() if not v.is_floating_point()]
    assert nbytes_calc(st) == 10_427_104  # 구현 규약 §3-3 계산 근거(라운드당 클라이언트 1곳 · 한 방향)
    assert len(ints) == 81 and all(k.endswith("num_batches_tracked") for k in ints)

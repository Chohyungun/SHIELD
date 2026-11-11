import numpy as np
import pytest
import torch

from training.config import LossCfg
from training.hashing import sha256_file
from training.model import (
    UltralyticsVersionError,
    build_model,
    float_state,
    load_float_state,
    load_init_state,
    save_init_state,
    set_loss_epoch,
    transfer_backbone,
)


@pytest.mark.parametrize("arch", ["yolo11n", "yolo26n"])
def test_build_offline_and_raw_output_shape(arch, no_network):
    m = build_model(arch, 8, LossCfg(), total_epochs=2).eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 3, 64, 64))
    raw = out[0] if isinstance(out, (list, tuple)) else out
    assert tuple(raw.shape) == (1, 12, 8 * 8 + 4 * 4 + 2 * 2)


def test_version_pin(monkeypatch):
    import ultralytics

    monkeypatch.setattr(ultralytics, "__version__", "0.0.0")
    with pytest.raises(UltralyticsVersionError):
        build_model("yolo11n", 8, LossCfg(), total_epochs=1)


def test_init_state_is_seed_deterministic(tmp_path):
    a = save_init_state("yolo11n", 8, 0, tmp_path / "a.pt")
    b = save_init_state("yolo11n", 8, 0, tmp_path / "b.pt")
    c = save_init_state("yolo11n", 8, 1, tmp_path / "c.pt")
    assert a == b == sha256_file(tmp_path / "a.pt")
    assert a != c


def test_float_state_round_trip_and_strictness():
    m1 = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    m2 = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    torch.nn.init.constant_(next(m1.parameters()), 0.5)
    st = float_state(m1)
    assert all(v.dtype == np.float32 for v in st.values())
    assert not any("num_batches_tracked" in k for k in st)
    load_float_state(m2, st)
    for k, v in float_state(m2).items():
        assert np.array_equal(v, st[k])
    bad = dict(st)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError):
        load_float_state(m2, bad)
    bad = dict(st)
    k0 = next(iter(bad))
    bad[k0] = np.zeros((1,), np.float32)
    with pytest.raises(ValueError):
        load_float_state(m2, bad)
    bad = {k: v.copy() for k, v in st.items()}
    bad[k0].flat[0] = np.nan
    with pytest.raises(ValueError):
        load_float_state(m2, bad)


def test_init_state_loads_strictly_and_checks_hash(tmp_path):
    sha = save_init_state("yolo11n", 8, 0, tmp_path / "init.pt")
    torch.manual_seed(123)
    m = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    load_init_state(m, tmp_path / "init.pt", sha)
    torch.manual_seed(0)
    ref = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    for k, v in ref.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), k
    with pytest.raises(ValueError):
        load_init_state(m, tmp_path / "init.pt", "0" * 64)
    other = save_init_state("yolo26n", 8, 0, tmp_path / "init26.pt")
    with pytest.raises((ValueError, RuntimeError)):
        load_init_state(m, tmp_path / "init26.pt", other)


def test_transfer_backbone_reinitializes_head(tmp_path):
    torch.manual_seed(7)
    src = build_model("yolo11n", 80, LossCfg(), total_epochs=1)  # 다른 nc = 가짜 사전학습 파일
    path = tmp_path / "fake_pretrained_state.pt"
    torch.save(src.state_dict(), path)
    sha = sha256_file(path)
    torch.manual_seed(0)
    m = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    report = transfer_backbone(m, path, sha)
    head = report["head_prefix"]
    assert head == f"model.{len(m.model) - 1}."
    assert 0 < report["transferred"] < report["total"]
    assert report["head_reinitialized"] == report["total"] - report["transferred"]
    for k, v in m.state_dict().items():
        expected = before[k] if k.startswith(head) else src.state_dict()[k]
        assert torch.equal(v, expected), k  # head 는 같은 shape 이어도 이식하지 않는다
    with pytest.raises(ValueError):
        transfer_backbone(m, path, "0" * 64)


def test_transfer_backbone_rejects_other_architecture(tmp_path):
    src = build_model("yolo26n", 8, LossCfg(), total_epochs=1)
    path = tmp_path / "wrong_arch.pt"
    torch.save(src.state_dict(), path)
    m = build_model("yolo11n", 8, LossCfg(), total_epochs=1)
    with pytest.raises(ValueError):
        transfer_backbone(m, path, sha256_file(path))


def test_yolo26_loss_weight_follows_global_epoch():
    m = build_model("yolo26n", 8, LossCfg(), total_epochs=5)
    set_loss_epoch(m, 0, 5)
    assert m.criterion.o2m == pytest.approx(0.8)
    set_loss_epoch(m, 4, 5)
    assert m.criterion.o2m == pytest.approx(0.1)
    m11 = build_model("yolo11n", 8, LossCfg(), total_epochs=5)
    set_loss_epoch(m11, 3, 5)  # 상태 없는 손실은 그대로 통과

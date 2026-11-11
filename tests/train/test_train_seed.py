import torch

from training.seed import configure_determinism, derive_seed, seed_everything


def test_derive_seed_is_deterministic_and_key_sensitive():
    a = derive_seed(0, "s1", 3)
    assert a == derive_seed(0, "s1", 3)
    assert a != derive_seed(0, "s2", 3)
    assert a != derive_seed(0, "s1", 4)
    assert a != derive_seed(1, "s1", 3)
    assert 0 <= a < 2**32


def test_seed_everything_reproduces_torch_stream():
    seed_everything(7)
    x = torch.rand(5)
    seed_everything(7)
    assert torch.equal(x, torch.rand(5))


def test_configure_determinism_returns_previous_state():
    prev = configure_determinism(True)
    try:
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        configure_determinism(prev)
    assert torch.are_deterministic_algorithms_enabled() == prev

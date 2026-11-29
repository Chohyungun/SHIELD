from dataclasses import replace

import pytest

from export.e01_checkpoint import export_copy, load_checkpoint
from export.e01_training import verify_training


def test_round_checkpoint_and_export_copy(checkpoint_factory):
    from training.checkpoint import model_state_sha256

    ckpt, cfg, target = checkpoint_factory()
    model, _, provenance = load_checkpoint(ckpt, cfg, target)
    before = model_state_sha256(model.state_dict())
    converted = export_copy(model)
    assert converted is not model
    assert model_state_sha256(model.state_dict()) == before == target.state_sha256
    assert provenance["model_state_sha256"] == before
    assert any(k.endswith("num_batches_tracked") for k in model.state_dict())


def test_file_tamper_rejected_before_torch_load(checkpoint_factory, monkeypatch):
    import torch

    ckpt, cfg, target = checkpoint_factory()
    ckpt.write_bytes(ckpt.read_bytes() + b"tamper")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified pickle opened"))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_checkpoint(ckpt, cfg, target)


@pytest.mark.parametrize("field,value", [("schema", "old"), ("run_id", "other"),
                                          ("round", 19), ("config_sha256", "0" * 64),
                                          ("model_state_sha256", "0" * 64)])
def test_identity_tamper(checkpoint_factory, field, value):
    ckpt, cfg, target = checkpoint_factory(lambda p: p.update({field: value}))
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(ckpt, cfg, target)


@pytest.mark.parametrize("kind", ["missing_buffer", "shape", "dtype", "nan"])
def test_state_structure(checkpoint_factory, random_state, kind):
    import torch

    sd = dict(random_state)
    key = next(k for k, v in sd.items() if v.is_floating_point())
    if kind == "missing_buffer":
        del sd[next(k for k in sd if k.endswith("num_batches_tracked"))]
    elif kind == "shape":
        sd[key] = torch.zeros(1)
    elif kind == "dtype":
        sd[key] = sd[key].double()
    else:
        sd[key] = sd[key].clone()
        sd[key].view(-1)[0] = float("nan")
    ckpt, cfg, target = checkpoint_factory(state=sd)
    with pytest.raises(ValueError, match="state"):
        load_checkpoint(ckpt, cfg, target)


def test_external_state_sha(checkpoint_factory):
    ckpt, cfg, target = checkpoint_factory()
    with pytest.raises(ValueError):
        load_checkpoint(ckpt, cfg, replace(target, state_sha256="0" * 64))


def test_frozen_code_tamper(frozen_root, tmp_path):
    import shutil

    root = tmp_path / "code"
    shutil.copytree(frozen_root, root)
    (root / "training/scoring.py").write_text("raise RuntimeError('tampered')")
    with pytest.raises(ValueError, match="frozen training code"):
        verify_training(root)

from pathlib import Path

import pytest
from pydantic import ValidationError

from training.config import config_sha256, load_config

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "train" / "base.yaml"
SMOKE = REPO / "configs" / "train" / "smoke_synthetic.yaml"


def test_base_plus_smoke_loads():
    cfg = load_config([BASE, SMOKE])
    assert cfg.experiment == "SMOKE"
    assert cfg.model.imgsz == (64, 64)
    assert cfg.budget.rounds == 2
    assert cfg.data.silos == ("s1", "s2", "s3")
    assert cfg.fl.round_timeout_s == 86400


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], ["optim.foo=1"])


@pytest.mark.parametrize(
    "override",
    ["budget.rounds=0", "budget.local_epochs=0", "budget.batch_size=0", "model.imgsz=[65,64]"],
)
def test_invalid_values_are_rejected(override):
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], [override])


def test_local_arm_requires_known_silo():
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], ["arm=local"])
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], ["arm=local", "local_silo=s9"])
    cfg = load_config([BASE, SMOKE], ["arm=local", "local_silo=s2"])
    assert cfg.local_silo == "s2"
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], ["arm=pooled", "local_silo=s2"])


def test_file_init_requires_sha256():
    with pytest.raises(ValidationError):
        load_config([BASE, SMOKE], ["model.init=file"])
    cfg = load_config([BASE, SMOKE], ["model.init=file", "model.init_file_sha256=" + "a" * 64])
    assert cfg.model.init == "file"


def test_config_hash_is_stable_and_sensitive():
    a = load_config([BASE, SMOKE])
    b = load_config([BASE, SMOKE])
    c = load_config([BASE, SMOKE], ["seed=1"])
    assert config_sha256(a) == config_sha256(b)
    assert config_sha256(a) != config_sha256(c)
    assert len(config_sha256(a)) == 64

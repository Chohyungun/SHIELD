from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from training import e02v2_demo_reuse as reuse
from training.config import load_config
from training.data import Item
from training.evaluate import Detections
from training.model import state_bytes
from training.store import publish_bytes


@pytest.mark.parametrize("inputs", ["missing", "sealed", "tampered"])
def test_late_average_uses_only_two_sealed_rounds_and_the_pinned_final_state(
    tmp_path, monkeypatch, inputs
):
    report = {
        "subset_complete": reuse.demo.COMPLETE,
        "rounds_done": 20,
        "input_wh": [640, 640],
        "checkpoints": {"raw": {"sha256": "a" * 64}},
    }
    monkeypatch.setattr(reuse, "read_run_report", lambda *a: (tmp_path, b"sealed report", report))
    monkeypatch.setattr(reuse.demo, "require_demo_approval", lambda *a: None)
    model = torch.nn.Linear(1, 1, bias=False)
    model.register_buffer("counter", torch.tensor(20))
    with torch.no_grad():
        model.weight.fill_(6)
    if inputs != "missing":
        for number, weight in ((16, 1.0), (18, 2.0)):
            state = {"weight": torch.tensor([[weight]]), "counter": torch.tensor(number)}
            path = publish_bytes(
                state_bytes(state), tmp_path / "snapshots", f"round_{number:04d}_raw.pt"
            ).path
        if inputs == "tampered":
            content = path.read_bytes()
            path.write_bytes(b"X" + content[1:])
    item = Item("val", "unused", 640, 640, "s1", "val", "group", False, ((0, 0, 0, 20, 20),))

    def prepare(*a, splits):
        assert inputs != "missing" and splits == ("val",)
        cfg = load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])
        return tmp_path, [item], cfg, None, "synthetic"

    monkeypatch.setattr(reuse, "prepare_validation", prepare)
    monkeypatch.setattr(reuse, "validation_runtime", lambda *a: nullcontext())

    def predictions(output, report, val, root, cfg, device, *, kinds, predictor):
        assert kinds == ("raw",)
        yield "raw", predictor(model, val, root, cfg, device)

    def score(model, items, *a):
        assert model.weight.item() == 3.0 and model.counter.item() == 20
        return {items[0].image_key: Detections.empty()}

    monkeypatch.setattr(reuse, "validation_predictions", predictions)
    monkeypatch.setattr(reuse.demo, "_predictions", score)
    if inputs == "tampered":
        with pytest.raises(PermissionError, match="bytes differ"):
            reuse.run(tmp_path, tmp_path, tmp_path)
        assert not (tmp_path / reuse.RESULT).exists()
        return
    _, result = reuse.run(tmp_path, tmp_path, tmp_path)
    if inputs == "missing":
        assert result["status"] == "inventory_only" and len(result["missing_inputs"]) == 2
    else:
        assert result["status"] == "scored" and len(result["rows"]) == 10
        assert result["rows"][0]["fn"] == 1
    with pytest.raises(FileExistsError):
        reuse.run(tmp_path, tmp_path, tmp_path)

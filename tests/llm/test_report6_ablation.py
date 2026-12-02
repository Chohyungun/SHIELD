from __future__ import annotations

import json
import sys
from itertools import product

import pytest

from llm import report6_ablation_eval as evaluate
from llm.approval import GateError, file_sha256
from llm.report6 import observation_lines, prompt_for
from llm.report6_ablation_colab import checked_publish, run_live
from llm.report6_ablation_training import CAR_MODES, FrozenCompression, car_roundtrip, car_schedule
from llm.report6_data import write_jsonl


def test_car_error_bounds_and_exact_restore():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    master = torch.randn(7, 290, generator=generator).to(torch.bfloat16)
    master[0].zero_()
    target = torch.empty_like(master)
    errors = {}
    for mode in CAR_MODES:
        car_roundtrip(master, target, mode)
        assert torch.isfinite(target).all() and not torch.count_nonzero(target[0])
        errors[mode] = (master.float() - target.float()).square().mean().sqrt().item()
    assert errors["identity"] == 0
    assert 0 < errors["int8_channel"] < .02
    assert errors["int8_channel"] < errors["int4_block"] < .17
    weights = car_schedule(99)
    assert weights == car_schedule(99)
    assert weights[:6] == ["int8_channel", "int8_channel", "identity", "int8_channel", "int4_block", "int8_channel"]
    assert set(weights) == set(CAR_MODES)


def test_car_only_updates_adapter_and_never_accumulates_roundtrip_error():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(256, 20, bias=False).requires_grad_(False)
            self.lora_delta = torch.nn.Linear(256, 20, bias=False)

        def forward(self, inputs):
            return self.base(inputs) + self.lora_delta(inputs)

    torch.manual_seed(0)
    model = Tiny()
    master, before = model.base.weight.detach().clone(), model.lora_delta.weight.detach().clone()
    intervention = FrozenCompression(model, 3)
    optimizer = torch.optim.AdamW(model.lora_delta.parameters())
    intervention.set_mode("int4_block")
    rounded = model.base.weight.detach().clone()
    model(torch.ones(1, 256)).square().mean().backward()
    assert model.base.weight.grad is None
    optimizer.step()
    assert not torch.equal(model.lora_delta.weight, before)
    intervention.set_mode("int8_channel")
    intervention.set_mode("int4_block")
    assert torch.equal(model.base.weight, rounded)
    intervention.set_mode("identity")
    assert torch.equal(model.base.weight, master)


def test_no_replacement_without_complete_paired_reports():
    baseline = {"strict_pass": 66, "forbidden_rows": 2, "citation_failure_rows": 3,
                "training": {"step_seconds": {"p50": 30}}}
    receipts = {arm: baseline.copy() for arm in product(evaluate.METHOD_RUNS, evaluate.PATHS)}
    assert evaluate.choose({})["decision"] == "pending"
    assert evaluate.choose(receipts)["decision"] == "lora"
    receipts["qlora", evaluate.PHONE_PATH].update(strict_pass=69, forbidden_rows=3)
    receipts["carlora", evaluate.PHONE_PATH].update(strict_pass=69, citation_failure_rows=4)
    assert evaluate.choose(receipts)["decision"] == "lora"
    receipts["qlora", evaluate.PHONE_PATH].update(forbidden_rows=2)
    assert evaluate.choose(receipts)["decision"] == "qlora"
    receipts["qlora", evaluate.PHONE_PATH].update(strict_pass=68)
    assert evaluate.choose(receipts)["decision"] == "lora"


def test_reads_only_frozen_validation_and_rejects_sealed_manifest(monkeypatch, tmp_path):
    frames = 6
    summary = {"302": {"maximum": 1, "cumulative": 4, "size": {}, "position": {}, "score": ".8000"}}
    rows, contexts = [], []
    for i in range(75):
        case = str(i)
        rows.append({"qa_id": case, "messages": prompt_for(summary, [], "설명", detection_frames=frames)})
        contexts.append({"case_id": case, "observation_texts": observation_lines(summary), "retrieval": [],
                         "bundle": {"detection_frames": frames, "max_boxes_per_frame_by_class": {"302": 1, "303": 0},
                                    "cumulative_detections_by_class": {"302": 4, "303": 0},
                                    "max_score_by_class": {"302": .8, "303": None}}})
    validation, context, dataset = (tmp_path / name for name in ("validation.jsonl", "context.jsonl", "DATASET.json"))
    write_jsonl(validation, rows)
    write_jsonl(context, contexts)
    files = {"train.jsonl": "not opened", "validation.jsonl": file_sha256(validation)}
    dataset.write_text(json.dumps({"files": files}))
    monkeypatch.setattr(evaluate, "DATASET_SHA", file_sha256(dataset))
    monkeypatch.setattr(evaluate, "CONTEXT_SHA", file_sha256(context))
    read, read_context = evaluate.validation_rows(dataset, context)
    assert len(read) == len(read_context) == 75
    assert not (tmp_path / "train.jsonl").exists()
    files["sealed.jsonl"] = "forbidden"
    dataset.write_text(json.dumps({"files": files}))
    monkeypatch.setattr(evaluate, "DATASET_SHA", file_sha256(dataset))
    with pytest.raises(GateError, match="fixed formal"):
        evaluate.validation_rows(dataset, context)


def test_publication_cannot_overwrite(tmp_path):
    source = tmp_path / "source"
    final = tmp_path / "published"
    source.mkdir()
    artifact = source / "result"
    artifact.write_text("first")
    (source / "SHA256SUMS").write_text(f"{file_sha256(artifact)}  result\n")
    checked_publish(source, final)
    artifact.write_text("different")
    (source / "SHA256SUMS").write_text(f"{file_sha256(artifact)}  result\n")
    with pytest.raises(FileExistsError):
        checked_publish(source, final)
    assert (final / "result").read_text() == "first"


def test_live_pipe_forwards_child_stdout_stderr(capsys):
    run_live([sys.executable, "-c", "import sys; print('stage'); print('progress', file=sys.stderr)"], timeout=10)
    output = capsys.readouterr().out
    assert "stage\n" in output and "progress\n" in output

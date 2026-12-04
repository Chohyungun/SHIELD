import json
from collections import Counter
from pathlib import Path

import pytest

from llm.approval import GateError, file_sha256
from llm.report6_data import rows_jsonl
from llm.report6_local import build_smoke
from llm.report6_sft import verify_source


def test_local_smoke_keeps_example_sealed_set_separate(tmp_path):
    out = tmp_path / "smoke"
    result = build_smoke(out)
    assert result["generated_by_model"] is False
    assert result["source_document_count"] == 0
    assert {k: (v["rows"], v["label_checks_passed"]) for k, v in result["splits"].items()} == {
        "train": (525, 525), "validation": (75, 75), "sealed": (150, 150),
    }
    assert not (out / "training/sealed.jsonl").exists()
    files = [out / "training/train.jsonl", out / "training/validation.jsonl", out / "sealed_example/sealed.jsonl"]
    all_ids = Counter(row["family_id"] for path in files for row in rows_jsonl(path))
    assert len(all_ids) == 750 and max(all_ids.values()) == 1
    assert json.loads((out / "SMOKE.json").read_text()) == result


def test_local_source_manifest_cannot_drop_required_files(tmp_path):
    tracked_path = Path("llm/report6_sft.py")
    (tmp_path / tracked_path.parent).mkdir()
    (tmp_path / tracked_path).write_text("fixture\n")
    receipt = tmp_path / "configs/llm/report6_cell_inputs.sha256"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(f"{'b' * 64}  {tracked_path}\n")
    checkout = "a" * 40
    (tmp_path / "SOURCE_COMMIT").write_text(checkout)
    pin = tmp_path / "required.sha256"
    pin.write_text(f"{file_sha256(tmp_path / tracked_path)}  {tracked_path}\n")
    verify_source({"source_manifest_sha256": file_sha256(pin), "source_commit": checkout},
                  tmp_path, local_manifest=pin)
    pin.write_text("")
    with pytest.raises(GateError, match="기존 필수 경로"):
        verify_source({"source_manifest_sha256": file_sha256(pin), "source_commit": checkout},
                      tmp_path, local_manifest=pin)

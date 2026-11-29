import ast
import base64
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from llm.approval import GateError, file_sha256
from llm.build_diagnostic_notebook import create
from llm.diagnostic_common import (
    PATHS,
    Budget,
    DiagnosticStop,
    boundary_rows,
    claim_generation,
    load_inputs,
    native_input_ids,
    publish_small,
)
from llm.diagnostic_run import Runner, original_checkpoint
from llm.gate_data import cases


def test_budget_counts_gpu_process_wall_and_stops_before_new_work():
    now = [0.0]
    budget = Budget(0, clock=lambda: now[0])
    assert budget.allowance(900, gpu=True) == 898
    budget.charge(100, gpu=False)
    assert budget.gpu_used == 0
    budget.charge(100, gpu=True)
    assert budget.allowance(900, gpu=True) == 798
    now[0] = 3570
    with pytest.raises(DiagnosticStop):
        budget.allowance(1)
    with pytest.raises(GateError):
        Budget(1, clock=lambda: 0)


def test_sixteen_unique_claims_and_no_retries(tmp_path):
    for path in PATHS:
        for case in cases("probe"):
            claim_generation(tmp_path, path, case["case_id"])
    assert len(list(tmp_path.iterdir())) == 16
    with pytest.raises(FileExistsError):
        claim_generation(tmp_path, PATHS[0], cases("probe")[0]["case_id"])
    with pytest.raises(GateError):
        claim_generation(tmp_path, "baseline", cases("probe")[0]["case_id"])
    with pytest.raises(GateError):
        claim_generation(tmp_path, PATHS[0], "SYN-train-0")


def test_small_logs_only_and_no_overwrite(tmp_path):
    source = tmp_path / "record.json"
    source.write_text('{"selected":false}')
    destination = tmp_path / "drive/record.json"
    publish_small(source, destination)
    with pytest.raises(FileExistsError):
        publish_small(source, destination)
    for name in ("weights.safetensors", "model.gguf", "optimizer.pt", "checkpoint.bin"):
        p = tmp_path / name
        p.write_bytes(b"synthetic")
        with pytest.raises(GateError):
            publish_small(p, tmp_path / "drive" / name)
    big = tmp_path / "big.log"
    with big.open("wb") as f:
        f.truncate(1_000_001)
    with pytest.raises(GateError):
        publish_small(big, tmp_path / "drive/big.log")


def test_prompt_token_parser_handles_prefixes_and_newline_pieces():
    log = "0.001 I generate: number of tokens in prompt = 3\n0.002 I 151644 -> '<|im_start|>'\n0.003 I 198 -> '\n'\n0.004 I 42 -> 'text'\n"
    assert native_input_ids(log) == [151644, 198, 42]
    with pytest.raises(GateError):
        native_input_ids(log.replace(" = 3", " = 4"))
    with pytest.raises(GateError):
        native_input_ids("offloaded 29/29 layers to GPU")


def test_boundaries_require_exact_sixteen_records_and_keep_mismatch_visible():
    records = [{"path": path, "case_id": c["case_id"], "prompt_sha256": "fixed",
                "input_ids": [1, 2], "generated_ids": [3, 4] if path.startswith(("A", "B")) else None,
                "raw": "{}", "score": {"json": False, "exact_fields": False}}
               for path in PATHS for c in cases("probe")]
    records[4]["generated_ids"] = [3, 5]
    records[8]["input_ids"] = [0, 1, 2]
    rows = boundary_rows(records)
    assert len(rows) == 12 and rows[0]["first_generated_token_difference"] == 1
    assert rows[4]["isolation"] == "not_isolatable_input_mismatch"
    assert rows[8]["first_generated_token_difference"] is None
    with pytest.raises(GateError):
        boundary_rows(records[:-1])


def test_missing_checkpoint_can_reproduce_but_corrupt_existing_checkpoint_stops(tmp_path):
    ref = {"source_report_sha256": "a" * 64, "adapter_files": {}, "merged_files": {}}
    assert original_checkpoint(tmp_path, ref)["origin"] == "missing_reproduction_once_authorized"
    report = tmp_path / "sft/vl2b/SMOKE.json"
    report.parent.mkdir(parents=True)
    report.write_text('{}')
    with pytest.raises(GateError, match="보고서 해시"):
        original_checkpoint(tmp_path, ref)
    ref["source_report_sha256"] = file_sha256(report)
    merged = report.parent / "merged"
    merged.mkdir()
    (merged / "config.json").write_text('{}')
    ref["merged_files"] = {"config.json": "0" * 64}
    with pytest.raises(GateError, match="체크포인트 해시"):
        original_checkpoint(tmp_path, ref)  # adapter가 없어도 존재하는 손상 merged를 숨기지 않는다.


def test_original_checkpoint_and_f16_need_their_pinned_provenance(tmp_path):
    report = tmp_path / "sft/vl2b/SMOKE.json"
    report.parent.mkdir(parents=True)
    report.write_text('{}')
    ref = {"source_report_sha256": file_sha256(report)}
    for name in ("adapter", "merged"):
        folder = report.parent / name
        folder.mkdir()
        (folder / "config.json").write_text('{}')
        ref[name + "_files"] = {"config.json": file_sha256(folder / "config.json")}
    assert original_checkpoint(tmp_path, ref)["origin"] == "original_checkpoint_diagnostic"
    quant = tmp_path / "q4/vl2b/QUANTIZATION.json"
    quant.parent.mkdir(parents=True)
    f16 = quant.parent / "model-F16.gguf"
    f16.write_bytes(b"GGUF synthetic fixture")
    ref["original_gguf_files"] = {f16.name: {"bytes": f16.stat().st_size, "sha256": file_sha256(f16)}}
    quant.write_text(json.dumps({"source_smoke_sha256": ref["source_report_sha256"]}))
    ref["original_quantization_sha256"] = file_sha256(quant)
    assert original_checkpoint(tmp_path, ref)["f16"] == str(f16)
    quant.write_text('{"changed":true}')
    with pytest.raises(GateError, match="변환 기록 해시"):
        original_checkpoint(tmp_path, ref)


@pytest.mark.skip(reason="requires separately issued execution approvals")
def test_notebook_freezes_approval_budget_inputs_and_no_runtime_rebuild(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{}')
    nb = create(Path.cwd(), "synthetic/nova508_work",
                {"manifest_sha256": file_sha256(manifest), "folder": "synthetic-cache"},
                manifest, "smoke-20260101T000000Z-01234567")
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 3
    for source in cells:
        ast.parse(source)
    assigns = {n.targets[0].id: json.loads(ast.literal_eval(n.value.args[0]))
               for n in ast.parse(cells[0]).body if isinstance(n, ast.Assign)
               and isinstance(n.targets[0], ast.Name) and n.targets[0].id in {"PARAMS", "PAYLOAD"}}
    params = assigns["PARAMS"]
    assert params["diagnostic_gpu_seconds"] == 900 and params["diagnostic_wall_seconds"] == 3600
    assert params["diagnostic_generations"] == 16 and set(params["approval_sha256"]) == {"vl2b"}
    assert "runtime_build_policy" not in params
    assert "mkdir(exist_ok=False)" in cells[1]
    assert "children(recursive=True)" in cells[2]
    for name, encoded in assigns["PAYLOAD"].items():
        assert hashlib.sha256(base64.b64decode(encoded)).hexdigest() == params["code_files_sha256"][name]
    load_inputs(Path.cwd(), params)
    params["diagnostic_generations"] = 17
    with pytest.raises(GateError):
        load_inputs(Path.cwd(), params)


def test_gpu_failure_preserves_first_stream_and_charges_budget(tmp_path):
    vm, mirror = tmp_path / "vm", tmp_path / "drive"
    (vm / "logs").mkdir(parents=True)
    mirror.mkdir()
    budget = Budget(time.time())
    runner = Runner(vm, mirror, tmp_path, budget)
    with pytest.raises(subprocess.CalledProcessError) as error:
        runner.command("failed", [sys.executable, "-c", "import sys; print('first error',file=sys.stderr); sys.exit(7)"],
                       gpu=True, native=True)
    assert error.value.returncode == 7 and budget.gpu_used > 0
    assert "first error" in (mirror / "failed.stderr.txt").read_text()
    assert (mirror / "failed.process.json").exists()

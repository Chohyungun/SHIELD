"""Run the pinned Report 6 metadata and tokenizer gates without model weights."""

from __future__ import annotations

import argparse
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

from llm.approval import GateError, _verify_file
from llm.colab_smoke import _offline
from llm.qwen35_text import TEXT_EOS_ID, copy_text_metadata, lora_targets, text_layout
from llm.report6_data import FORMAL_AUTO_QA, FORMAL_QUEUE
from llm.report6_sft import checked_training_inputs, prepare_training_inputs


def validate_metadata(snapshot: Path, dataset: Path, dataset_sha: str, approval_sha: str,
                      run_id: str, diagnostic: Path, *, run_e_receipt_sha: str | None = None) -> dict:
    _offline()
    from transformers import AutoConfig

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/llm/report6_run_config.example.json").read_bytes())
    cfg.update(run_id=run_id, dataset_manifest=str(dataset), dataset_sha256=dataset_sha,
               base_approval_sha256=approval_sha)
    if run_e_receipt_sha is not None:
        cfg.update(queue_slot=FORMAL_QUEUE, rehearsal_receipt_sha256=run_e_receipt_sha)
    metadata, data, model = checked_training_inputs(cfg, root)
    if (run_e_receipt_sha is None and not metadata["rehearsal"]
            or run_e_receipt_sha is not None and metadata.get("qa_policy") != FORMAL_AUTO_QA):
        raise GateError("승인된 리허설 또는 L1f 정식 v1 입력 필요")
    requirements = dict(line.split("==", 1) for line in
                        (root / "llm/requirements-report6-train.txt").read_text().splitlines()
                        if "==" in line and not line.startswith("#"))
    versions = {name: version(name) for name in ("transformers", "tokenizers", "jinja2")}
    if any(installed != requirements[name] for name, installed in versions.items()):
        raise GateError("메타데이터 검사 패키지 판본 불일치")
    # The approved inventory lists the tensor shards as well as the small metadata files.
    items = [item for item in model["files"] if not item["path"].endswith(".safetensors")]
    for item in items:
        _verify_file(snapshot / item["path"], item)
    config, inventory = text_layout(snapshot)
    names = ["model." + name.removeprefix("model.language_model.").removesuffix(".weight")
             for name in inventory if name.endswith(".weight")]
    targets = lora_targets(names)
    with tempfile.TemporaryDirectory(prefix="nova508-qwen35-metadata-") as work:
        staged = Path(work)
        copy_text_metadata(snapshot, staged, config)
        hf_config = AutoConfig.from_pretrained(staged, local_files_only=True, trust_remote_code=False)
        if (hf_config.model_type != "qwen3_5_text" or hf_config.eos_token_id != TEXT_EOS_ID
                or hf_config.architectures != ["Qwen3_5ForCausalLM"] or not hf_config.tie_word_embeddings):
            raise GateError("Transformers 텍스트 설정 불일치")
        tokenizer, tokens = prepare_training_inputs(staged, data, diagnostic)
    return {"packages": versions, "model_type": hf_config.model_type, "metadata_files": len(items),
            "text_tensors": len(inventory), "lora_targets": len(targets),
            "tokenizer_class": type(tokenizer).__name__, "chat_eos": tokenizer.eos_token_id,
            "text_eos": hf_config.eos_token_id, "splits": {
                split: {"rows": len(rows), "max_input_tokens": max(row["labels"].count(-100) for row in rows),
                        "max_output_tokens": max(sum(value != -100 for value in row["labels"]) for row in rows),
                        "max_total_tokens": max(len(row["input_ids"]) for row in rows)}
                for split, rows in tokens.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "dataset", "diagnostic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("dataset-sha", "approval-sha", "run-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--run-e-receipt-sha")
    args = parser.parse_args()
    result = validate_metadata(args.snapshot, args.dataset, args.dataset_sha, args.approval_sha,
                               args.run_id, args.diagnostic, run_e_receipt_sha=args.run_e_receipt_sha)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

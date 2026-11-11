"""A/B 고정 8회. 원본이 없을 때만 기존 합성 SFT 2-step을 한 번 재현한다."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

from llm.approval import (
    GateError,
    file_sha256,
    load_approval,
    load_slot,
    require_colab_root,
    verify_snapshot,
    write_new_json,
)
from llm.colab_smoke import _offline, lora_targets
from llm.diagnostic_common import claim_generation, load_inputs, verify_directory
from llm.gate_data import cases, messages, score, supervised_tokens


def run(args) -> None:
    params = json.loads(args.params.read_text())
    _, ref = load_inputs(args.code, params)
    manifest = args.code / "configs/llm/approvals/vl2b.json"
    approval = load_approval(manifest, params["approval_sha256"]["vl2b"])
    load_slot(args.slot, file_sha256(args.slot))
    snapshot = require_colab_root(args.snapshot)
    verify_snapshot(snapshot, approval, params["approval_sha256"]["vl2b"])
    out = require_colab_root(args.out)
    out.mkdir(parents=True, exist_ok=False)
    _offline()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5)
            or "T4" not in torch.cuda.get_device_name(0)):
        raise GateError("진단은 별도 T4 한 대만 허용")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    common = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **common)
    if not tokenizer.chat_template:
        chat = json.loads((snapshot / "chat_template.json").read_text())
        tokenizer.chat_template = chat["chat_template"] if isinstance(chat, dict) else chat

    def render(case, answer=False):
        return tokenizer.apply_chat_template(messages(case, True, answer=answer), tokenize=False,
                                             add_generation_prompt=not answer, enable_thinking=False)

    for case, frozen in zip(cases("probe"), ref["probes"], strict=True):
        if case["case_id"] != frozen["case_id"] or render(case) != frozen["prompt"]:
            raise GateError("현재 tokenizer/template이 봉인 프롬프트와 다름")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, torch_dtype=torch.float16, attn_implementation="sdpa", **common).to("cuda")
    model.config.use_cache = False
    original = Path(params["original_checkpoint"]) if params.get("original_checkpoint") else None
    losses = []
    if original:
        if (not verify_directory(original / "adapter", ref["adapter_files"])
                or not verify_directory(original / "merged", ref["merged_files"])):
            raise GateError("원래 체크포인트 해시 변경")
        model = PeftModel.from_pretrained(model, original / "adapter", is_trainable=False, **common)
        adapter, merged_dir = original / "adapter", original / "merged"
        origin = "original_checkpoint_diagnostic"
    else:
        # 기존 smoke의 같은 두 train fixture만 사용한다. probe를 학습하지 않는다.
        attempt = out / "REPRODUCTION_ATTEMPT.json"
        write_new_json(attempt, {"attempt": 1, "optimizer_steps": 2,
                                "train_case_ids": [c["case_id"] for c in cases("train")[:2]]})
        targets = lora_targets([name for name, _ in model.named_modules()], vl=True)
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                               target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("visual" in name or "lora_" not in name for name in trainable):
            raise GateError("언어 LoRA 외 학습 파라미터")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        model.train()
        for case in cases("train")[:2]:
            row = supervised_tokens(tokenizer, render(case), render(case, True), 512)
            batch = {key: torch.tensor([value], device="cuda") for key, value in row.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise GateError("재현 SFT loss 비유한")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        adapter, merged_dir = out / "checkpoint/adapter", out / "checkpoint/merged"
        model.save_pretrained(adapter, safe_serialization=True)
        del optimizer, scaler, loss, batch
        model.zero_grad(set_to_none=True)
        origin = "reproduced_checkpoint_diagnostic_not_exact_replay"

    metadata = {"vocab_size": tokenizer.vocab_size, "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                "add_special_tokens": False, "dtype": "torch.float16", "seed": 0}
    records = []

    def probe(current, path):
        current.eval()
        for case, frozen in zip(cases("probe"), ref["probes"], strict=True):
            encoded = tokenizer(frozen["prompt"], add_special_tokens=False, return_tensors="pt").to("cuda")
            ids = encoded.input_ids[0].tolist()
            if len(ids) + 256 > 2048:
                raise GateError("고정 문맥 초과")
            claim_generation(out, path, case["case_id"])
            with torch.inference_mode():
                result = current.generate(**encoded, do_sample=False, max_new_tokens=256,
                                          use_cache=True, pad_token_id=tokenizer.eos_token_id)
            generated = result[0, len(ids):].tolist()
            raw = tokenizer.decode(generated, skip_special_tokens=True)
            eos = current.generation_config.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            row = {"path": path, "case_id": case["case_id"], "prompt_sha256": frozen["prompt_sha256"],
                   "input_ids": ids, "generated_ids": generated, "raw": raw, "score": score(raw, case),
                   "stop_reason": "eos" if generated and generated[-1] in eos else "length_or_other",
                   "generation_eos_token_ids": eos}
            write_new_json(out / (path + "-" + case["case_id"] + ".json"), row)
            records.append(row)

    probe(model, "A_adapter")
    if original:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            merged_dir, torch_dtype=torch.float16, attn_implementation="sdpa", **common).to("cuda")
    else:
        model = model.merge_and_unload(safe_merge=True)
    probe(model, "B_merged")
    if not original:
        model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(merged_dir)
        for name in ("README.md", "LICENSE"):
            source = snapshot / name
            if source.is_file() and not (merged_dir / name).exists():
                (merged_dir / name).write_bytes(source.read_bytes())
        if not (merged_dir / "LICENSE").exists():
            license_path = manifest.parent / approval["license"]["text_file"]
            (merged_dir / "LICENSE").write_bytes(license_path.read_bytes())
    write_new_json(out / "HF_DIAGNOSTIC.json", {
        "origin": origin, "reproduction_attempts": 0 if original else 1,
        "reproduction_optimizer_steps": len(losses), "losses": losses, "records": records,
        "tokenizer": metadata, "adapter": str(adapter), "merged": str(merged_dir),
        "adapter_files": {p.name: file_sha256(p) for p in adapter.iterdir() if p.is_file()},
        "merged_files": {p.name: file_sha256(p) for p in merged_dir.iterdir() if p.is_file()},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "selected": False,
        "python": platform.python_version(), "torch_cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "peft", "safetensors", "accelerate")},
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("params", "code", "snapshot", "slot", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()

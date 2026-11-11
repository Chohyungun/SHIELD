"""두 생성 후보에 공통 합성 2-step LoRA→병합을 수행하는 Colab 전용 진입점.

실행 예산은 부모 프로세스 timeout으로 제한한다. 원본은 사전 수신 receipt로 검증하며
이 모듈은 가중치를 다운로드하지 않는다. 본학습·평가 자료는 읽지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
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
from llm.gate_data import cases, messages, score, supervised_tokens


def lora_targets(names: list[str], *, vl: bool) -> list[str]:
    prefix = r"model\.language_model\.layers\." if vl else r"model\.layers\."
    pattern = prefix + r"\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    selected = [n for n in names if re.fullmatch(pattern, n)]
    if not selected:
        raise GateError("언어 블록 LoRA 대상이 없음: 이름을 추측하여 vision에 적용하지 않음")
    return selected


def _offline() -> None:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run_worker(args) -> None:
    approval = load_approval(args.approval, args.sha256)
    if approval["purpose"] != "generation_smoke":
        raise GateError("임베딩 모델에는 SFT를 적용하지 않음")
    load_slot(args.slot, args.slot_sha256)
    root = require_colab_root(args.snapshot)
    out = require_colab_root(args.out)
    verify_snapshot(root, approval, args.sha256)
    out.mkdir(parents=True, exist_ok=False)
    _offline()
    # 승인·환경·receipt 확인 뒤에만 학습 의존성 import.
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Qwen3VLForConditionalGeneration,
    )

    if not torch.cuda.is_available():
        raise GateError("이 smoke는 승인된 작은 Colab GPU가 필요함")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory > 25 * 1024**3:
        raise GateError("25 GiB 초과 GPU는 작은 smoke 슬롯 범위 밖")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    vl = approval["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    common = {"local_files_only": True, "trust_remote_code": False}
    template = tokenizer = AutoTokenizer.from_pretrained(root, **common)
    if vl:
        if not tokenizer.chat_template:
            chat = json.loads((root / "chat_template.json").read_text())
            tokenizer.chat_template = chat["chat_template"] if isinstance(chat, dict) else chat
        cls = Qwen3VLForConditionalGeneration
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(root, torch_dtype=dtype, attn_implementation="sdpa", **common)
    model.to("cuda")
    model.config.use_cache = False

    def render(case, with_answer=False):
        return template.apply_chat_template(
            messages(case, vl, answer=with_answer), tokenize=False,
            add_generation_prompt=not with_answer, enable_thinking=False,
        )

    def probe(current):
        current.eval()
        rows = []
        for case in cases("probe"):
            prompt = render(case)
            encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
            if encoded.input_ids.shape[1] + 256 > 2048:
                raise GateError("probe 토큰 예산 초과")
            with torch.inference_mode():
                result = current.generate(**encoded, do_sample=False, max_new_tokens=256,
                                          use_cache=True, pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(result[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
            rows.append({"case_id": case["case_id"], "prompt": prompt, "raw": raw,
                         "score": score(raw, case)})
        return rows

    baseline = probe(model)
    targets = lora_targets([n for n, _ in model.named_modules()], vl=vl)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets,
        bias="none", task_type="CAUSAL_LM",
    ))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("visual" in n or "lora_" not in n for n in trainable):
        raise GateError("언어 LoRA 외 학습 가중치가 존재함")
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    losses = []
    model.train()
    for case in cases("train")[:2]:
        row = supervised_tokens(tokenizer, render(case), render(case, True), 512)
        batch = {key: torch.tensor([value], device="cuda") for key, value in row.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise GateError("smoke loss가 유한하지 않음")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    adapter = out / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    optimizer_state = out / "optimizer.pt"
    torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "completed_steps": 2}, optimizer_state)
    tuned = probe(model)
    # 같은 비양자화 원본에 학습한 adapter를 병합한다.
    merged = model.merge_and_unload(safe_merge=True)
    merged.eval()
    after_merge = probe(merged)
    merged_dir = out / "merged"
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    template.save_pretrained(merged_dir)
    # 원문 고지와 라이선스를 파생 산출물에도 보존한다.
    for name in ("README.md", "LICENSE"):
        source = root / name
        if source.is_file() and not (merged_dir / name).exists():
            (merged_dir / name).write_bytes(source.read_bytes())
    license_path = args.approval.parent / approval["license"]["text_file"]
    if not (merged_dir / "LICENSE").exists():
        (merged_dir / "LICENSE").write_bytes(license_path.read_bytes())
    report = {
        "schema_version": "nova508.llm.synthetic-smoke.v1",
        "scope": "synthetic_2_steps_not_formal_sft_not_phone_measurement",
        "time_utc": datetime.now(UTC).isoformat(), "model_id": approval["model_id"],
        "revision": approval["revision"], "approval_sha256": args.sha256,
        "snapshot_receipt_sha256": file_sha256(root / "RECEIPT.json"),
        "fixture_sha256": hashlib.sha256(json.dumps(cases("train") + cases("probe"),
                            ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "gpu": gpu.name, "dtype": str(dtype), "seed": 0, "optimizer_steps": 2,
        "trainable_parameters": trainable_count,
        "targets": targets, "losses": losses,
        "wall_seconds": time.monotonic() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "python": platform.python_version(),
        "packages": {n: importlib.metadata.version(n)
                     for n in ("torch", "transformers", "peft", "safetensors")},
        "baseline": baseline, "tuned": tuned, "merged": after_merge,
        "adapter_files": {p.name: file_sha256(p) for p in adapter.iterdir() if p.is_file()},
        "merged_files": {p.name: file_sha256(p) for p in merged_dir.iterdir() if p.is_file()},
        "optimizer_state_sha256": file_sha256(optimizer_state),
        "quantization": "not_run", "android": "not_run", "selected": False,
    }
    write_new_json(out / "SMOKE.json", report)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab 합성 2-step LoRA 기술 smoke")
    for name in ("approval", "snapshot", "out", "slot"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--slot-sha256", required=True)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return ap


def main() -> None:
    args = parser().parse_args()
    # 잘못된 장소·승인·슬롯은 무거운 import 전에 거부한다.
    load_approval(args.approval, args.sha256)
    slot = load_slot(args.slot, args.slot_sha256)
    require_colab_root(args.snapshot)
    require_colab_root(args.out)
    if args.worker:
        run_worker(args)
    else:
        command = [sys.executable, "-m", "llm.colab_smoke", *sys.argv[1:], "--worker"]
        subprocess.run(command, check=True, timeout=slot["gpu_budget_seconds"])


if __name__ == "__main__":
    main()

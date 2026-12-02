"""Training interventions for the fixed Report 6 LoRA comparison."""

from __future__ import annotations

import argparse
import random
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from llm.approval import GateError, write_new_json
from llm.colab_smoke import _offline
from llm.qwen35_text import lora_targets
from llm.report6_training import make_optimizer, prepare_lora, tiny_qwen_config, training_loss

DATASET_SHA = "8d42be0937399666d31036659018adf28537557a4d7b830f4be672dd655c415d"
ABLATION_GATE_SHA = "ecf47f3c9546bd2112e483ab155591d6f85edefd7e8f5ceabcd73626f3ff6303"
BASELINE_RUN = "formal-report6-v1-20261130a"
METHOD_RUNS = {"lora": BASELINE_RUN, "qlora": "ablation-qlora-20261130",
               "carlora": "ablation-carlora-20261130"}
BNB_PIN = "0.49.2"
CAR_MODES = ("identity", "int8_channel", "int4_block")
CAR_BLOCK = 256
CAR_GROUP = 32
CAR_TILE = 2**20


def car_schedule(steps: int) -> list[str]:
    rng = random.Random(0)
    return [rng.choice(CAR_MODES) for _ in range(steps)]


def car_roundtrip(master, target, mode: str) -> None:
    """One frozen matrix, written in bounded row tiles; every mode starts from the master."""
    import torch
    import torch.nn.functional as F

    if mode == "identity":
        target.copy_(master)
        return
    if mode not in CAR_MODES:
        raise GateError("Unknown CAR compression mode")
    with torch.no_grad():
        columns = master.size(1)
        rows_per_tile = max(1, CAR_TILE // columns)
        tiny = torch.finfo(torch.float32).tiny
        for offset in range(0, master.size(0), rows_per_tile):
            end = offset + rows_per_tile
            rows = master[offset:end].float()
            if mode == "int8_channel":
                scale = (rows.abs().amax(dim=1, keepdim=True) / 127).clamp_min(tiny)
                result = (rows / scale).round_().clamp_(-127, 127).mul_(scale)
            else:
                blocks = F.pad(rows, (0, -columns % CAR_BLOCK)).reshape(-1, CAR_BLOCK // CAR_GROUP, CAR_GROUP)
                minima, maxima = blocks.aminmax(dim=-1, keepdim=True)
                minima.clamp_(max=0)
                maxima.clamp_(min=0)
                scales = (maxima - minima) / 15
                super_scale = (scales.amax(dim=1, keepdim=True) / 63).clamp_min(tiny)
                super_min = ((-minima).amax(dim=1, keepdim=True) / 63).clamp_min(tiny)
                scales = (scales / super_scale).round_().clamp_(0, 63).mul_(super_scale).clamp_min_(tiny)
                minima = (-minima / super_min).round_().clamp_(0, 63).mul_(super_min).neg_()
                result = ((blocks - minima) / scales).round_().clamp_(0, 15).mul_(scales).add_(minima)
                result = result.reshape(rows.size(0), -1)[:, :columns]
            target[offset:end].copy_(result)


class FrozenCompression:
    def __init__(self, model, steps: int):
        self.schedule = car_schedule(steps)
        self.matrices = []
        self.skipped = []
        for name, value in model.named_parameters():
            if value.requires_grad:
                if "lora_" not in name:
                    raise GateError("Non-LoRA trainable weight in CAR")
            elif value.ndim == 2:
                self.matrices.append((name, value, value.detach().clone()))
            else:
                self.skipped.append(name)
        if not self.matrices:
            raise GateError("No frozen base matrices for CAR")
        self.current = "identity"

    def set_mode(self, mode: str) -> None:
        if mode != self.current:
            for _, weight, master in self.matrices:
                car_roundtrip(master, weight, mode)
            self.current = mode

    def receipt(self) -> dict:
        count = len(CAR_MODES)
        return {
            "label": "CAR-LoRA 방식 적용(직접 구현)", "sampling_seed": 0, "sampling_unit": "optimizer_step",
            "mode_probability": {mode: f"1/{count}" for mode in CAR_MODES},
            "schedule": self.schedule, "block": CAR_BLOCK, "affine_group": CAR_GROUP,
            "int8": "symmetric_per_output_channel", "int4": "affine_32_with_6bit_scale_and_min_per_256",
            "matrix_count": len(self.matrices), "excluded_nonmatrix_weights": self.skipped,
            "validation_base": "uncompressed", "merge_base": "original_bf16",
        }


def qlora_kwargs(device: str = "cuda") -> dict:
    import torch
    from transformers import BitsAndBytesConfig

    if version("bitsandbytes") != BNB_PIN:
        raise GateError("Pinned bitsandbytes version required")
    return {
        "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_use_double_quant=True,
                                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                                 bnb_4bit_quant_storage=torch.uint8),
        "device_map": {"": 0 if device == "cuda" else device},
    }


def qlora_inventory(model, *, linear_layers: int = 18, full_layers: int = 6) -> dict:
    import bitsandbytes as bnb
    import torch

    modules = dict(model.named_modules())
    targets = lora_targets(list(modules), linear_layers=linear_layers, full_layers=full_layers)
    quantized = [name for name, module in modules.items() if isinstance(module, bnb.nn.Linear4bit)]
    for name in quantized:
        module = modules[name]
        state = module.weight.quant_state
        if (state is None or state.quant_type != "nf4" or not state.nested
                or module.compute_dtype != torch.bfloat16):
            raise GateError(f"Invalid NF4/double quantization for {name}")
    missing = sorted(set(targets) - set(quantized))
    excluded = sorted(name for name, module in modules.items()
                      if isinstance(module, (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv1d))
                      and name not in quantized)
    skipped_weights = sorted(name for name, value in model.named_parameters()
                             if not isinstance(value, bnb.nn.Params4bit))
    return {"quantized_modules": quantized, "unquantized_modules": excluded,
            "unquantized_base_parameters": skipped_weights, "unquantized_lora_targets": missing,
            "lora_targets": len(targets), "linear_attention_4bit": sum(".linear_attn." in name for name in quantized),
            "compute_dtype": "bfloat16", "quantization": "NF4", "double_quantization": True,
            "merge_base": "original_bf16"}


def checked_qlora(model, out: Path, *, linear_layers: int = 18, full_layers: int = 6) -> dict:
    result = qlora_inventory(model, linear_layers=linear_layers, full_layers=full_layers)
    write_new_json(out, result)
    if not result["linear_attention_4bit"] or result["unquantized_lora_targets"]:
        raise GateError("QLoRA could not load all LoRA targets including linear attention in NF4")
    return result


def qlora_preflight(output: Path, *, device: str = "cuda") -> None:
    _offline()
    import torch
    from transformers import Qwen3_5ForCausalLM

    started = monotonic()
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
                             or "L4" not in torch.cuda.get_device_name(0)):
        raise GateError("NF4 preflight requires the assigned L4 CUDA BF16")
    torch.manual_seed(0)
    access = {"local_files_only": True, "trust_remote_code": False}
    with tempfile.TemporaryDirectory(prefix="nova508-qlora-tiny-") as temporary:
        Qwen3_5ForCausalLM(tiny_qwen_config()).save_pretrained(temporary, safe_serialization=True)
        model = Qwen3_5ForCausalLM.from_pretrained(temporary, **qlora_kwargs(device), dtype=torch.bfloat16,
                                                  attn_implementation="sdpa", **access)
    inventory = checked_qlora(model, output.with_name("NF4_TINY_INVENTORY.json"), linear_layers=1, full_layers=1)
    model, parameters, targets = prepare_lora(model, linear_layers=1, full_layers=1)
    model.train()
    ids = torch.arange(3, 27, device=device).unsqueeze(0)
    labels = ids.clone()
    labels[:, :12] = -100
    before = [weight.detach().clone() for weight in parameters]
    optimizer = make_optimizer(parameters)
    optimizer.zero_grad(set_to_none=True)
    loss = training_loss(model, {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)},
                         device, torch.bfloat16)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    if not any(not torch.equal(old, new) for old, new in zip(before, parameters, strict=True)):
        raise GateError("NF4 preflight did not update an adapter")
    write_new_json(output, {"device": device, "targets": len(targets),
                            "linear_attention_4bit": inventory["linear_attention_4bit"],
                            "bitsandbytes": BNB_PIN, "elapsed_seconds": monotonic() - started,
                            "loss": float(loss.detach())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlora-preflight", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    qlora_preflight(args.qlora_preflight, device=args.device)
    print("L1G_NF4_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    main()

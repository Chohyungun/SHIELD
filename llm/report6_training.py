"""Shared Qwen3.5 LoRA setup and the weight-free environment preflight."""

from __future__ import annotations

import argparse
import json
import re
import site
import sys
import tempfile
from contextlib import nullcontext
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from time import monotonic

from llm.approval import GateError, write_new_json
from llm.colab_smoke import _offline
from llm.qwen35_text import lora_targets

LORA_RANK = 16
MIN_CUDA_BYTES = 12 * 1024**3
UNUSED_KERNELS = ("torchao", "fla", "causal_conv1d")


def isolated_packages() -> dict[str, str]:
    prefix = Path(sys.prefix).resolve()
    if sys.prefix == sys.base_prefix or site.ENABLE_USER_SITE:
        raise GateError("시스템 및 사용자 패키지가 차단된 venv 필요")
    for entry in sys.path:
        path = Path(entry).resolve()
        if {"site-packages", "dist-packages"}.intersection(path.parts) and not path.is_relative_to(prefix):
            raise GateError(f"venv 밖 패키지 경로 노출: {path}")
    for name in UNUSED_KERNELS:
        if find_spec(name) is not None:
            raise GateError(f"사용하지 않는 선택 패키지가 노출됨: {name}")
    packages = {}
    for dist in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        origin = Path(dist.locate_file("")).resolve()
        if not origin.is_relative_to(prefix) or name in packages:
            raise GateError(f"venv 밖 패키지 또는 중복 설치: {name} ({origin})")
        packages[name] = dist.version
    return dict(sorted(packages.items()))


def checked_versions(packages: dict, names: tuple) -> dict:
    source = Path(__file__).with_name("requirements-report6-train.txt")
    pins = dict(line.split("==", 1) for line in source.read_text().splitlines()
                if "==" in line and not line.startswith("#"))
    versions = {name: packages.get(name) for name in names}
    if any(value is None or value.split("+")[0] != pins[name] for name, value in versions.items()):
        raise GateError(f"고정 학습 패키지 판본 불일치: {versions}")
    return versions


def prepare_lora(model, *, linear_layers: int = 18, full_layers: int = 6):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    targets = lora_targets([name for name, _ in model.named_modules()],
                           linear_layers=linear_layers, full_layers=full_layers)
    model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=32, lora_dropout=.05,
                                            target_modules=targets, task_type="CAUSAL_LM", bias="none"))
    parameters = [value for name, value in model.named_parameters() if value.requires_grad and "lora_" in name]
    if not parameters or len(parameters) != sum(value.requires_grad for value in model.parameters()):
        raise GateError("LoRA 이외의 학습 가중치 발견")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model, parameters, targets


def make_optimizer(parameters):
    from torch.optim import AdamW

    return AdamW(parameters, lr=2e-4, weight_decay=.01)


def training_loss(model, batch: dict, device: str, dtype):
    import torch

    with (torch.autocast(device, dtype=dtype) if device == "cuda" else nullcontext()):
        value = model(**batch).loss
    if not torch.isfinite(value):
        raise GateError("학습/검증 손실이 유한하지 않음")
    return value


def tiny_qwen_config():
    from transformers import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=256,
        eos_token_id=2, pad_token_id=0, tie_word_embeddings=True, use_cache=False,
        layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, rope_parameters={"rope_type": "default", "rope_theta": 10_000_000,
            "partial_rotary_factor": .25, "mrope_interleaved": True, "mrope_section": [1, 1, 2]},
    )
    config._attn_implementation = "sdpa"
    return config


def check_tiny_model(device: str, receipt: Path) -> dict:
    started = monotonic()
    _offline()
    packages = isolated_packages()
    write_new_json(receipt, {"python": sys.version.split()[0], "prefix": sys.prefix, "packages": packages})
    names = ("torch", "transformers", "tokenizers", "peft", "accelerate", "safetensors", "jinja2", "huggingface-hub")
    if device == "cuda":
        names += ("torchvision",)
    versions = checked_versions(packages, names)

    import accelerate
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

    if versions["accelerate"] != accelerate.__version__ or is_fast_path_available:
        raise GateError("Accelerate 또는 Qwen3.5 torch 경로 불일치")
    gpu = None
    if device == "cuda" and (torch.version.cuda != "12.8" or not torch.cuda.is_available()
                             or not torch.cuda.is_bf16_supported()):
        raise GateError("CUDA 12.8 및 BF16 Colab GPU 필요")
    if device == "cuda":
        import torchvision

        if torchvision.__version__ != versions["torchvision"] or torch.cuda.mem_get_info()[0] < MIN_CUDA_BYTES:
            raise GateError("CUDA torchvision 판본 불일치 또는 GPU 여유 12 GiB 미달")
        gpu = torch.cuda.get_device_name(0)
    if device == "cpu":
        torch.set_num_threads(2)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    config = tiny_qwen_config()

    def base():
        torch.manual_seed(0)
        return Qwen3_5ForCausalLM(config).to(device=device, dtype=dtype)

    model, parameters, targets = prepare_lora(base(), linear_layers=1, full_layers=1)
    model.train()
    ids = torch.arange(3, 27, device=device).unsqueeze(0)
    labels = ids.clone()
    labels[:, :12] = -100
    before = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}
    optimizer = make_optimizer(parameters)
    if device == "cuda":
        torch.cuda.synchronize()
    step_started = monotonic()
    optimizer.zero_grad(set_to_none=True)
    loss = training_loss(model, {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)},
                         device, dtype)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    if device == "cuda":
        torch.cuda.synchronize()
    step_seconds = monotonic() - step_started
    trained = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}
    if not any(not torch.equal(value, before[name]) for name, value in trained.items()):
        raise GateError("optimizer step에서 어댑터 갱신이 확인되지 않음")
    with tempfile.TemporaryDirectory(prefix="nova508-l1-tiny-adapter-") as work:
        adapter = Path(work) / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        restored = PeftModel.from_pretrained(base(), adapter, is_trainable=True, local_files_only=True)
        weights = get_peft_model_state_dict(restored)
        if trained.keys() != weights.keys() or any(not torch.equal(value, weights[name].detach().cpu())
                                                   for name, value in trained.items()):
            raise GateError("저장·재로드한 LoRA 어댑터 불일치")
        restored.merge_and_unload(safe_merge=True)
    return {"device": device, "gpu": gpu, "torch_cuda": torch.version.cuda, "python": sys.version.split()[0],
            "dtype": str(dtype), "layers": config.layer_types, "lora_targets": len(targets),
            "lora_rank": LORA_RANK, "packages": versions, "adapter_tensors": len(trained),
            "loss": float(loss.detach()), "step_seconds": round(step_seconds, 4),
            "elapsed_seconds": round(monotonic() - started, 3), "linear_attention": "torch_fallback"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--package-receipt", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    result = check_tiny_model(args.device, args.package_receipt)
    if args.result is not None:
        write_new_json(args.result, result)
    print("L1_TRAIN_PREFLIGHT " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

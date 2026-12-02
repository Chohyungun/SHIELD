"""Create a text-only HF snapshot from the pinned Qwen3.5-2B weight index."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

from llm.approval import GateError, write_new_json

PREFIX = "model.language_model."
TEXT_EOS = "<|endoftext|>"
TEXT_EOS_ID = 248044
CHAT_EOS = "<|im_end|>"
CHAT_EOS_ID = 248046
MAX_SHARD_BYTES = 512 * 1024**2
TOKENIZER_FILES = (
    "chat_template.jinja", "merges.txt", "tokenizer.json", "tokenizer_config.json",
    "vocab.json",
)
TOKENIZER_PROBES = (
    "도막떨어짐이 한 화면에 최대 2개 보입니다.",
    "The coating's adhesion depends on surface preparation.",
    "302 / 303, 0.872, 2026-11-30, −12.5",
    "  앞  사이\t 탭\u00a0뒤  ",
    "첫째 줄\n\nSecond line\r\n셋째 줄\n",
    "[doc_id p.N] [G01 p.12] [N01 p.24]",
    "Cafe\u0301, \u1100\u1161, Qwen3.5 APIResponse / 온도 20 °C",
    "<|im_start|>user\n질문<|im_end|>\n<|im_start|>assistant\n",
)
TARGET = re.compile(
    r"model\.layers\.\d+\.(?P<block>"
    r"self_attn\.(?:q|k|v|o)_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"mlp\.(?:gate|up|down)_proj)"
)


def text_layout(snapshot: Path) -> tuple[dict, dict[str, str]]:
    source = json.loads((snapshot / "config.json").read_bytes())
    config = source["text_config"].copy()
    layers = Counter(config["layer_types"])
    if (source["architectures"] != ["Qwen3_5ForConditionalGeneration"]
            or config["model_type"] != "qwen3_5_text"
            or config["num_hidden_layers"] != 24 or config["eos_token_id"] != TEXT_EOS_ID
            or config["tie_word_embeddings"] is not True
            or layers != {"linear_attention": 18, "full_attention": 6}):
        raise GateError("고정 Qwen3.5 텍스트 구조 불일치")
    inventory = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    kept = {name: file for name, file in inventory.items() if name.startswith(PREFIX)}
    omitted = set(inventory) - kept.keys()
    if (len(kept) != 320 or len(omitted) != 312
            or any(not name.startswith(("model.visual.", "mtp.")) for name in omitted)
            or any(Path(name).name != name or not name.endswith(".safetensors") for name in
                   kept.values())):
        raise GateError("고정 Qwen3.5 가중치 목록 불일치")
    config.update(architectures=["Qwen3_5ForCausalLM"], mtp_num_hidden_layers=0)
    return config, kept


def checked_token_ids(tokenizer, reference, value: str, where: str) -> list[int]:
    actual = tokenizer.encode(value, add_special_tokens=False)
    if reference is not None and actual != reference.encode(value, add_special_tokens=False).ids:
        raise GateError(f"Qwen3.5 원본과 학습 토큰 ID 불일치: {where}")
    return actual


def check_chat_tokenizer(tokenizer, snapshot: Path, diagnostic: Path):
    from tokenizers import Tokenizer

    config = json.loads((snapshot / "config.json").read_bytes())
    source = snapshot / "tokenizer.json"
    tokenizer_spec = json.loads(source.read_bytes())
    active = json.loads(tokenizer.backend_tokenizer.to_str())
    rules = ("normalizer", "pre_tokenizer")
    write_new_json(diagnostic, {
        "original": {name: tokenizer_spec.get(name) for name in rules},
        "training": {name: active.get(name) for name in rules},
        "different_fields": [name for name in rules if active.get(name) != tokenizer_spec.get(name)],
    })
    if config["eos_token_id"] != TEXT_EOS_ID:
        raise GateError("Qwen3.5 text config EOS 불일치")
    if ((tokenizer.eos_token, tokenizer.eos_token_id) != (CHAT_EOS, CHAT_EOS_ID)
            or (tokenizer.pad_token, tokenizer.pad_token_id) != (TEXT_EOS, TEXT_EOS_ID)
            or tokenizer.encode(CHAT_EOS, add_special_tokens=False) != [CHAT_EOS_ID]
            or tokenizer.encode(TEXT_EOS, add_special_tokens=False) != [TEXT_EOS_ID]):
        raise GateError("Qwen3.5 대화 EOS·PAD 매핑 불일치")
    reference = Tokenizer.from_file(str(source))
    for index, value in enumerate((*TOKENIZER_PROBES, CHAT_EOS, TEXT_EOS), 1):
        checked_token_ids(tokenizer, reference, value, f"probe:{index}")
    return reference


def copy_text_metadata(source: Path, output: Path, config: dict) -> None:
    write_new_json(output / "config.json", config)
    for name in (*TOKENIZER_FILES, "LICENSE", "README.md"):
        shutil.copyfile(source / name, output / name)


def check_gguf_tokens(path: Path) -> None:
    # Imported by the isolated conversion worker from the pinned llama.cpp checkout.
    from gguf import GGUFReader

    fields = GGUFReader(path).fields
    tokens = fields["tokenizer.ggml.tokens"]
    if (fields["tokenizer.ggml.eos_token_id"].contents() != CHAT_EOS_ID
            or fields["tokenizer.ggml.padding_token_id"].contents() != TEXT_EOS_ID
            or fields["tokenizer.ggml.add_eos_token"].contents() is not False
            or tokens.contents(CHAT_EOS_ID) != CHAT_EOS
            or tokens.contents(TEXT_EOS_ID) != TEXT_EOS):
        raise GateError(f"Qwen3.5 GGUF EOS·PAD 매핑 불일치: {path.name}")


def stage_snapshot(snapshot: Path, output: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    config, kept = text_layout(snapshot)
    output.mkdir()
    sizes = 0
    files = {}
    shard = {}
    shard_size = 0
    shard_index = 0

    def flush() -> None:
        nonlocal shard_index, shard_size
        if not shard:
            return
        shard_index += 1
        filename = f"model-text-{shard_index:05d}.safetensors"
        save_file(shard, output / filename, metadata={"format": "pt"})
        files.update(dict.fromkeys(shard, filename))
        shard.clear()
        shard_size = 0

    for filename in sorted(set(kept.values())):
        expected = sorted(name for name, source in kept.items() if source == filename)
        with safe_open(snapshot / filename, framework="pt", device="cpu") as source:
            for name in expected:
                tensor = source.get_tensor(name)
                size = tensor.numel() * tensor.element_size()
                if shard_size + size > MAX_SHARD_BYTES:
                    flush()
                shard["model." + name.removeprefix(PREFIX)] = tensor
                shard_size += size
                sizes += size
            flush()
    copy_text_metadata(snapshot, output, config)
    write_new_json(output / "model.safetensors.index.json",
                   {"metadata": {"total_size": sizes}, "weight_map": files})


def lora_targets(names: list[str], *, linear_layers: int = 18, full_layers: int = 6) -> list[str]:
    selected = [name for name in names if TARGET.fullmatch(name)]
    actual = Counter(name.split(".")[3] for name in selected)
    expected = {"self_attn": full_layers * 4, "linear_attn": linear_layers * 5,
                "mlp": (linear_layers + full_layers) * 3}
    if actual != expected:
        raise GateError("Qwen3.5 attention/DeltaNet/MLP의 LoRA 대상 수 불일치")
    return selected

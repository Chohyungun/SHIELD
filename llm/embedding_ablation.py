"""토큰과 pooling 조건을 한 가지씩 바꿔 비교한다. 실행에는 별도 승인이 필요하다."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from llm.approval import (
    GateError,
    file_sha256,
    load_approval,
    require_colab_root,
    verify_snapshot,
    write_new_json,
)
from llm.embedding_compare import REFERENCE_SHA, norm, pair, pinned_json, retrieval
from llm.runtime_io import captured_process, embedding_arguments, embedding_array

REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
RUNTIME = "cf659f240b232e15700b1721bbb43c1d973c52e9"
Q4 = "08fbd4cc048be9b4acf284b4caded20d0fe8a9422106a11e102a18d55d58896f"
VARIANTS = [
    {"name": "aligned", "tail": "hf_eos", "bos": False, "pooling": "last", "normalize": True, "prefix": True},
    {"name": "legacy_extra_eos", "tail": "double_eos", "bos": False, "pooling": "last", "normalize": True, "prefix": True},
    {"name": "mean", "tail": "hf_eos", "bos": False, "pooling": "mean", "normalize": True, "prefix": True},
    {"name": "cls", "tail": "hf_eos", "bos": False, "pooling": "cls", "normalize": True, "prefix": True},
    {"name": "raw", "tail": "hf_eos", "bos": False, "pooling": "last", "normalize": False, "prefix": True},
    {"name": "no_query_prefix", "tail": "hf_eos", "bos": False, "pooling": "last", "normalize": True, "prefix": False},
    {"name": "bos", "tail": "hf_eos", "bos": True, "pooling": "last", "normalize": True, "prefix": True},
    {"name": "native_eos_only", "tail": "native_eos", "bos": False, "pooling": "last", "normalize": True, "prefix": True},
]


def plan() -> dict:
    return {"schema": "nova508.llm.embedding-ablation-plan.v1", "status": "gate_pending_not_executed",
            "model_revision": REVISION, "runtime_revision": RUNTIME, "q4_sha256": Q4,
            "reference_sha256": REFERENCE_SHA, "variants": VARIANTS,
            "scope": "synthetic_one_query_two_docs_no_quality_claim",
            "native_invocations": 24, "hf_unique_forward_inputs": 13,
            "compute": "new_isolated_colab_cpu_vm", "gpu_seconds": 0,
            "wall_seconds": 3600, "downloads": False, "installs": False,
            "drive_access": False, "e01_runtime_access": False,
            "f16_bridge": "not_in_this_plan_residual_requires_new_gate"}


def inputs(tokenizer, reference: dict, variant: dict, index: int) -> tuple[str, list[int]]:
    text = reference["texts"][index]
    if index == 2 and not variant["prefix"]:
        prefix, separator, text = text.partition("\nQuery: ")
        if not separator or not prefix.startswith("Instruct: "):
            raise GateError("고정 합성 query prefix를 분리할 수 없음")
    row = tokenizer.encode(text, add_special_tokens=False)
    tail = {"hf_eos": [reference["eos_id"]], "double_eos": [reference["eos_id"], 151643],
            "native_eos": [151643]}[variant["tail"]]
    ids = ([151643] if variant["bos"] else []) + row + tail
    # native의 add_bos/EOS는 header override 한 곳에서만 처리한다.
    prompt_ids = row + ([reference["eos_id"]] if variant["tail"] != "native_eos" else [])
    return tokenizer.decode(prompt_ids, skip_special_tokens=False), ids


def native_arguments(binary: Path, model: Path, prompt: Path, variant: dict) -> list[str]:
    args = embedding_arguments(str(binary), str(model), str(prompt), gpu_layers=0)
    args[args.index("--pooling") + 1] = variant["pooling"]
    args[args.index("--embd-normalize") + 1] = "2" if variant["normalize"] else "-1"
    return [*args, "--flash-attn", "off", "--verbose-prompt", "--override-kv",
            "tokenizer.ggml.add_bos_token=bool:" + str(variant["bos"]).lower() +
            ",tokenizer.ggml.add_eos_token=bool:" + str(variant["tail"] != "hf_eos").lower()]


def input_ids_from_log(stderr: str) -> list[int]:
    count = re.findall(r"number of tokens in prompt = (\d+)", stderr)
    ids = [int(m[1]) for m in re.finditer(r"(?m)^[^\n]*?(?<![\d-])(-?\d+)[ \t]+-> '", stderr)]
    if len(count) != 1 or len(ids) != int(count[0]):
        raise GateError("native 입력 토큰 증거 누락")
    return ids


def validate_gate(gate: dict, *, code: Path, plan_sha256: str, assets_sha256: str) -> None:
    if (gate.get("schema") != "nova508.llm.embedding-ablation-gate.v1"
            or gate.get("approved") is not True or gate.get("e01_clearance") is not True
            or gate.get("isolated_new_cpu_vm") is not True
            or gate.get("plan_sha256") != plan_sha256
            or gate.get("assets_sha256") != assets_sha256):
        raise GateError("격리된 CPU 런타임에서 실행할 승인 JSON이 필요합니다. 승인 여부, E01 분리, 계획과 자산의 SHA-256을 확인하세요.")
    expires = datetime.fromisoformat(gate["expires_at"])
    if expires.tzinfo is None or datetime.now(UTC) >= expires:
        raise GateError("실행 게이트 만료")
    expected = ["llm/__init__.py", "llm/embedding_ablation.py", "llm/embedding_compare.py",
                "llm/approval.py", "llm/runtime_io.py"]
    if set(gate.get("code_sha256", {})) != set(expected):
        raise GateError("실행 코드 고정 목록 오류")
    for name, value in gate["code_sha256"].items():
        if file_sha256(code / name) != value:
            raise GateError("실행 코드 해시 불일치")


def run(args) -> None:
    root = require_colab_root(args.inputs)
    # E01 경로를 인수로 받을 수 없게 독립 VM의 고정 반입 위치만 받는다.
    if root != Path("/content/nova508_llm/embedding-1111a-input"):
        raise GateError("준비한 자산은 격리된 Colab CPU 런타임의 embedding-1111a-input 폴더에 두세요.")
    fixed = pinned_json(args.plan.parent, args.plan.name, args.plan_sha256)
    if fixed != plan():
        raise GateError("고정 ablation 계획 변경")
    gate = pinned_json(args.gate.parent, args.gate.name, args.gate_sha256)
    validate_gate(gate, code=Path(__file__).resolve().parent.parent,
                  plan_sha256=args.plan_sha256, assets_sha256=args.assets_sha256)
    assets = pinned_json(root, "ASSETS.json", args.assets_sha256)
    required = {"binary_sha256", "runtime_revision", "q4_sha256", "reference_sha256", "approval_sha256"}
    if (set(assets) != required or assets["runtime_revision"] != RUNTIME or assets["q4_sha256"] != Q4
            or assets["reference_sha256"] != REFERENCE_SHA):
        raise GateError("VM 반입 자산 목록/핀 불일치")
    binary, model = root / "llama-embedding", root / "model-Q4_K_M.gguf"
    for path, expected in ((binary, assets["binary_sha256"]), (model, Q4)):
        if path.is_symlink() or file_sha256(path) != expected:
            raise GateError("반입 바이너리/모델 해시 불일치")
    approval_path = root / "approvals/embedding06b.json"
    approval = load_approval(approval_path, assets["approval_sha256"])
    if approval["revision"] != REVISION or approval["purpose"] != "embedding":
        raise GateError("HF 원본 승인 revision 불일치")
    snapshot = root / "snapshot"
    verify_snapshot(snapshot, approval, assets["approval_sha256"])
    reference = pinned_json(root, "EMBEDDING_REFERENCE.json", REFERENCE_SHA)
    out = require_colab_root(args.out)
    if out.parent != Path("/content/nova508_llm") or not out.name.startswith("embedding-1111a-run-"):
        raise GateError("임베딩 비교 결과에는 같은 Colab 작업 루트 아래 새 embedding-1111a-run- 폴더를 지정하세요.")
    out.mkdir(exist_ok=False)
    write_new_json(out / "GATE.json", gate)
    write_new_json(out / "PLAN.json", fixed)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true", CUDA_VISIBLE_DEVICES="",
                      TOKENIZERS_PARALLELISM="false")
    started = time.monotonic()
    if sys.version_info[:2] != (3, 11):
        raise GateError("별도 Python 3.11 고정 환경 필요 (자동 설치 없음)")
    import gc

    import torch
    from transformers import AutoModel, AutoTokenizer

    for name, version in (("torch", "2.6.0"), ("transformers", "4.57.1"), ("safetensors", "0.6.2")):
        if importlib.metadata.version(name).split("+")[0] != version:
            raise GateError("고정 환경이 아님 (자동 설치 없음): " + name)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    hf = AutoModel.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                  torch_dtype=torch.float32, attn_implementation="sdpa").cpu().eval()
    if tokenizer.eos_token_id != reference["eos_id"]:
        raise GateError("HF tokenizer EOS 변경")
    records, hidden_cache = {}, {}
    for variant in VARIANTS:
        rows = []
        for index in range(3):
            prompt, ids = inputs(tokenizer, reference, variant, index)
            if variant["name"] == "aligned" and ids != reference["input_ids"][index]:
                raise GateError("HF 기준의 실제 입력 토큰 재현 실패")
            key = tuple(ids)
            if key not in hidden_cache:
                with torch.inference_mode():
                    tensor = torch.tensor([ids], dtype=torch.long)
                    hidden_cache[key] = hf(input_ids=tensor, attention_mask=torch.ones_like(tensor)).last_hidden_state[0]
            hidden = hidden_cache[key]
            if variant["pooling"] == "mean":
                pooled = hidden.mean(dim=0)
            else:
                pooled = hidden[-1 if variant["pooling"] == "last" else 0]
            vector = pooled.tolist()
            if variant["normalize"]:
                length = norm(vector)
                vector = [v / length for v in vector]
            rows.append({"input_ids": ids, "prompt": prompt, "hf_vector": vector})
        records[variant["name"]] = rows
    del hf, hidden_cache
    gc.collect()
    try:
        for variant in VARIANTS:
            for index, row in enumerate(records[variant["name"]]):
                name = variant["name"] + "-" + str(index)
                prompt = out / (name + ".prompt.txt")
                prompt.write_text(row.pop("prompt"))
                command = native_arguments(binary, model, prompt, variant)
                remaining = 3540 - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("ablation wall budget")
                process, stdout, stderr = captured_process(command, out, name, timeout=min(120, remaining))
                if process["returncode"] != 0:
                    raise GateError("native 실패: " + name)
                actual = input_ids_from_log(stderr)
                row["native_input_ids"] = actual
                if actual != row["input_ids"]:
                    write_new_json(out / "TOKEN_MISMATCH.json", {"name": name, **row})
                    raise GateError("입력 토큰 불일치: 뒤 요인을 해석하지 않음")
                row["native_vector"] = embedding_array(stdout)
        systems = {name: {kind: [row[kind + "_vector"] for row in rows] for kind in ("hf", "native")}
                   for name, rows in records.items()}
        summary = {"status": "synthetic_ablation_complete", "selected": False, "formal_sft": False,
                   "scope": fixed["scope"], "gpu_seconds": 0, "wall_seconds": time.monotonic() - started,
                   "hf_reference_reproduction": pair(reference["vectors"], systems["aligned"]["hf"]),
                   "pairs": {name: pair(s["hf"], s["native"]) for name, s in systems.items()},
                   "one_factor_vs_aligned": {name: {kind: pair(systems["aligned"][kind], s[kind])
                                                   for kind in ("hf", "native")}
                                             for name, s in systems.items() if name != "aligned"},
                   "rankings": {name: {kind: {"cosine": retrieval(m), "dot": retrieval(m, normalize=False)}
                                        for kind, m in s.items()} for name, s in systems.items()},
                   "residual": "Q4+backend not isolated; F16 bridge needs separate gate"}
        write_new_json(out / "RECORDS.json", records)
        write_new_json(out / "SUMMARY.json", summary)
    except BaseException as exc:
        write_new_json(out / "FAILED.json", {"error": type(exc).__name__, "message": str(exc), "selected": False})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("inputs", "plan", "gate", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("plan", "gate", "assets"):
        parser.add_argument("--" + name + "-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

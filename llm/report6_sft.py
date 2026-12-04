"""승인된 입력으로 Report6을 LoRA 학습하고 병합한 뒤 GGUF로 변환한다.

`--config`에는 실행 설정을, `--sha256`에는 그 파일의 승인 지문을 넘긴다.
고정 소스와 승인 파일을 둘 위치는 llm/contracts/report6_v1/README.md에 있다.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from llm.android.build import checked_runtime
from llm.approval import (
    REPORT6_QWEN35_GATE,
    GateError,
    file_sha256,
    load_approval,
    verify_snapshot,
    write_new_json,
)
from llm.colab_smoke import _offline
from llm.quantize import conversion_commands
from llm.qwen35_text import (
    CHAT_EOS_ID,
    TEXT_EOS_ID,
    check_chat_tokenizer,
    checked_token_ids,
    stage_snapshot,
)
from llm.report6 import (
    FRAME_COUNT_PROFILE,
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_REVISION,
    SYSTEM,
    digest,
    json_bytes,
    render_qwen,
    sha,
    text,
)
from llm.report6_ablation_training import (
    ABLATION_GATE_SHA,
    BNB_PIN,
    DATASET_SHA,
    METHOD_RUNS,
    FrozenCompression,
    checked_qlora,
    qlora_kwargs,
)
from llm.report6_data import (
    FORMAL_AUTO_QA,
    FORMAL_QUEUE,
    L1F_GATE_SHA,
    QUOTAS,
    REHEARSAL_GATE_SHA,
    REHEARSAL_QUOTAS,
    RUN_E_SUMS_SHA,
    VAL_GRID_SHA,
    VAL_REPORT_SHA,
    VAL_SUBSET_SHA,
    rows_jsonl,
)
from llm.report6_snapshot import WORK_BYTES, select_snapshot
from llm.report6_training import (
    LORA_RANK,
    MIN_CUDA_BYTES,
    checked_versions,
    isolated_packages,
    make_optimizer,
    prepare_lora,
    training_loss,
)

GATE_SHA = "3752cfbb12402069d072e71f05f0796b863442fd6d7058be464d531ed7a0989c"
CONTRACT_SHA = "c83b5c384a5829e4a29ca781b77354a4c8742680434430774674cb3ff4a87ec0"
RUNS = Path("/content/nova508_l1")
ACCUMULATE = 16
CONTEXT = 2048
INPUT_TOKENS = 1536
OUTPUT_TOKENS = 512
PACKAGES = ("torch", "torchvision", "transformers", "tokenizers", "jinja2", "peft", "accelerate",
            "safetensors", "huggingface-hub")


def check_file(path: Path, expected: str) -> None:
    if not path.is_file() or path.is_symlink() or file_sha256(path) != sha(expected):
        raise GateError(f"파일 지문 불일치: {path.name}")


def verify_source(cfg: dict, root: Path, *, local_manifest: Path | None = None) -> None:
    # 오류와 로그의 L1은 이 Report6 학습 실행을 가리킨다.
    # 배포 묶음은 SOURCE_COMMIT을, Git 체크아웃은 수정되지 않은 HEAD를 확인한다.
    historical = root / "configs/llm/report6_cell_inputs.sha256"
    pins = local_manifest or historical
    check_file(pins, cfg["source_manifest_sha256"])
    lines = pins.read_text(encoding="utf-8").splitlines()
    if local_manifest is not None:
        required = [line.split("  ", 1)[1] for line in historical.read_text(encoding="utf-8").splitlines()]
        supplied = [line.split("  ", 1)[-1] for line in lines]
        if sorted(supplied) != sorted(required):
            raise GateError("로컬 소스 목록에는 기존 필수 경로를 각각 한 번씩 지정하세요.")
    for line in lines:
        expected, name = line.split("  ", 1)
        check_file(root / name, expected)
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=root, text=True)
        if dirty:
            raise GateError("고정 소스의 추적 파일이 변경됐습니다. 승인된 소스 체크아웃을 지정하세요.")
    else:
        commit = (root / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()
    if commit != cfg["source_commit"] or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise GateError("실행 설정의 source_commit과 체크아웃의 커밋 또는 SOURCE_COMMIT이 다릅니다.")


def fit_row(tokenizer, row: dict, *, reference=None, location: str = "row") -> dict:
    if row["messages"][0] != {"role": "system", "content": SYSTEM}:
        raise GateError("동결 프롬프트의 system 문장 불일치")
    prefix = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    if prefix != render_qwen(row["messages"]):
        raise GateError("Colab 토크나이저와 폰 프롬프트 판본 불일치")
    # Mask the empty think block with the prefix. Supervise the assistant turn terminator.
    before = checked_token_ids(tokenizer, reference, prefix, f"{location}:prompt")
    answer = json_bytes(row["answer"]).decode("utf-8")
    response = checked_token_ids(tokenizer, reference, answer, f"{location}:answer")
    if reference is not None:
        completed = tokenizer.apply_chat_template(
            [*row["messages"], {"role": "assistant", "content": answer}], tokenize=False,
            add_generation_prompt=False, enable_thinking=False,
        )
        if completed != prefix + answer + "<|im_end|>\n":
            raise GateError(f"Qwen3.5 완성 턴과 대화 EOS 불일치: {location}")
    response.append(CHAT_EOS_ID)
    if (not 1 < len(response) <= OUTPUT_TOKENS or len(before) > INPUT_TOKENS
            or len(before) + len(response) > CONTEXT):
        raise GateError("입력 1,536·정답 512 토큰 예산 초과")
    ids = before + response
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(before) + response}


def prepare_training_inputs(snapshot: Path, data: dict, diagnostic: Path) -> tuple:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, fix_mistral_regex=False, local_files_only=True,
                                              trust_remote_code=False)
    reference = check_chat_tokenizer(tokenizer, snapshot, diagnostic)
    tokens = {split: [fit_row(tokenizer, row, reference=reference, location=f"{split}:{index}")
                      for index, row in enumerate(rows, 1)] for split, rows in data.items()}
    return tokenizer, tokens


def dataset_mode(cfg: dict, dataset: dict) -> tuple[bool, int, dict]:
    if dataset["schema"] == "nova508.report6.rehearsal-dataset.v1":
        val = dataset["val_aggregate"]
        sources = dataset["source_audit"]
        if (dataset["rehearsal"] is not True or not cfg["run_id"].startswith("rehearsal-")
                or dataset["epochs"] not in (1, 2)
                or dataset["authorization_sha256"] != REHEARSAL_GATE_SHA
                or dataset["allowed_use"] != "internal_rehearsal_sft_q4_phone_connection"
                or set(dataset["excluded_uses"]) != {"formal_sft", "rq3", "presentation_metrics",
                                                     "live_report"}
                or dataset["knowledge_review"] != "unreviewed_candidates"
                or val["split"] != "val" or val["grid_sha256"] != VAL_GRID_SHA
                or val["report_sha256"] != VAL_REPORT_SHA
                or val["subset_complete_sha256"] != VAL_SUBSET_SHA
                or sources["referenced_source_count"] != 0 or sources["vlm_077_rows"] != 0):
            raise GateError("리허설 승인·데이터 출처·실행 ID 불일치")
        return True, dataset["epochs"], REHEARSAL_QUOTAS
    if (dataset["schema"] != "nova508.report6.dataset.v1"
            or dataset.get("rehearsal", False) is not False or cfg["run_id"].startswith("rehearsal-")):
        raise GateError("정식 데이터와 리허설을 혼용할 수 없음")
    for field in ("qa_review_sha256", "kb_sha256", "permissions_sha256",
                  "protected_inventory_sha256", "sealed_sha256"):
        sha(dataset[field])
    if dataset.get("qa_policy") == FORMAL_AUTO_QA:
        if (cfg.get("queue_slot") != FORMAL_QUEUE or cfg.get("rehearsal_receipt_sha256") != RUN_E_SUMS_SHA
                or dataset.get("authorization_sha256") != L1F_GATE_SHA
                or dataset.get("auto_qa_authorized") is not True
                or dataset.get("prompt_profile") != FRAME_COUNT_PROFILE
                or dataset.get("knowledge_review") != "automatic_q2b_v1"
                or dataset.get("knowledge_rows") not in (83, 88)
                or dataset.get("source_audit", {}).get("referenced_source_count") != 0
                or dataset.get("source_audit", {}).get("vlm_077_rows") != 0
                or set(dataset.get("automatic_qa", {})) != set(QUOTAS)):
            raise GateError("정식 v1 자동 채점 승인 및 run e 완료 지문 필요")
        for split, quota in QUOTAS.items():
            audit = dataset["automatic_qa"][split]
            if sum(quota.values()) != audit["rows"] or audit["rows"] != audit["passed"]:
                raise GateError("정식 v1 자동 QA 전수 통과 필요")
            sha(audit["score_sha256"])
        return False, 3, QUOTAS
    if cfg.get("queue_slot") != "74e7_after_H2" or cfg.get("h2_finished") is not True:
        raise GateError("정식 SFT는 사전 점검 완료 확인 필요")
    for split in ("train", "validation", "sealed"):
        if dataset["secondary_review_counts"].get(split, 0) * 5 < sum(QUOTAS[split].values()):
            raise GateError("QA 2차 검수 부족")
    return False, 3, QUOTAS


def checked_training_inputs(cfg: dict, root: Path) -> tuple[dict, dict, dict]:
    if (cfg.get("gate_sha256") != GATE_SHA or cfg.get("contract_sha256") != CONTRACT_SHA
            or cfg.get("model_approval_gate_sha256") != REPORT6_QWEN35_GATE):
        raise GateError("실행 승인, 보고서 공통 계약, 모델 승인 지문 중 하나가 다릅니다. 실행 설정의 세 SHA-256을 확인하세요.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", cfg.get("run_id", "")):
        raise GateError("유효한 새 실행 ID 필요")
    dataset_path = Path(cfg["dataset_manifest"])
    check_file(dataset_path, cfg["dataset_sha256"])
    dataset = json.loads(dataset_path.read_text())
    rehearsal, epochs, quotas = dataset_mode(cfg, dataset)
    if (dataset["counts"] != quotas
            or set(dataset["files"]) != {"train.jsonl", "validation.jsonl"}
            or dataset["source_audit"]["overlaps"] != {"silo_test": 0, "common_holdout": 0}):
        raise GateError("승인 데이터·보호 원천 대조가 필요")
    data = {}
    all_families, all_ids = set(), set()
    for split in ("train", "validation"):
        name = split + ".jsonl"
        path = dataset_path.parent / name
        check_file(path, dataset["files"][name])
        rows = rows_jsonl(path)
        if (Counter(row["kind"] for row in rows) != quotas[split]
                or any(row.get("rehearsal", False) is not rehearsal for row in rows)):
            raise GateError(f"{split} 수량 또는 행별 리허설 표지 오류")
        all_families.update(sha(r["family_id"]) for r in rows)
        all_ids.update(sha(r["qa_id"]) for r in rows)
        data[split] = rows
    total = len(data["train"]) + len(data["validation"])
    if len(all_families) != total or len(all_ids) != total:
        raise GateError("학습·검증 가족 또는 문항 중복")

    manifest = root / "configs/llm/approvals/text35_2b.json"
    model = load_approval(manifest, cfg["base_approval_sha256"])
    if (model["model_id"], model["revision"]) != (MODEL_ID, MODEL_REVISION):
        raise GateError("L1 생성 원본이 아님")
    return dict(dataset, rehearsal=rehearsal, epochs=epochs), data, model


def preflight(cfg: dict, root: Path, *, work_root: Path | None = None) -> tuple[dict, dict, dict, dict, dict]:
    local = work_root is not None
    if sys.platform != "linux" or (not local and not os.environ.get("COLAB_RELEASE_TAG")):
        raise GateError("Linux CUDA worker가 필요합니다. 터미널에서는 --work-root를 지정하세요.")
    work_root = work_root or RUNS.parent
    if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
        raise GateError("L1 학습 worker는 Python 3.11~3.13 필요")
    dataset, data, model = checked_training_inputs(cfg, root)
    if "ablation_method" in cfg:
        method = cfg["ablation_method"]
        if (method not in ("qlora", "carlora") or cfg["run_id"] != METHOD_RUNS[method]
                or cfg.get("ablation_authorization_sha256") != ABLATION_GATE_SHA
                or cfg["dataset_sha256"] != DATASET_SHA or dataset["epochs"] != 3
                or dataset.get("qa_policy") != FORMAL_AUTO_QA):
            raise GateError("Expected the specified adapter method and formal training/validation data")
        if local:
            cache = Path(cfg["separate_base_cache"]).resolve()
            if (cache == work_root or not cache.is_relative_to(work_root)
                    or not cache.parent.is_dir() or cache.parent.stat().st_dev != work_root.stat().st_dev):
                raise GateError("The separate base cache must use the local work filesystem")
    if dataset.get("qa_policy") == FORMAL_AUTO_QA:
        receipt = Path(cfg["rehearsal_receipt"])
        if not receipt.resolve().is_relative_to(work_root):
            raise GateError("지정한 작업 루트 안의 run e 완료 원장 필요")
        check_file(receipt, RUN_E_SUMS_SHA)
    if dataset["rehearsal"] or "snapshot_receipt" in cfg:
        snapshot = Path(cfg["snapshot"])
        if not snapshot.resolve().is_relative_to(work_root):
            raise GateError("지정한 작업 루트 안의 로컬 snapshot 필요")
        selected = Path(cfg["snapshot_receipt"]) if "snapshot_receipt" in cfg else None
        if selected is not None and not selected.resolve().is_relative_to(work_root):
            raise GateError("지정한 작업 루트 안의 로컬 snapshot receipt 필요")
        check_file(selected or snapshot / "RECEIPT.json", cfg["snapshot_receipt_sha256"])
        verify_snapshot(snapshot, model, cfg["base_approval_sha256"], receipt_path=selected)
    runtime = checked_runtime(root / "configs/llm/approvals/runtime_report6_qwen35.json",
                              cfg["runtime_approval_sha256"], Path(cfg["runtime_source"]),
                              gate_sha256=REPORT6_QWEN35_GATE)
    if runtime["revision"] != RUNTIME_REVISION:
        raise GateError("L1 runtime revision 불일치")
    check_file(Path(cfg["quantizer"]), cfg["quantizer_sha256"])
    if not os.access(cfg["quantizer"], os.X_OK) or not os.access(cfg["converter_python"], os.X_OK):
        raise GateError("변환 실행 환경이 없음")
    packages = isolated_packages()
    versions = checked_versions(packages, PACKAGES)
    if cfg.get("ablation_method") == "qlora":
        receipt = Path(cfg["nf4_preflight"])
        check_file(receipt, cfg["nf4_preflight_sha256"])
        probe = json.loads(receipt.read_bytes())
        if (not receipt.resolve().is_relative_to(work_root) or probe["device"] != "cuda"
                or probe["bitsandbytes"] != BNB_PIN or packages.get("bitsandbytes") != BNB_PIN
                or probe["targets"] != 15 or probe["linear_attention_4bit"] != 5
                or probe["elapsed_seconds"] >= 60):
            raise GateError("The 60-second pinned L4 NF4 preflight is required")
        versions["bitsandbytes"] = BNB_PIN
    budget = cfg["budget_seconds"]
    if type(budget) is not int or not 1 <= budget <= 14400:
        raise GateError("학습 실행 시간을 budget_seconds에 1~14400초로 지정하세요.")
    if shutil.disk_usage(work_root).free < WORK_BYTES:
        raise GateError("변환 작업 여유 20 GiB 필요")
    return dataset, data, versions, model, packages


def train(cfg: dict, out: Path, snapshot: Path, data: dict, metadata: dict,
          versions: dict, *, snapshot_receipt_sha256: str, deadline: float) -> dict:
    import torch
    from transformers import Qwen3_5ForCausalLM, get_cosine_schedule_with_warmup
    from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

    if not torch.cuda.is_available():
        raise GateError("보고서 학습에는 CUDA를 사용할 수 있는 Linux GPU가 필요합니다.")
    free, total = torch.cuda.mem_get_info()
    print(f"L1_GPU {torch.cuda.get_device_name(0)} free={free / 1024**3:.2f} GiB "
          f"total={total / 1024**3:.2f} GiB bf16={torch.cuda.is_bf16_supported()}", flush=True)
    if free < MIN_CUDA_BYTES:
        raise GateError("GPU 여유 12 GiB 미달")
    method = cfg.get("ablation_method")
    if method and ("L4" not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported()):
        raise GateError("Adapter comparison requires L4 with BF16")
    access = {"local_files_only": True, "trust_remote_code": False}
    # 전체 입력의 토큰 경계를 점검한 다음 모델을 메모리에 올린다.
    tokenizer, tokens = prepare_training_inputs(snapshot, data, out / "TOKENIZER_RULES.json")
    print(f"L1_TOKENIZER_READY chat_eos={CHAT_EOS_ID} text_eos={TEXT_EOS_ID} "
          f"train={len(tokens['train'])} validation={len(tokens['validation'])}", flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, loaded = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, dtype=dtype, attn_implementation="sdpa", output_loading_info=True, **access,
        **(qlora_kwargs() if method == "qlora" else {}),
    )
    if (set(loaded.get("missing_keys", ())) - {"lm_head.weight"}
            or any(loaded.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs"))
            or model.config.eos_token_id != TEXT_EOS_ID
            or not model.config.tie_word_embeddings
            or model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()):
        raise GateError("Qwen3.5 텍스트 가중치 로드 결과 불일치")
    if method == "qlora":
        checked_qlora(model, out / "NF4_INVENTORY.json")
    else:
        model.to("cuda")
    model, parameters, targets = prepare_lora(model)
    trainable_count, total_parameters = model.get_nb_trainable_parameters()
    optimizer = make_optimizer(parameters)
    total_epochs = metadata["epochs"]
    planned_steps = math.ceil(len(tokens["train"]) / ACCUMULATE) * total_epochs
    compression = FrozenCompression(model, planned_steps) if method == "carlora" else None
    if compression is not None:
        write_new_json(out / "CAR_COMPRESSION.json", compression.receipt())
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(.03 * planned_steps),
                                                planned_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=256)
    train_started = monotonic()
    step = examples = token_count = 0
    epochs = []
    step_timings = []
    train_seconds = validation_seconds = 0.0
    validation_examples = 0
    linear_attention = "fast" if is_fast_path_available else "torch_fallback"

    def loss(row):
        batch = {key: torch.tensor([value], device="cuda") for key, value in row.items()}
        return training_loss(model, batch, "cuda", dtype)

    def answer_tokens(row):
        return sum(v != -100 for v in row["labels"])

    def checkpoint(epoch, next_offset, order):
        checkpoint_dir = (out / "checkpoints" / f"step-{step:03d}")
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(checkpoint_dir / "adapter", safe_serialization=True)
        torch.save({
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(), "epoch": epoch,
            "next_offset": next_offset, "sampler_order": order,
            "dataset_sha256": cfg["dataset_sha256"], "run_config_sha256": digest(cfg),
            "step": step,
        }, checkpoint_dir / "training-state.pt")

    for epoch in range(total_epochs):
        model.train()
        order = list(range(len(tokens["train"])))
        random.Random(epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_tokens = 0
        for start in range(0, len(order), ACCUMULATE):
            if monotonic() >= deadline:
                raise GateError("배정 시간 종료")
            sample = [tokens["train"][i] for i in order[start:start + ACCUMULATE]]
            count = sum(answer_tokens(row) for row in sample)
            torch.cuda.synchronize()
            started = monotonic()
            mode = compression.schedule[step] if compression is not None else method or "lora"
            compression_seconds = 0.0
            if compression is not None:
                compression.set_mode(mode)
                torch.cuda.synchronize()
                compression_seconds = monotonic() - started
            optimizer.zero_grad(set_to_none=True)
            for row in sample:
                size = answer_tokens(row)
                value = loss(row)
                epoch_loss += float(value.detach()) * size
                scaler.scale(value * (size / count)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            torch.cuda.synchronize()
            seconds = monotonic() - started
            train_seconds += seconds
            step += 1
            examples += len(sample)
            epoch_tokens += count
            token_count += count
            input_tokens = sum(len(row["input_ids"]) for row in sample)
            step_timings.append({"step": step, "examples": len(sample), "tokens": input_tokens,
                                 "seconds": round(seconds, 4)})
            if method:
                step_timings[-1]["compression"] = mode
            if compression is not None:
                step_timings[-1]["compression_seconds"] = round(compression_seconds, 4)
            print(f"L1_STEP_TIMING step={step}/{planned_steps} examples={len(sample)} tokens={input_tokens} "
                  f"seconds={seconds:.3f} linear_attention={linear_attention} "
                  f"formal_train_hours={3 * 525 * train_seconds / examples / 3600:.3f}", flush=True)
            if step % 25 == 0 or start + ACCUMULATE >= len(order):
                checkpoint(epoch, min(start + ACCUMULATE, len(order)), order)
            if step == 1 or step % 5 == 0:
                eta = (monotonic() - train_started) / step * (planned_steps - step)
                print(f"L1 step {step}/{planned_steps}, 학습 남은 시간 약 {eta:.0f}초", flush=True)

        if compression is not None:
            compression.set_mode("identity")
        model.eval()
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = monotonic()
            validation_loss = 0.0
            validation_tokens = 0
            for row in tokens["validation"]:
                if monotonic() >= deadline:
                    raise GateError("검증 중 배정 시간 종료")
                count = answer_tokens(row)
                validation_loss += float(loss(row)) * count
                validation_tokens += count
            torch.cuda.synchronize()
            validation_seconds += monotonic() - started
            validation_examples += len(tokens["validation"])
        epochs.append({"epoch": epoch + 1, "train_loss": epoch_loss / epoch_tokens,
                       "val_loss": validation_loss / validation_tokens})

    formal_hours = (3 * 525 * train_seconds / examples + 3 * 75 * validation_seconds / validation_examples) / 3600
    print(f"L1_FORMAL_ESTIMATE train_rows=525 validation_rows=75 epochs=3 "
          f"compute_hours={formal_hours:.3f}", flush=True)

    model.save_pretrained(out / "adapter", safe_serialization=True)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    del compression
    if method == "qlora":
        from peft import PeftModel

        del optimizer, scheduler, parameters, model
        gc.collect()
        torch.cuda.empty_cache()
        base = Qwen3_5ForCausalLM.from_pretrained(snapshot, dtype=dtype, attn_implementation="sdpa", **access)
        merged = PeftModel.from_pretrained(base, out / "adapter", **access).merge_and_unload(safe_merge=True).eval()
    else:
        merged = model.merge_and_unload(safe_merge=True).cpu().eval()
    merged.config.use_cache = True
    merged.save_pretrained(out / "merged", safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(out / "merged")
    for name in ("LICENSE", "README.md"):
        shutil.copyfile(snapshot / name, out / "merged" / name)
    prompt = {"chat_template": tokenizer.chat_template, "system": SYSTEM, "thinking": False}
    if metadata.get("prompt_profile") == FRAME_COUNT_PROFILE:
        prompt["prompt_profile"] = FRAME_COUNT_PROFILE
    write_new_json(out / "PROMPT.json", prompt)
    report = {"schema": "nova508.report6.sft.v1", "sft_run_id": cfg["run_id"],
              "model_id": MODEL_ID, "revision": MODEL_REVISION, "dtype": str(dtype),
              "chat_eos_token_id": CHAT_EOS_ID, "text_eos_token_id": TEXT_EOS_ID,
              "fix_mistral_regex": False,
              "optimizer_steps": step, "processed_examples": examples,
              "supervised_tokens": token_count, "epoch_losses": epochs,
              "cuda": torch.cuda.get_device_name(0), "peak_allocated_bytes": allocated,
              "gpu_device_total_bytes": total,
              "peak_reserved_bytes": reserved, "wall_seconds": monotonic() - train_started,
              "packages": versions, "date_utc": datetime.now(UTC).isoformat(),
              "dataset_sha256": cfg["dataset_sha256"], "sealed_sha256": metadata.get("sealed_sha256"),
              "rehearsal": metadata["rehearsal"], "epochs": total_epochs,
              "prompt_template_sha": digest(prompt),
              "snapshot_receipt_sha256": snapshot_receipt_sha256,
              "sft_adapter_rank": LORA_RANK, "gate_sha256": GATE_SHA,
              "training_method": method or "lora", "trainable_parameters": trainable_count,
              "total_parameters": total_parameters, "trainable_percent": 100 * trainable_count / total_parameters,
              "lora_target_count": len(targets), "optimizer_step_seconds": train_seconds,
              "linear_attention": linear_attention, "optimizer_step_timings": step_timings,
              "validation_seconds": validation_seconds, "validation_examples": validation_examples,
              "formal_compute_estimate_hours": formal_hours,
              "model_approval_gate_sha256": REPORT6_QWEN35_GATE,
              "hf_architecture": "Qwen3_5ForCausalLM", "vision": "excluded", "mtp": "excluded",
              "source_commit": cfg["source_commit"]}
    if metadata.get("qa_policy") == FORMAL_AUTO_QA:
        report.update(prompt_profile=FRAME_COUNT_PROFILE, qa_policy=FORMAL_AUTO_QA,
                      qa_review_sha256=metadata["qa_review_sha256"],
                      rehearsal_receipt_sha256=cfg["rehearsal_receipt_sha256"])
    if method:
        report["ablation"] = {
            "authorization_sha256": ABLATION_GATE_SHA, "seed": 0, "rank": LORA_RANK, "alpha": 32,
            "dropout": .05, "accumulate": ACCUMULATE, "learning_rate": 2e-4,
            "schedule": "cosine", "warmup_optimizer_steps": math.ceil(.03 * planned_steps),
            "planned_optimizer_steps": planned_steps, "target_modules": targets,
        }
    write_new_json(out / "TRAINING.json", report)
    return report


def quantize(cfg: dict, out: Path, snapshot: Path, *, rehearsal: bool, deadline: float) -> dict:
    source = Path(cfg["runtime_source"])
    quantizer = Path(cfg["quantizer"])
    files = {}
    conversions = [(out / "merged", out / "gguf")]
    if not rehearsal and "ablation_method" not in cfg:
        conversions.append((snapshot, out / "baseline"))
    for model, output in conversions:
        output.mkdir(exist_ok=False)
        commands = conversion_commands(source, model, output, quantizer)
        commands[0][0] = cfg["converter_python"]
        commands[0].append("--no-mtp")
        for i, argv in enumerate(commands):
            time_left = deadline - monotonic()
            if time_left <= 0:
                raise GateError("GGUF 변환 전에 배정 시간 종료")
            with (output / f"stage-{i}.log").open("xb") as log:
                subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=min(1800, time_left))
        for path in sorted(output.glob("*.gguf")):
            time_left = deadline - monotonic()
            if time_left <= 0:
                raise GateError("GGUF 종료 토큰 확인 전에 배정 시간 종료")
            subprocess.run([cfg["converter_python"], "-c", (
                "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
                "from llm.qwen35_text import check_gguf_tokens; check_gguf_tokens(Path(sys.argv[2]))"
            ), str(source / "gguf-py"), str(path)], check=True, timeout=min(120, time_left))
            files[str(path.relative_to(out))] = {"sha256": file_sha256(path),
                                                 "bytes": path.stat().st_size}
    required = {f"{stage.name}/model-{quant}.gguf" for _, stage in conversions
                for quant in ("F16", "Q4_K_M")}
    if set(files) != required:
        raise GateError("GGUF 산출물 누락")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="승인된 RUN_CONFIG.json 경로")
    parser.add_argument("--sha256", required=True, help="RUN_CONFIG.json의 승인 SHA-256")
    parser.add_argument("--work-root", type=Path, help="Linux CUDA 터미널에서 사용할 기존 로컬 작업 루트")
    parser.add_argument("--source-manifest", type=Path,
                        help="새 로컬 소스의 승인된 SHA-256 목록. --work-root와 함께 사용")
    parser.add_argument("--check-only", action="store_true", help="학습 전 입력과 환경을 검사하고 종료")
    args = parser.parse_args()
    work_root = args.work_root.resolve(strict=True) if args.work_root else None
    if work_root is not None and not work_root.is_dir():
        parser.error("--work-root must be an existing directory")
    if args.source_manifest is not None and work_root is None:
        parser.error("--source-manifest requires --work-root")
    check_file(args.config, args.sha256)
    cfg = json.loads(args.config.read_text())
    root = Path(__file__).resolve().parents[1]
    verify_source(cfg, root, local_manifest=args.source_manifest)
    _offline()
    dataset, data, versions, model, packages = preflight(cfg, root, work_root=work_root)
    text(cfg["run_id"])
    base_snapshot = Path(cfg["snapshot"])
    local_options = {}
    if work_root is not None:
        base_snapshot = base_snapshot.resolve(strict=True)
        if not base_snapshot.is_dir() or not base_snapshot.is_relative_to(work_root):
            parser.error("snapshot must be a local directory in --work-root")
        local_options = {"model_home": base_snapshot.parent, "reuse_only": True}
    if args.check_only:
        import torch

        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < MIN_CUDA_BYTES:
            raise GateError("CUDA와 GPU 여유 12 GiB 필요")
        if cfg.get("ablation_method") and ("L4" not in torch.cuda.get_device_name(0)
                                          or not torch.cuda.is_bf16_supported()):
            raise GateError("Adapter comparison requires L4 with BF16")
        if not dataset["rehearsal"] and "snapshot_receipt" not in cfg:
            select_snapshot(base_snapshot, model, cfg["base_approval_sha256"],
                            deadline=monotonic() + cfg["budget_seconds"],
                            **{**local_options, "reuse_only": True})
        print(f"L1_PREFLIGHT_OK {cfg['run_id']}", flush=True)
        return
    runs = work_root / "runs" if work_root is not None else RUNS
    out = runs / cfg["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    deadline = monotonic() + cfg["budget_seconds"]
    (out / "RUN_CONFIG.json").write_bytes(args.config.read_bytes())
    package_receipt = out / "TRAIN_PACKAGES.json"
    write_new_json(package_receipt, {"python": sys.version.split()[0], "prefix": sys.prefix, "packages": packages})
    try:
        if "train_packages_sha256" in cfg:
            check_file(package_receipt, cfg["train_packages_sha256"])
        if cfg.get("ablation_method") == "qlora":
            shutil.copyfile(cfg["nf4_preflight"], out / "NF4_PREFLIGHT.json")
        if dataset["rehearsal"] or "snapshot_receipt" in cfg:
            snapshot_receipt_sha256 = cfg["snapshot_receipt_sha256"]
            if "snapshot_receipt" in cfg:
                shutil.copyfile(cfg["snapshot_receipt"], out / "SNAPSHOT.json")
        else:
            base_snapshot, receipt = select_snapshot(base_snapshot, model, cfg["base_approval_sha256"],
                                                     deadline=deadline, **local_options)
            receipt_path = out / "SNAPSHOT.json"
            write_new_json(receipt_path, receipt)
            snapshot_receipt_sha256 = file_sha256(receipt_path)
            print(f"L1_SNAPSHOT {receipt['selection']} {base_snapshot} {snapshot_receipt_sha256}", flush=True)
        with tempfile.TemporaryDirectory(prefix="qwen35-text-", dir=runs) as work:
            snapshot = Path(work) / "snapshot"
            stage_snapshot(base_snapshot, snapshot)
            train(cfg, out, snapshot, data, dataset, versions,
                  snapshot_receipt_sha256=snapshot_receipt_sha256, deadline=deadline)
            gc.collect()
            files = quantize(cfg, out, snapshot, rehearsal=dataset["rehearsal"], deadline=deadline)
            if "ablation_method" in cfg:
                from llm.report6_ablation_gguf import export_separate_assets

                files.update(export_separate_assets(cfg, out, snapshot, deadline, work_root=work_root))
        write_new_json(out / "QUANTIZATION.json", {
            "schema": "nova508.report6.quantization.v1", "runtime_revision": RUNTIME_REVISION,
            "quantization": "Q4_K_M", "files": files, "sft_run_id": cfg["run_id"],
            "model_id": MODEL_ID, "revision": MODEL_REVISION, "mmproj": False, "mtp": False,
            "gguf_eos_token_id": CHAT_EOS_ID, "phone_stop_token_ids": [TEXT_EOS_ID, CHAT_EOS_ID],
            "rehearsal": dataset["rehearsal"],
            "training_sha256": file_sha256(out / "TRAINING.json"),
            "quantizer_sha256": cfg["quantizer_sha256"], "validation_generation": "pending",
        })
        paths = sorted(path for path in out.rglob("*") if path.is_file())
        with (out / "SHA256SUMS").open("x", encoding="utf-8") as checksums:
            for path in paths:
                checksums.write(f"{file_sha256(path)}  {path.relative_to(out)}\n")
    except Exception as exc:
        write_new_json(out / "FAILED.json", {"error": type(exc).__name__, "detail": str(exc),
                                             "run_id": cfg["run_id"]})
        raise
    print(f"L1_DONE {out} {file_sha256(out / 'SHA256SUMS')}", flush=True)


if __name__ == "__main__":
    main()

"""승인 임베딩의 마지막 유효 토큰·L2 기준 벡터를 Colab에서 만든다."""

from __future__ import annotations

import argparse
import math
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
from llm.colab_smoke import _offline

TEXTS = [
    "합성 검사 A는 추가 자료 확인이 필요하다.",
    "합성 검사 B는 입력에 관찰 항목이 없다.",
    "Instruct: 한국어 합성 검사 질의에 답할 근거 문장을 검색한다.\nQuery: 검사 A의 추가 확인은?",
]


def last_token_pool(hidden, attention_mask):
    import torch

    if (hidden.ndim != 3 or attention_mask.shape != hidden.shape[:2]
            or not torch.all((attention_mask == 0) | (attention_mask == 1))
            or torch.any(attention_mask.sum(dim=1) == 0)):
        raise GateError("유효한 토큰 위치를 결정할 수 없음")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device) + 1
    last = (attention_mask * positions).max(dim=1).values - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def compare_vectors(reference: list[list[float]], candidate: list[list[float]]) -> dict:
    if len(reference) != len(TEXTS) or len(reference) != len(candidate):
        raise GateError("임베딩 행 수 불일치")
    cosines = []
    for left, right in zip(reference, candidate, strict=True):
        if len(left) != 1024 or len(right) != 1024:
            raise GateError("임베딩 차원 불일치")
        if not all(math.isfinite(x) for x in left + right):
            raise GateError("비유한 임베딩")
        nl, nr = math.sqrt(sum(x * x for x in left)), math.sqrt(sum(x * x for x in right))
        if not 0.999 <= nl <= 1.001 or not 0.999 <= nr <= 1.001:
            raise GateError("L2 정규화 불일치")
        cosines.append(sum(x * y for x, y in zip(left, right, strict=True)) / (nl * nr))
    ranks = []
    for matrix in (reference, candidate):
        ranks.append(sorted(range(2), key=lambda i: (-sum(
            x * y for x, y in zip(matrix[-1], matrix[i], strict=True)), i)))
    return {"cosines": cosines, "same_top1": ranks[0][0] == ranks[1][0],
            "scope": "synthetic_pooling_smoke_not_retrieval_evaluation"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab 임베딩 기준 벡터와 EOS 기록")
    for name in ("approval", "snapshot", "slot", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--slot-sha256", required=True)
    args = ap.parse_args()
    doc = load_approval(args.approval, args.sha256)
    if doc["purpose"] != "embedding":
        raise GateError("임베딩 승인 기록이 필요함")
    load_slot(args.slot, args.slot_sha256)
    snapshot = require_colab_root(args.snapshot)
    verify_snapshot(snapshot, doc, args.sha256)
    out = require_colab_root(args.out)
    out.mkdir(parents=True, exist_ok=False)
    _offline()
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                     torch_dtype=torch.float32, attn_implementation="sdpa")
    # 소수 합성 문장만 CPU에서 계산하며 GPU 본실험 자원을 점유하지 않는다.
    model.eval()
    vectors, ids, prompts = [], [], []
    for text in TEXTS:
        row = tokenizer.encode(text, add_special_tokens=False)
        if row[-1] != tokenizer.eos_token_id:
            row.append(tokenizer.eos_token_id)
        batch = {"input_ids": torch.tensor([row]), "attention_mask": torch.ones(1, len(row),
                                                                                dtype=torch.long)}
        with torch.inference_mode():
            output = model(**batch).last_hidden_state
            vector = torch.nn.functional.normalize(last_token_pool(output, batch["attention_mask"]),
                                                   p=2, dim=1)
        if vector.shape != (1, 1024):
            raise GateError("승인된 임베딩 차원과 다름")
        vectors.append(vector[0].tolist())
        ids.append(row)
        prompts.append(tokenizer.decode(row, skip_special_tokens=False))
    write_new_json(out / "EMBEDDING_REFERENCE.json", {
        "schema_version": "nova508.llm.embedding-reference.v1", "model_id": doc["model_id"],
        "revision": doc["revision"], "approval_sha256": args.sha256,
        "receipt_sha256": file_sha256(snapshot / "RECEIPT.json"), "texts": TEXTS,
        "prompts_with_eos": prompts, "input_ids": ids, "eos_id": tokenizer.eos_token_id,
        "vectors": vectors, "pooling": "last_non_padding_token", "normalize": "L2",
        "android_comparison": "not_run", "q4_comparison": "not_run",
    })


if __name__ == "__main__":
    main()

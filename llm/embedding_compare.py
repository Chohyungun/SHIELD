"""수집해 둔 합성 벡터와 토큰 기록을 비교한다."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json

REFERENCE_SHA = "dc1bcc30534b3ca892c6d2ced8572a430335e5543686ef8672911046c51bdfaf"
Q4_SHA = "1eeb0a7d25ea6aea2594a0e8f5075738fade2037c1463acabaa750b178f9af89"
ANDROID_SHA = "c86dac6ce244164af4f89dd11b160097823e392379028d799c71a9af9230d29e"


def pinned_json(root: Path, relative: str, expected: str) -> dict:
    path = root / relative
    if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve())
            or file_sha256(path) != expected):
        raise GateError("합성 입력 경로/고정 해시 불일치")
    return json.loads(path.read_text())


def norm(vector: list[float]) -> float:
    if not vector or not all(math.isfinite(v) for v in vector):
        raise GateError("빈 벡터/비유한 값")
    result = math.sqrt(math.fsum(v * v for v in vector))
    if result == 0:
        raise GateError("영벡터")
    return result


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise GateError("차원 불일치")
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / (norm(a) * norm(b))


def retrieval(matrix: list[list[float]], *, normalize: bool = True) -> dict:
    if len(matrix) < 2 or any(len(v) != len(matrix[0]) for v in matrix):
        raise GateError("문서+질의 행/차원 오류")
    for row in matrix:
        norm(row)
    query = matrix[-1]
    scores = [(cosine(doc, query) if normalize else
               math.fsum(x * y for x, y in zip(doc, query, strict=True))) for doc in matrix[:-1]]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return {"scores": scores, "ranking": order,
            "top1_margin": scores[order[0]] - scores[order[1]] if len(order) > 1 else None}


def rank_agreement(a: list[int], b: list[int]) -> dict:
    if (len(a) != len(b) or not a or set(a) != set(b) or len(set(a)) != len(a)):
        raise GateError("서로 다른 검색 후보 목록")
    agreement = {}
    for cutoff in range(1, len(a) + 1):
        left, right = a[:cutoff], b[:cutoff]
        agreement[f"top{cutoff}"] = {
            "overlap_fraction": len(set(left).intersection(right)) / cutoff,
            "ordered_match": left == right,
        }
    return agreement


def pair(a: list[list[float]], b: list[list[float]]) -> dict:
    if len(a) != len(b):
        raise GateError("벡터 행 수 불일치")
    return {"cosines": [cosine(x, y) for x, y in zip(a, b, strict=True)],
            "ranking_agreement": rank_agreement(retrieval(a)["ranking"], retrieval(b)["ranking"])}


def token_comparison(reference: dict, probe: dict) -> list[dict]:
    reference_ids = reference["input_ids"]
    probe_rows = probe["rows"]
    if len(reference_ids) != len(probe_rows):
        raise GateError("토크나이저 행 수 불일치")
    out = []
    for ids, row in zip(reference_ids, probe_rows, strict=True):
        variants = row["variants"]
        if (row.get("vocab_only") is not True or len(variants) != 3
                or [(v["add_special"], v["parse_special"]) for v in variants] !=
                [(True, True), (False, True), (False, False)]):
            raise GateError("어휘 전용 토큰 실험 조건 불일치")
        legacy_ids, manual_ids, literal_ids = (variant["input_ids"] for variant in variants)
        out.append({"hf_tokens": len(ids), "native_tokens": len(legacy_ids),
                    "native_tail": legacy_ids[-2:], "hf_eos_id": reference["eos_id"],
                    "native_eos_id": row["eos_id"], "native_add_bos": row["add_bos"],
                    "native_add_eos": row["add_eos"],
                    "same_ids_without_auto_special": manual_ids == ids,
                    "legacy_equals_hf_plus_native_eos": legacy_ids == ids + [row["eos_id"]],
                    "literal_special_token_ids_match": literal_ids == ids})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="기존 합성 임베딩 3행의 순위/토큰 차이만 계산")
    for name in ("smoke", "android", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    args = parser.parse_args()
    ref = pinned_json(args.smoke, "EMBEDDING_REFERENCE.json", REFERENCE_SHA)
    q4 = pinned_json(args.smoke, "embedding06b-EMBEDDING_Q4.json", Q4_SHA)
    android = pinned_json(args.android, "ANDROID_EMBEDDING.json", ANDROID_SHA)
    probe = pinned_json(args.tokenizer.parent, args.tokenizer.name, args.tokenizer_sha256)
    if q4["reference_sha256"] != REFERENCE_SHA or probe["reference_sha256"] != REFERENCE_SHA:
        raise GateError("서로 다른 HF 기준")
    matrices = {"hf": ref["vectors"], "colab_q4": q4["vectors"], "android_q4": android["vectors"]}
    if any(len(m) != 3 or any(len(v) != 1024 for v in m) for m in matrices.values()):
        raise GateError("기존 3행×1024 합성 임베딩만 허용")
    prompt_matches = [(args.android / f"embedding-{i}.prompt.txt").read_bytes() == text.encode()
                      for i, text in enumerate(ref["prompts_with_eos"])]
    result = {"scope": "one_synthetic_query_two_documents_not_retrieval_quality",
              "inputs_sha256": {"hf": REFERENCE_SHA, "colab_q4": Q4_SHA, "android_q4": ANDROID_SHA,
                                "tokenizer": file_sha256(args.tokenizer)},
              "pairs": {a + "_vs_" + b: pair(matrices[a], matrices[b])
                        for a, b in combinations(matrices, 2)},
              "systems": {name: {"norms": [norm(v) for v in m], "cosine": retrieval(m),
                                  "dot": retrieval(m, normalize=False),
                                  "renormalized_cosines": [cosine(v, [x / norm(v) for x in v]) for v in m]}
                          for name, m in matrices.items()},
              "tokens": token_comparison(ref, probe), "android_prompt_bytes_match_hf": prompt_matches,
              "selected": False, "formal_sft": False, "new_model_inference": False}
    write_new_json(args.out, result)


if __name__ == "__main__":
    main()

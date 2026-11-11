"""기술 smoke 전용 합성 사건. SFT 본학습·검증·평가 자료와 공유하지 않는다."""

from __future__ import annotations

import json

SYSTEM = (
    "검사 보고서 초안을 JSON 하나로 반환한다. 입력 observations와 event_id, hold를 그대로 "
    "보존한다. cause는 미상, action은 보류, status는 draft로 쓴다. evidence_ids에는 입력의 "
    "근거 ID만 쓴다. 결함 판정·규격 판정·원인 확정·두께 추정은 하지 않는다."
)


def cases(split: str) -> list[dict]:
    if split not in ("train", "probe"):
        raise ValueError("기술 smoke에는 train/probe만 허용")
    offset = 0 if split == "train" else 20
    out = []
    for i in range(4):
        event = {
            "event_id": f"SYN-{split}-{i}",
            "observations": [{"class_id": 9003 + i % 2, "score": (81 + offset + i) / 128,
                              "bbox_xywh": [10 + offset + i, 12, 20, 24]}] if i < 2 else [],
            "hold": i == 3,
            "evidence_ids": ["SYN-SMOKE-01"],
        }
        answer = {**event, "cause": "미상", "action": "보류", "status": "draft"}
        out.append({"case_id": event["event_id"], "split": split, "synthetic": True,
                    "input": event, "answer": answer})
    return out


def messages(case: dict, vl: bool, *, answer: bool = False) -> list[dict]:
    texts = [("system", SYSTEM), ("user", json.dumps(case["input"], ensure_ascii=False))]
    if answer:
        texts.append(("assistant", json.dumps(case["answer"], ensure_ascii=False)))
    return [{"role": role, "content": [{"type": "text", "text": text}] if vl else text}
            for role, text in texts]


def supervised_tokens(tokenizer, prefix: str, full: str, max_length: int) -> dict:
    """프로필·입력·패딩을 학습하지 않으며 길이 초과를 잘라 숨기지 않는다."""
    before = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if ids[:len(before)] != before or len(ids) <= len(before):
        raise ValueError("대화 template의 답변 경계를 확인할 수 없음")
    if len(ids) > max_length:
        raise ValueError("입력·정답 토큰 예산 초과")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(before) + ids[len(before):]}


def score(raw: str, case: dict) -> dict:
    """원시 JSON의 수치·ID·유보를 대조한다. 자연어 근거 지지 판정을 대신하지 않는다."""
    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("중복 JSON 키")
            obj[key] = value
        return obj

    def reject_constant(value):
        raise ValueError(f"비표준 JSON 상수: {value}")

    try:
        value = json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, TypeError):
        return {"json": False, "exact_fields": False}
    expected = case["answer"]
    schema = (isinstance(value, dict) and set(value) == set(expected)
              and type(value.get("hold")) is bool
              and isinstance(value.get("observations"), list)
              and isinstance(value.get("evidence_ids"), list))
    return {"json": schema, "exact_fields": schema and value == expected}

import json

import pytest

from llm.colab_smoke import lora_targets
from llm.gate_data import cases, messages, score, supervised_tokens


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_answer_only_loss_and_no_truncation():
    row = supervised_tokens(CharacterTokenizer(), "system\nassistant:", "system\nassistant:답변!", 100)
    assert row["labels"][:17] == [-100] * 17
    assert row["labels"][17:] == [ord(c) for c in "답변!"]
    assert sum(value != -100 for value in row["labels"]) == 3
    with pytest.raises(ValueError, match="예산"):
        supervised_tokens(CharacterTokenizer(), "input", "input important answer", 8)
    with pytest.raises(ValueError, match="경계"):
        supervised_tokens(CharacterTokenizer(), "prefix", "different answer", 100)


def test_train_and_probe_are_disjoint_synthetic_cases():
    train, probe = cases("train"), cases("probe")
    assert {x["case_id"] for x in train}.isdisjoint(x["case_id"] for x in probe)
    assert all(x["synthetic"] for x in train + probe)
    assert train[0]["input"]["observations"] != probe[0]["input"]["observations"]
    assert any(x["input"]["hold"] for x in probe)
    assert any(not x["input"]["observations"] for x in probe)
    with pytest.raises(ValueError):
        cases("evaluation")


def test_vl_and_text_templates_receive_the_correct_content_shape():
    case = cases("train")[0]
    assert isinstance(messages(case, vl=True)[0]["content"], list)
    assert isinstance(messages(case, vl=False)[0]["content"], str)
    assert messages(case, vl=False, answer=True)[-1]["role"] == "assistant"


def test_vision_and_other_layers_cannot_be_trained():
    names = ["model.visual.blocks.0.attn.q_proj", "model.language_model.layers.0.self_attn.q_proj",
             "model.language_model.layers.0.mlp.up_proj", "lm_head"]
    assert lora_targets(names, vl=True) == names[1:3]
    with pytest.raises(ValueError):
        lora_targets(names, vl=False)


def test_raw_score_does_not_repair_or_hide_failures():
    case = cases("probe")[0]
    raw = json.dumps(case["answer"])
    assert score(raw, case) == {"json": True, "exact_fields": True}
    assert score("```json\n" + raw + "\n```", case)["json"] is False
    assert score('{"event_id": "x", "event_id": "y"}', case)["json"] is False
    assert score('{"event_id": NaN}', case)["json"] is False
    bad = json.loads(raw)
    bad["observations"][0]["score"] = 0.1
    assert score(json.dumps(bad), case) == {"json": True, "exact_fields": False}
    bad = json.loads(raw)
    bad["evidence_ids"] = ["NOT-IN-INPUT"]
    assert score(json.dumps(bad), case)["exact_fields"] is False
    bad["cause"] = "규격 합격"
    assert score(json.dumps(bad), case)["exact_fields"] is False


@pytest.mark.parametrize("key", ["evidence_ids", "status", "cause", "action"])
def test_duplicate_keys_fail_even_when_every_value_matches_expected(key):
    case = cases("probe")[0]
    raw = json.dumps(case["answer"], ensure_ascii=False)
    raw = raw[:-1] + "," + json.dumps(key) + ":" + json.dumps(case["answer"][key]) + "}"
    # 기본 json.loads는 이 실패를 덮어쓴다. 실제 채점은 중복 자체를 거부한다.
    assert json.loads(raw) == case["answer"]
    assert score(raw, case) == {"json": False, "exact_fields": False}

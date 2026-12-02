import ast
import json
import os
import subprocess
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from llm.approval import GateError, file_sha256
from llm.build_embedding_notebook import FILES, create
from llm.embedding_ablation import (
    Q4,
    VARIANTS,
    input_ids_from_log,
    inputs,
    native_arguments,
    plan,
    validate_gate,
)
from llm.embedding_compare import cosine, pair, rank_agreement, retrieval, token_comparison

ROOT = Path(__file__).resolve().parents[2]


def test_cosine_normalization_and_rank_overlap_are_distinct():
    assert cosine([3, 4], [0.6, 0.8]) == pytest.approx(1)
    # cosine은 크기를 제거하지만 raw dot은 문서 크기로 순위를 바꿀 수 있다.
    matrix = [[1, 0], [8, 6], [1, 0]]
    assert retrieval(matrix)["ranking"] == [0, 1]
    assert retrieval(matrix, normalize=False)["ranking"] == [1, 0]
    result = rank_agreement([0, 1, 2], [1, 0, 2])
    assert result["top1"]["overlap_fraction"] == 0
    assert result["top2"] == {"overlap_fraction": 1, "ordered_match": False}
    assert pair(matrix, matrix)["ranking_agreement"]["top1"]["ordered_match"] is True


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan"), 1], [float("inf"), 2]])
def test_invalid_vectors_do_not_become_search_evidence(vector):
    with pytest.raises(GateError):
        cosine(vector, vector)


def test_token_comparison_does_not_hide_extra_eos_or_literal_special_tokens():
    ref = {"input_ids": [[11, 151645]], "eos_id": 151645}
    row = {"vocab_only": True, "eos_id": 151643, "bos_id": 151643,
           "add_bos": False, "add_eos": True, "variants": [
               {"add_special": True, "parse_special": True, "input_ids": [11, 151645, 151643]},
               {"add_special": False, "parse_special": True, "input_ids": [11, 151645]},
               {"add_special": False, "parse_special": False, "input_ids": [11, 12, 13]}]}
    result = token_comparison(ref, {"rows": [row]})[0]
    assert result["legacy_equals_hf_plus_native_eos"] is True
    assert result["same_ids_without_auto_special"] is True
    assert result["literal_special_token_ids_match"] is False
    wrong = deepcopy(row)
    wrong["variants"][1]["input_ids"] = [99]
    assert token_comparison(ref, {"rows": [wrong]})[0]["same_ids_without_auto_special"] is False


def test_plan_changes_one_factor_at_a_time_and_never_enables_downloads():
    baseline = {k: v for k, v in VARIANTS[0].items() if k != "name"}
    for variant in VARIANTS[1:]:
        assert sum(variant[k] != v for k, v in baseline.items()) == 1
    fixed = plan()
    assert fixed["native_invocations"] == len(VARIANTS) * 3 == 24
    assert fixed["hf_unique_forward_inputs"] == 13
    assert fixed["gpu_seconds"] == 0
    assert not any(fixed[k] for k in ("downloads", "installs", "drive_access", "e01_runtime_access"))


def test_native_tokens_are_required_before_factor_comparison():
    assert input_ids_from_log("number of tokens in prompt = 2\n    42 -> 'x'\n151645 -> '<|im_end|>'\n") == [42, 151645]
    with pytest.raises(GateError):
        input_ids_from_log("number of tokens in prompt = 2\n    42 -> 'x'\n")


class SyntheticTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return ",".join(map(str, ids))


def test_prefix_and_special_token_inputs_keep_controls_separate():
    ref = {"texts": ["SYN A", "SYN B", "Instruct: SYN\nQuery: Q"], "eos_id": 151645}
    tokenizer = SyntheticTokenizer()
    for variant in VARIANTS:
        prompt, ids = inputs(tokenizer, ref, variant, 2)
        assert prompt
        if variant["name"] == "no_query_prefix":
            assert ids == [ord("Q"), 151645]
        elif variant["name"] == "legacy_extra_eos":
            assert ids[-2:] == [151645, 151643]
        elif variant["name"] == "bos":
            assert ids[0] == 151643 and ids[-1] == 151645
    assert inputs(tokenizer, ref, VARIANTS[0], 0) == inputs(tokenizer, ref, VARIANTS[5], 0)


def test_gate_is_separate_expiring_and_binds_code_and_assets(tmp_path):
    files = {name: file_sha256(ROOT / name) for name in FILES}
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    gate = {"schema": "nova508.llm.embedding-ablation-gate.v1", "approved": True,
            "e01_clearance": True, "isolated_new_cpu_vm": True,
            "plan_sha256": "a" * 64, "assets_sha256": "b" * 64,
            "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(), "code_sha256": files}
    validate_gate(gate, code=tmp_path, plan_sha256="a" * 64, assets_sha256="b" * 64)
    for key, value in [("approved", False), ("e01_clearance", False), ("isolated_new_cpu_vm", False),
                       ("assets_sha256", "c" * 64), ("expires_at", "2000-01-01T00:00:00+00:00")]:
        wrong = {**gate, key: value}
        with pytest.raises(GateError):
            validate_gate(wrong, code=tmp_path, plan_sha256="a" * 64, assets_sha256="b" * 64)
    (tmp_path / "llm/embedding_ablation.py").write_text("changed")
    with pytest.raises(GateError):
        validate_gate(gate, code=tmp_path, plan_sha256="a" * 64, assets_sha256="b" * 64)


def test_notebook_is_unexecuted_and_gate_none_stops_before_any_write(monkeypatch):
    notebook, _ = create(ROOT)
    namespace = {}
    for cell in notebook["cells"][1:]:
        source = "".join(cell["source"])
        ast.parse(source)
        assert cell["outputs"] == [] and cell["execution_count"] is None
    import platform
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "SYNTHETIC")
    def forbidden_write(*args, **kwargs):
        pytest.fail("실행 승인이 없는 상태에서 쓰기를 시도했습니다")
    monkeypatch.setattr(Path, "mkdir", forbidden_write)
    with pytest.raises(RuntimeError, match="실행 승인 전"):
        exec("".join(notebook["cells"][2]["source"]), namespace)  # noqa: S102 - 생성한 셀이 쓰기 전에 멈추는지 확인


def test_real_native_parser_accepts_eos_override_for_all_ablation_variants(tmp_path):
    probe = os.environ.get("LLM_NATIVE_PROTOCOL_PROBE")
    if not probe:
        pytest.skip("무가중치 native 인자 파서 probe 미지정")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("SYNTHETIC")
    for variant in VARIANTS:
        command = native_arguments(Path(probe), Path("SYN-model"), prompt, variant)
        result = subprocess.run([probe, "embedding", *command[1:]], capture_output=True,
                                text=True, timeout=10, check=False)
        assert result.returncode == 0 and json.loads(result.stdout) == {"native_probe": True}


def test_pinned_vocab_only_tokenizer_regression_without_inference(tmp_path):
    probe, model = os.environ.get("LLM_NATIVE_TOKENIZER_PROBE"), os.environ.get("LLM_SYNTHETIC_EMBEDDING_MODEL")
    if not probe or not model:
        pytest.skip("승인 Q4의 vocab-only 회귀 경로 미지정")
    assert file_sha256(Path(model)) == Q4
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("SYN<|im_end|>")
    result = subprocess.run([probe, model, str(prompt)], text=True, capture_output=True,
                            timeout=30, check=False)
    assert result.returncode == 0 and "vocab_only            = 1" in result.stderr
    row = json.loads(result.stdout)
    old, aligned, literal = [v["input_ids"] for v in row["variants"]]
    assert aligned[-1] == 151645 and old == aligned + [151643]
    assert literal != aligned

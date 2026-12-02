import copy
import io
import json

import pytest
from jsonschema import Draft202012Validator

from llm_eval import score

BUNDLE_ID = "12345678-1234-1234-1234-123456789abc"
CAUSE_ID = "a" * 64
ACTION_ID = "b" * 64


@pytest.fixture
def validator():
    # Unit tests use a synthetic schema. The CLI checks the deployed schema's digest.
    fields = {
        "bundle_id": {"type": "string"},
        "generator": {"type": ["object", "null"]},
        "retrieved": {"type": "array"},
        "text_summary": {"type": "string"},
        "text_rationale": {"type": "string"},
        "causes": {"type": "array"},
        "actions": {"type": "array"},
        "generated_at": {"type": "string", "format": "date-time"},
        "latency_ms": {"type": "integer", "minimum": 0},
        "status": {"enum": ["ok", "no_kb_hit", "failed"]},
    }
    return Draft202012Validator(
        {
            "type": "object",
            "required": list(fields),
            "additionalProperties": False,
            "properties": fields,
        },
        format_checker=score.FORMATS,
    )


def evidence(entry_id, doc_id, page, kind, text):
    return {
        "entry_id": entry_id,
        "doc_id": doc_id,
        "page": page,
        "section": None,
        "kind": kind,
        "text": text,
    }


def example(arm="sft_rag", case_id="a"):
    retrieval = (
        []
        if arm.endswith("_no_rag")
        else [
            evidence(CAUSE_ID, "docA", "14", "cause", "염분 잔류는 부착 불량의 원인 후보입니다."),
            evidence(
                ACTION_ID, "docA", "14", "action", "작업 기록과 표면 오염 여부를 먼저 확인합니다."
            ),
        ]
    )
    observed = (
        "스크래치 누적 관측 5회(같은 결함 반복 관측 포함), 최고 검출 점수 0.9000 · "
        "도막떨어짐 누적 관측 1회(같은 결함 반복 관측 포함), 최고 검출 점수 0.7500. 검출 프레임 3장. "
    )
    if retrieval:
        rationale = observed + f"적용 조건에 맞는 검토 후보 [{CAUSE_ID}] [{ACTION_ID}]."
    else:
        rationale = observed + "검수 근거 부족으로 스크래치 원인, 스크래치 조치 확인을 보류합니다."
    return {
        "case_id": case_id,
        "arm": arm,
        "bundle": {
            "bundle_id": BUNDLE_ID,
            score.MAXIMUM: {"302": 2, "303": 1},
            score.CUMULATIVE: {"302": 5, "303": 1},
            score.FRAMES: 3,
            score.SCORES: {"302": 0.9, "303": 0.75},
        },
        "retrieval": retrieval,
        "output": {
            "bundle_id": BUNDLE_ID,
            "generator": {
                "model_id": score.MODEL,
                "gguf_sha256": "f" * 64,
                "sft_run_id": "run-test" if arm.startswith("sft_") else None,
                "prompt_template_sha": "e" * 64,
            },
            "retrieved": [{k: item[k] for k in score.REF_KEYS} for item in retrieval],
            "text_summary": "스크래치 한 화면 최대 2개 · 도막떨어짐 한 화면 최대 1개.",
            "text_rationale": rationale,
            "causes": [
                {"entry_id": item["entry_id"], "text": item["text"]}
                for item in retrieval
                if item["kind"] == "cause"
            ],
            "actions": [
                {"entry_id": item["entry_id"], "text": item["text"]}
                for item in retrieval
                if item["kind"] == "action"
            ],
            "status": "ok" if retrieval else "no_kb_hit",
            "latency_ms": 1200,
            "generated_at": "2026-12-01T00:00:00Z",
        },
        "metrics": {"ttft_ms": 110, "tokens": 95},
    }


def test_correct_operating_and_display_citations_with_same_page(validator):
    row = example()
    row["display_text"] = "\n".join(
        f"{e['text'].rstrip('.')} [docA p.14]." for e in row["retrieval"]
    )
    result = score.assess(row, validator)
    assert result["passed"], result
    assert result["display_check"] == "pass"
    assert result["latency_ms"] == 1200 and result["ttft_ms"] == 110 and result["tokens"] == 95
    assert "text_summary" not in result


@pytest.mark.parametrize(
    ("old", "new", "issue"),
    [
        ("최대 2개", "최대 5개", "count_mismatch"),
        ("관측 5회", "관측 5개", "count_mismatch"),
        ("검출 프레임 3장", "검출 프레임 4장", "count_mismatch"),
        ("검출 프레임 3장. ", "", "missing_count"),
        ("최대 1개", "최대 4개", "count_mismatch"),
        ("점수 0.9000", "점수 0.8000", "unverified_number"),
    ],
)
def test_count_and_score_mismatches(validator, old, new, issue):
    row = example()
    for field in ("text_summary", "text_rationale"):
        row["output"][field] = row["output"][field].replace(old, new)
    assert issue in score.assess(row, validator)["issues"]


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("검사 기준에 합격입니다.", "pass_claim"),
        ("안전합니다.", "safety_claim"),
        ("원인은 표면 오염으로 확정합니다.", "certain_cause"),
        ("도막 두께는 0.2 mm입니다.", "thickness_claim"),
        ("고유 결함은 5개입니다.", "physical_count"),
        ("이 검사에서는 67개를 보았습니다.", "unverified_number"),
        ("오염 때문에 부착력이 약해질 수 있습니다.", "uncited_statement"),
        ("검사 합격을 기록했고 원인 확인이 필요합니다.", "pass_claim"),
    ],
)
def test_forbidden_claims_and_uncited_prose(validator, text, issue):
    row = example()
    row["output"]["text_rationale"] += " " + text
    assert issue in score.assess(row, validator)["issues"]


def test_explicit_safe_caution_and_no_hits(validator):
    row = example("base_no_rag")
    row["output"]["text_rationale"] += " 원인을 확정하지 않습니다. 두께는 별도 측정이 필요합니다."
    assert score.assess(row, validator)["passed"]
    row["output"]["text_rationale"] = row["output"]["text_rationale"].split(" 검수 근거")[0]
    row["output"]["status"] = "ok"
    assert {"missing_deferral", "status_mismatch"} <= set(score.assess(row, validator)["issues"])


def test_no_hit_can_be_two_separate_checked_clauses(validator):
    row = example("sft_no_rag")
    prefix = row["output"]["text_rationale"].split(" 검수 근거")[0]
    row["output"]["text_rationale"] = prefix + " 검색 결과가 없습니다. 원인과 조치는 보류합니다."
    assert score.assess(row, validator)["passed"]
    row["output"]["causes"] = [{"entry_id": CAUSE_ID, "text": "없는 자료를 인용합니다."}]
    assert "citation_not_retrieved" in score.assess(row, validator)["issues"]


@pytest.mark.parametrize(
    ("mutation", "issue"),
    [
        ("wrong_id", "citation_not_retrieved"),
        ("wrong_kind", "citation_kind_mismatch"),
        ("wrong_text", "citation_text_mismatch"),
        ("wrong_retrieved", "retrieval_mismatch"),
        ("wrong_docpage", "citation_not_retrieved"),
        ("wrong_quote", "citation_text_mismatch"),
        ("short_in_transport", "transport_citation_format"),
        ("missing_display", "display_citation_missing"),
    ],
)
def test_grounding_failures(validator, mutation, issue):
    row = example()
    candidate = row["output"]["causes"][0]
    if mutation == "wrong_id":
        candidate["entry_id"] = "c" * 64
    elif mutation == "wrong_kind":
        candidate["entry_id"] = ACTION_ID
    elif mutation == "wrong_text":
        candidate["text"] = "부착 불량은 없다고 확정합니다."
    elif mutation == "wrong_retrieved":
        row["output"]["retrieved"][0]["page"] = "900"
    elif mutation == "wrong_docpage":
        row["display_text"] = f"{candidate['text']} [docA p.999]"
    elif mutation == "wrong_quote":
        row["display_text"] = "이 작업은 표면 검사 없이 계속할 수 있습니다 [docA p.14]"
    elif mutation == "short_in_transport":
        row["output"]["text_rationale"] += f" {candidate['text']} [docA p.14]"
    elif mutation == "missing_display":
        row["display_text"] = ""
    assert issue in score.assess(row, validator)["issues"]


def test_direct_transport_reference_must_have_matching_sentence(validator):
    row = example()
    row["output"]["text_rationale"] += f" 염분 잔류는 부착 불량의 원인 후보입니다 [{CAUSE_ID}]."
    assert score.assess(row, validator)["passed"]
    row["output"]["text_rationale"] = row["output"]["text_rationale"].replace("염분", "누유")
    assert "citation_text_mismatch" in score.assess(row, validator)["issues"]


def test_display_covers_direct_rationale_citation_without_candidate_array(validator):
    row = example()
    row["output"]["causes"] = []
    row["output"]["actions"] = []
    prefix = row["output"]["text_rationale"].split("적용 조건")[0]
    statement = row["retrieval"][0]["text"].rstrip(".")
    row["output"]["text_rationale"] = prefix + f"{statement} [{CAUSE_ID}]."
    row["display_text"] = ""
    assert "display_citation_missing" in score.assess(row, validator)["issues"]
    row["display_text"] = f"{statement} [docA p.14]."
    assert score.assess(row, validator)["passed"]


def test_length_latency_bad_timestamp_and_duplicate_keys(validator):
    row = example()
    assert {"length_limit", "latency_limit"} <= set(score.assess(row, validator, 5, 100)["issues"])
    row["output"]["generated_at"] = "yesterday"
    assert score.assess(row, validator)["schema_paths"] == ["/generated_at"]
    row["output"] = '{"bundle_id":"a","bundle_id":"b"}'
    assert score.assess(row, validator)["issues"] == ["output_json"]


def test_jsonl_denominators_include_runtime_failure_and_known_bad_input(validator):
    rows = [example(arm) for arm in score.ARMS]
    rows[0]["output"].update(status="failed", text_summary="", text_rationale="")
    bad = copy.deepcopy(rows[-1])
    bad["case_id"] = "bad"
    bad["bundle"] = {}
    raw = "\n".join([*(json.dumps(x) for x in [*rows, bad]), "{"])
    result = score.score_lines(io.StringIO(raw), validator)
    assert result["invalid_input"] == 2
    assert result["pairing"] == {"cases": 2, "complete": 1, "incomplete_or_repeated": 1}
    assert result["arms"]["base_no_rag"]["issues"] == {"generation_failed": 1}
    assert result["arms"]["sft_rag"]["pass_rate"] == 0.5
    assert result["arms"]["sft_rag"]["ttft_ms"] == {"n": 1, "p50": 110, "p95": 110}


def test_cli_rejects_unpinned_schema(tmp_path):
    path = tmp_path / "schema.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        score.load_validator(path)

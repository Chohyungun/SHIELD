import csv
import io
import json

import pytest

from llm_eval import retrieval


def csv_input(*overrides):
    columns = [*retrieval.FIELDS, *retrieval.INTENTS, "excerpt_check", "status", "usage_terms"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for idx, extra in enumerate(overrides, 1):
        writer.writerow(
            {
                **dict.fromkeys(retrieval.INTENTS, ""),
                "chunk_id": f"fixture-{idx}",
                "source_id": "docX",
                "pdf_page": str(idx),
                "defect_term": "결함 A",
                "substrate": "합성 기재",
                "inspection_area": "합성 구역",
                "coating_product": "합성 도료",
                "source_excerpt": "이 본문 그대로는 질문에 옮기지 않습니다.",
                "action": "답에만 있는 조치 문장",
                "excerpt_check": "pass",
                "status": "draft",
                "usage_terms": "internal-review-only",
                **extra,
            }
        )
    return stream.getvalue().encode()


def test_build_groups_same_question_and_does_not_copy_answer_passage():
    data = csv_input({}, {"source_id": "docY", "pdf_page": "0002"}, {"defect_term": "결함 B"})
    queries = retrieval.build_draft(data)
    assert queries == retrieval.build_draft(data)
    assert len(queries) == 2 and sum(len(r["source_chunk_ids"]) for r in queries) == 3
    row = next(r for r in queries if len(r["relevant"]) == 2)
    assert row["relevant"] == [{"doc_id": "docX", "page": "1"}, {"doc_id": "docY", "page": "2"}]
    assert row["source_sha256"] == retrieval.sha256(data)
    assert row["intent"] == "action" and row["sft_eligible"] is False
    assert row["sealed_overlap"] == "pending_l_ledger" and row["usage"] == "internal-review-only"
    assert "답에만" not in retrieval.encoded(row) and "이 본문 그대로" not in retrieval.encoded(row)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ([{"excerpt_check": "fail"}], "no source passage"),
        ([{"pdf_page": "8–9"}], "positive PDF page"),
        ([{"chunk_id": "twice"}, {"chunk_id": "twice"}], "repeated chunk_id"),
        ([{"usage_terms": ""}], "usage label"),
    ],
)
def test_invalid_draft_source_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        retrieval.build_draft(csv_input(*overrides))


def make_gold():
    return retrieval.build_draft(csv_input({}, {}, {"defect_term": "결함 B"}))


def result(query, *pages):
    return {"query_id": query["query_id"], "ranked": [{"doc_id": "docX", "page": n} for n in pages]}


def test_page_recall_and_mrr_preserve_rank_slots_and_empty_attempts():
    gold = make_gold()
    multi, single = sorted(gold, key=lambda r: len(r["relevant"]), reverse=True)
    rankings = [result(multi, 9, 1, "01", 2), result(single)]
    out = retrieval.evaluate(gold, rankings, [1, 2, 3, 4])
    assert out["recall_at_k"] == {"1": 0.0, "2": 0.25, "3": 0.25, "4": 0.5}
    assert out["mrr"] == 0.25 and out["no_hit"] == 1 and out["queries"] == 2
    assert out["sealed_overlap"] == "pending_l_ledger"


def test_missing_duplicate_or_mixed_partition_inputs(capsys):
    gold = make_gold()
    with pytest.raises(ValueError, match="1 missing"):
        retrieval.evaluate(gold, [result(gold[0])], [1])
    with pytest.raises(ValueError, match="duplicate row"):
        retrieval.evaluate(gold, [result(gold[0]), result(gold[0])], [1])
    with pytest.raises(ValueError, match="isolation markers"):
        retrieval.evaluate([gold[0] | {"partition": "sealed"}], [result(gold[0])], [1])
    with pytest.raises(ValueError, match="positive k"):
        retrieval.evaluate(gold, [], [0])
    assert capsys.readouterr().out == ""


def test_cli_build_and_score_rejects_overwrite(tmp_path, capsys):
    source, target, rankings = (
        tmp_path / name for name in ("source.csv", "gold.jsonl", "ranked.jsonl")
    )
    source.write_bytes(csv_input({}))
    args = ["build", "--csv", str(source), "--out", str(target)]
    assert retrieval.main(args) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["sha256"] == retrieval.sha256(target.read_bytes())
    with pytest.raises(SystemExit) as exc:
        retrieval.main(args)
    assert exc.value.code == 2
    ranks = result(json.loads(target.read_text()), "1")
    rankings.write_text(retrieval.encoded(ranks) + "\n")
    assert (
        retrieval.main(["score", "--gold", str(target), "--rankings", str(rankings), "--k", "1"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["mrr"] == 1.0

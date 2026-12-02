from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product

import pytest

from llm.approval import GateError
from llm.qa_family import (
    QUOTAS,
    _allocate,
    digest,
    k_source,
    split_synthetic,
    synthetic_fixture,
    v_source,
)


def test_exact_750_families_seed_zero_and_input_order_independent():
    rows = synthetic_fixture()
    result = split_synthetic(rows)
    assert result == split_synthetic(rows[::-1])
    assert result["counts"] == QUOTAS
    assert len(result["families"]) == 150
    assert Counter(r["qa_split"] for r in result["rows"]) == QUOTAS
    # DSU와 DP를 쓰지 않고 식별자별 결과 집합을 직접 센다.
    destinations = {r["qa_id"]: r["qa_split"] for r in result["rows"]}
    seen = defaultdict(set)
    for r in rows:
        for field in ("event_ids", "description_variant_ids"):
            for value in r[field]:
                seen[(field, value)].add(destinations[r["qa_id"]])
        for source in r["sources"]:
            assert source["source_split"] not in ("test", "holdout")
            if source["origin"] == "vlm_077":
                assert destinations[r["qa_id"]] != "eval"
                for field in ("image_key", "image_sha256", "group_id", "source_record_id",
                              "response_raw_sha256"):
                    seen[(field, source[field])].add(destinations[r["qa_id"]])
    assert all(len(splits) == 1 for splits in seen.values())
    # 같은 지식을 인용한 독립 사건 120가족은 각각 남아야 한다.
    assert sum(f["origins"] == ["knowledge_k"] for f in result["families"]) == 120
    assert all("qa_split" in r and "source_splits" in r for r in result["rows"])
    assert any(r["source_splits"] == ["val"] and r["qa_split"] == "train" for r in result["rows"])


def test_transitive_event_image_capture_and_description_variant_links():
    rows = synthetic_fixture()
    # 6*5행을 연결한다. 연결 키는 사건, 이미지 키와 해시, 촬영 묶음, 설명 변형이다.
    rows[5]["event_ids"] = rows[0]["event_ids"]
    rows[10]["sources"][0]["image_key"] = rows[5]["sources"][0]["image_key"].upper()
    rows[15]["sources"][0]["image_sha256"] = rows[10]["sources"][0]["image_sha256"]
    rows[20]["sources"][0]["group_id"] = rows[15]["sources"][0]["group_id"]
    rows[25]["description_variant_ids"] = rows[20]["description_variant_ids"]
    result = split_synthetic(rows)
    families = {r["family_id"] for r in result["rows"][:30]}
    assert len(families) == 1
    assert len(result["families"]) == 145


def test_v_derived_family_keeps_non_v_relatives_out_of_eval():
    rows = synthetic_fixture()
    rows[150]["event_ids"] = rows[0]["event_ids"]
    result = split_synthetic(rows)
    family = next(f for f in result["families"] if rows[150]["qa_id"] in f["qa_ids"])
    assert family["origins"] == ["knowledge_k", "vlm_077"]
    assert family["eligible_splits"] == ["train", "val"]
    assert {r["qa_split"] for r in result["rows"] if r["family_id"] == family["family_id"]} <= {"train", "val"}


@pytest.mark.parametrize("split", ["test", "holdout", "unknown", "", None])
def test_protected_or_unknown_source_split_rejects_whole_input(split):
    rows = synthetic_fixture()
    rows[0]["sources"][0]["source_split"] = split
    with pytest.raises(GateError):
        split_synthetic(rows)


def test_no_real_input_seed_drift_duplicate_or_missing_identity():
    for change in (lambda r: r[0].update(synthetic=False),
                   lambda r: r[0].update(qa_id=r[1]["qa_id"].upper()),
                   lambda r: r[0].update(description_variant_ids=[]),
                   lambda r: r[0].update(sources=[])):
        rows = synthetic_fixture()
        change(rows)
        with pytest.raises(GateError):
            split_synthetic(rows)
    with pytest.raises(GateError):
        split_synthetic(synthetic_fixture(), seed=1)


def test_infeasible_size_and_insufficient_non_v_eval_never_split_families():
    with pytest.raises(GateError):
        split_synthetic(synthetic_fixture()[:-1])
    rows = synthetic_fixture()
    for row in rows:
        row["event_ids"] = ["SYN-one-event"]
    with pytest.raises(GateError, match="불가능"):
        split_synthetic(rows)
    rows = synthetic_fixture()
    for row in rows[150:]:
        row["sources"] = deepcopy(rows[0]["sources"])
    with pytest.raises(GateError, match="불가능"):
        split_synthetic(rows)


def test_joint_allocation_matches_exhaustive_independent_oracle():
    # 3^4개 배정을 직접 세어 DP가 가능한 해를 놓치거나 불가능한 입력을 받는지 확인한다.
    for sizes in product((1, 2, 3), repeat=4):
        families = [{"family_id": str(i), "size": n,
                     "eligible_splits": ["train", "val"] + ([] if i == 0 else ["eval"])}
                    for i, n in enumerate(sizes)]
        quotas = {"train": sum(sizes) - 4, "val": 2, "eval": 2}
        possible = any(all(split in f["eligible_splits"] for split, f in zip(splits, families))
                       and {k: sum(n for n, s in zip(sizes, splits) if s == k) for k in QUOTAS} == quotas
                       for splits in product(QUOTAS, repeat=4))
        if possible:
            result = _allocate(families, quotas)
            assert {k: sum(f["size"] for f in families if result[f["family_id"]] == k)
                    for k in QUOTAS} == quotas
        else:
            with pytest.raises(GateError):
                _allocate(families, quotas)


def test_v_adapter_uses_reviewed_metadata_only_and_rejects_unreviewed():
    rec = {"schema": "nova508-diag-label-v1", "split": "train", "record_id": "SYN-r",
           "image_key": "SYN.jpg", "image_sha256": digest("SYN-image"), "group_id": "SYN-g",
           "prompt_sha256": digest("SYN-prompt"), "response_raw_sha256": digest("SYN-response"),
           "review": {"status": "accepted"}, "validation": {"schema_ok": True, "forbidden_hits": []},
           "label": "SYN-TEXT-NOT-READ", "gt_boxes_norm": "NOT-READ"}
    result = v_source(rec, jsonl_sha256=digest("SYN-file"), row_number=1)
    assert not {"label", "gt_boxes_norm"} & result.keys()
    for part, key, value in [("review", "status", "unreviewed"),
                             ("validation", "schema_ok", False),
                             ("validation", "forbidden_hits", ["certainty"])]:
        wrong = deepcopy(rec)
        wrong[part][key] = value
        with pytest.raises(GateError):
            v_source(wrong, jsonl_sha256=digest("SYN-file"), row_number=1)


def test_k_placeholder_columns_do_not_authorize_missing_table():
    with pytest.raises(GateError):
        k_source({}, table_sha256=digest("SYN-not-a-table"))

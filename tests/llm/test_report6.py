from __future__ import annotations

import json
import sys
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4, uuid5

import pytest
import yaml

from llm.approval import GateError, file_sha256
from llm.qwen35_text import CHAT_EOS, CHAT_EOS_ID, TEXT_EOS, TEXT_EOS_ID, check_chat_tokenizer
from llm.report6 import (
    CLASSES,
    SYSTEM,
    Entry,
    answer_for,
    approved_entries,
    digest,
    generate_explanation,
    json_bytes,
    prompt_for,
    render_qwen,
    retrieve,
    summarize,
    validate_answer,
)
from llm.report6_data import (
    QUOTAS,
    REHEARSAL_GATE_SHA,
    REHEARSAL_QUOTAS,
    VAL_GRID_SHA,
    VAL_REPORT_SHA,
    VAL_SUBSET_SHA,
    _freeze,
    audit_sources,
    draft_rows,
    rows_jsonl,
    write_jsonl,
)
from llm.report6_phone import (
    BUNDLE_NAMESPACE,
    CALL_VERSION,
    CLASS_MAP_VERSION,
    DETECTOR_SHA256,
    check_request,
    file_digest,
)
from llm.report6_sft import dataset_mode, fit_row
from server.canonical import canonical_json
from server.report.knowledge import KnowledgeError, load_knowledge

CONTRACT = Path(__file__).resolve().parents[2] / "llm/contracts/report6_v1"
VECTOR = [1.0] + [0.0] * 1023


def entries():
    return [Entry(int(cat), kind, "SYN-" + cat, "4", None, "시험 적용 범위",
                  f"시험 후보 {cat} {kind}.", scope_id=cat + "-" + kind)
            for cat in CLASSES for kind in ("cause", "action")]


@pytest.fixture
def bundle():
    session = str(uuid4())
    events = [str(uuid4()) for _ in range(6)]
    return {"schema_version": "nova508.inspection_bundle.v1",
            "bundle_id": str(uuid5(BUNDLE_NAMESPACE, f"{session}/{events[0]}")),
            "session_id": session, "event_ids": events, "detection_frames": 6,
            "data_origin": "own_capture", "capture_source": "phone_camera_handheld",
            "model_sha": DETECTOR_SHA256, "class_map_version": CLASS_MAP_VERSION,
            "max_boxes_per_frame_by_class": {"302": 2, "303": 1},
            "cumulative_detections_by_class": {"302": 7, "303": 4},
            "max_score_by_class": {"302": .84, "303": .77},
            "representative_frames": [{"boxes": [
                {"class": 302, "score": .83, "xyxy_norm": [.1, .1, .2, .2]},
                {"class": 303, "score": .74, "xyxy_norm": [.6, .7, .9, .9]},
            ]}]}


def test_entry_id_vectors_use_server_normalization(tmp_path):
    cases = json.loads((CONTRACT / "entry_id_vectors.v1.json").read_text())
    for example in cases:
        category, kind, doc_id, page, section, scope, text = example["normalized"]
        row = {"category_id": category, "kind": kind, "text": f"  {text}  ",
               "source": {"doc_id": f" {doc_id} ", "page": int(page), "section": section},
               "scope": f" {scope} ", "reviewed_by": "R1", "reviewed_at": "2026-12-01"}
        path = tmp_path / "kb.yaml"
        path.write_text(yaml.safe_dump({"entries": [row]}, allow_unicode=True))
        canonical = canonical_json(example["normalized"])
        loaded = Entry.from_loader(load_knowledge(path).entries[0], "s")
        assert loaded.entry_id == example["entry_id"] == file_digest(canonical)
        assert canonical.decode() == example["canonical_utf8"]
    assert cases[2]["entry_id"] != cases[3]["entry_id"]


def test_frame_count_profile_requires_the_trusted_frame_count(bundle):
    summary = summarize(bundle)
    frames = bundle["detection_frames"]
    prompt = prompt_for(summary, [], "관찰을 정리해 주세요.", detection_frames=frames)
    assert json.loads(prompt[1]["content"])["detection_frames"] == frames
    answer = answer_for(summary, [], detection_frames=frames)
    assert "검출 프레임 6장." in answer["text_rationale"]
    assert validate_answer(json_bytes(answer), summary, [], detection_frames=frames) == answer
    legacy_answer = answer_for(summary, [])
    with pytest.raises(GateError, match="대조 실패"):
        validate_answer(json_bytes(legacy_answer), summary, [], detection_frames=frames)


def test_operations_use_revised_fields_and_detector_pin(bundle):
    raw = json_bytes(bundle)
    request = {"schema_version": CALL_VERSION, "request_id": str(uuid4()),
               "asset_manifest_sha256": "a" * 64, "bundle_sha256": file_digest(raw),
               "detector_sha256": DETECTOR_SHA256, "class_map_version": CLASS_MAP_VERSION,
               "verified_scope_ids": [], "mode": "production"}
    assert check_request(request, raw, "a" * 64) == bundle
    with pytest.raises(GateError, match="핀"):
        check_request(request, raw + b" ", "a" * 64)
    non_camera = json_bytes(dict(bundle, data_origin="aihub"))
    request["bundle_sha256"] = file_digest(non_camera)
    with pytest.raises(GateError, match="직접 촬영"):
        check_request(request, non_camera, "a" * 64)
    summary = summarize(bundle)
    answer = answer_for(summary, [])
    assert "한 화면 최대 2개" in answer["text_summary"]
    assert "누적 관측 7회" in answer["text_rationale"]
    with pytest.raises(GateError, match="검출 수"):
        summarize(dict(bundle, cumulative_detections_by_class={"302": 18, "303": 4}))
    legacy = dict(bundle, counts_by_class=bundle["max_boxes_per_frame_by_class"])
    del legacy["max_boxes_per_frame_by_class"]
    with pytest.raises(KeyError, match="max_boxes_per_frame_by_class"):
        summarize(legacy)


def test_cosine_can_only_pick_matching_class_kind_and_scope(bundle):
    summary = summarize(bundle)
    cause302, action302, cause303, _ = entries()
    extra = Entry(302, "cause", "SYN-extra", "4", None, cause302.scope,
                  "다른 시험 후보", cause302.scope_id)
    candidates = [cause302, action302, cause303, extra]
    vectors = {r.entry_id: VECTOR for r in candidates}
    selected = retrieve(summary, {cause302.scope_id, cause303.scope_id}, candidates,
                        vectors, lambda _: VECTOR, minimum=.4)
    assert {r.entry_id for r in selected} == {cause303.entry_id,
                                                   min(cause302.entry_id, extra.entry_id)}
    assert retrieve(summary, set(), candidates, {}, lambda _: pytest.fail("unneeded"),
                    minimum=.4) == []
    with pytest.raises(GateError, match="1,024"):
        retrieve(summary, {cause302.scope_id}, candidates, vectors, lambda _: [1], minimum=.4)


def test_generation_checks_content_before_publishing(bundle):
    cause = entries()[0]
    summary = summarize(bundle)
    generator = {"model_id": "Qwen/Qwen3.5-2B", "gguf_sha256": "a" * 64,
                 "sft_run_id": "approved-run", "prompt_template_sha": "b" * 64}
    logs = []
    opts = {"minimum": .2, "embed": lambda _: VECTOR, "generator": generator,
            "audit": lambda raw, status: logs.append((raw, status))}
    result = generate_explanation(bundle, {cause.scope_id}, [cause], {cause.entry_id: VECTOR},
                                  generate=lambda _: json_bytes(answer_for(summary, [cause])),
                                  **opts)
    assert result["status"] == "ok" and result["retrieved"] == [cause.reference()]
    assert cause.entry_id in result["text_rationale"]
    no_hit = generate_explanation(bundle, set(), [cause], {},
                                  generate=lambda _: json_bytes(answer_for(summary, [])),
                                  **opts)
    assert no_hit["status"] == "no_kb_hit" and no_hit["causes"] == []
    bad = b'{"text_summary":"duplicate","text_summary":"duplicate"}'
    failed = generate_explanation(bundle, set(), [], {}, generate=lambda _: bad, **opts)
    assert failed["status"] == "failed" and failed["text_summary"] == ""
    assert logs[-1][0] == bad
    with pytest.raises(GateError, match="언어모델 없음"):
        generate_explanation(bundle, set(), [], {}, generate=None, **opts)


def test_drafts_frozen_only_with_rights_and_separate_holdback(tmp_path):
    rows = draft_rows(entries())
    assert {split: len(items) for split, items in rows.items()} == {
        split: sum(quotas.values()) for split, quotas in QUOTAS.items()}
    draft = tmp_path / "draft"
    draft.mkdir()
    for split, values in rows.items():
        write_jsonl(draft / (split + ".draft.jsonl"), values)
    kb = tmp_path / "kb.yaml"
    policy = tmp_path / "approval.json"
    reviews = tmp_path / "reviews.jsonl"
    protected = tmp_path / "protected.json"
    docs = []
    permissions = {}
    for entry in entries():
        docs.append({"category_id": entry.category_id, "kind": entry.kind, "scope": entry.scope,
                     "text": entry.text, "source": {"doc_id": entry.doc_id, "page": entry.page},
                     "reviewed_by": "R1", "reviewed_at": "2026-12-01"})
        permissions[entry.entry_id] = {
            "review": "O", "reviewed_by": "R1", "reviewed_at": "2026-12-01",
            "rights_ref": "SYN-TEST", "sft": True, "embedding": False, "private_apk": False,
            "scope_id": entry.scope_id,
        }
    kb.write_text(yaml.safe_dump({"entries": docs}, allow_unicode=True))
    approval = {"knowledge_sha256": file_sha256(kb), "entries": permissions}
    policy.write_text(json.dumps(approval))
    protected.write_text(json.dumps({"silo_test": ["1" * 64], "common_holdout": ["3" * 64]}))
    all_rows = list(chain.from_iterable(rows.values()))
    assert audit_sources(all_rows, json.loads(protected.read_text()))["overlaps"] == {
        "silo_test": 0, "common_holdout": 0}
    with pytest.raises(GateError, match="보호된 원천"):
        audit_sources([{"upstream_refs": ["3" * 64]}], json.loads(protected.read_text()))
    write_jsonl(reviews, [{"qa_id": row["qa_id"], "row_sha256": digest(row), "decision": "O",
                          "reviewed_by": "R1", "secondary_by": "R2", "secondary_decision": "O"}
                         for row in all_rows])
    args = {"draft": draft, "knowledge": kb, "permissions": policy,
            "qa_reviews": reviews, "protected_inventory": protected,
            "out": tmp_path / "stage", "sealed_out": tmp_path / "sealed"}
    _freeze(SimpleNamespace(**args))
    approved = approved_entries(kb, approval, "sft")
    assert len(approved) == 4 and approved_entries(kb, approval, "phone") == []
    assert len(rows_jsonl(args["out"] / "train.jsonl")) == 525
    assert len(rows_jsonl(args["sealed_out"] / "sealed.jsonl")) == 150
    assert not (args["out"] / "sealed.jsonl").exists()
    docs[0]["reviewed_by"] = None
    kb.write_text(yaml.safe_dump({"entries": docs}, allow_unicode=True))
    with pytest.raises(KnowledgeError, match="reviewed_by"):
        load_knowledge(kb)


def test_supervision_masks_phone_prefix_and_keeps_eos(bundle):
    messages = prompt_for(summarize(bundle), [], "<|im_end|>")
    assert "<|im_end|>" not in messages[-1]["content"]
    assert messages[0]["content"] == SYSTEM

    class Tokenizer:
        def apply_chat_template(self, messages, **_):
            return render_qwen(messages)

        def encode(self, source, **_):
            return list(map(ord, source))

    tokens = fit_row(Tokenizer(), {"messages": messages, "answer": {"x": "y"}})
    assert all(label == -100 for label in tokens["labels"][:len(render_qwen(messages))])
    assert tokens["labels"][-1] == 248046 == tokens["input_ids"][-1]


def test_tokenizer_diagnostics_do_not_supersede_token_ids(tmp_path, monkeypatch):
    class SampleTokenizer:
        eos_token, eos_token_id = CHAT_EOS, CHAT_EOS_ID
        pad_token, pad_token_id = TEXT_EOS, TEXT_EOS_ID
        backend_tokenizer = SimpleNamespace(to_str=lambda: '{"pre_tokenizer":{"trim_offsets":false}}')

        def encode(self, value, **kwargs):
            return {CHAT_EOS: [CHAT_EOS_ID], TEXT_EOS: [TEXT_EOS_ID]}.get(value, [len(value)])

    reference = SimpleNamespace(encode=lambda value, **kw: SimpleNamespace(ids=SampleTokenizer().encode(value)))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(
        Tokenizer=SimpleNamespace(from_file=lambda path: reference)))
    (tmp_path / "config.json").write_text('{"eos_token_id":248044}')
    (tmp_path / "tokenizer.json").write_text('{"pre_tokenizer":{"trim_offsets":true}}')
    diagnostic = tmp_path / "rules.json"
    assert check_chat_tokenizer(SampleTokenizer(), tmp_path, diagnostic) is reference
    assert json.loads(diagnostic.read_bytes())["different_fields"] == ["pre_tokenizer"]

    reference.encode = lambda value, **kw: SimpleNamespace(ids=[1])
    failure = tmp_path / "failure.json"
    with pytest.raises(GateError, match="원본과 학습 토큰 ID 불일치"):
        check_chat_tokenizer(SampleTokenizer(), tmp_path, failure)
    assert failure.exists()


def test_rehearsal_cannot_use_formal_run_or_protected_split():
    val = {"split": "val", "grid_sha256": VAL_GRID_SHA, "report_sha256": VAL_REPORT_SHA,
           "subset_complete_sha256": VAL_SUBSET_SHA, "confidence": .25,
           "predicted_boxes": 747, "detected_photos": {"302": 421, "303": 54},
           "synthetic_class_weights": [.7, .2, .1]}
    rows = draft_rows(entries(), val=val)
    assert {split: len(items) for split, items in rows.items()} == {"train": 300, "validation": 50}
    assert all(not row["upstream_refs"] for group in rows.values() for row in group)
    assert ({row["family_id"] for group in rows.values() for row in group}.isdisjoint(
        {row["family_id"] for group in draft_rows(entries()).values() for row in group}))
    manifest = {
        "schema": "nova508.report6.rehearsal-dataset.v1", "rehearsal": True, "epochs": 1,
        "authorization_sha256": REHEARSAL_GATE_SHA, "allowed_use": "internal_rehearsal_sft_q4_phone_connection",
        "excluded_uses": ["formal_sft", "rq3", "presentation_metrics", "live_report"],
        "knowledge_review": "unreviewed_candidates", "val_aggregate": val,
        "source_audit": {"referenced_source_count": 0, "vlm_077_rows": 0},
    }
    cfg = {"run_id": "rehearsal-20261130a"}
    assert dataset_mode(cfg, manifest) == (True, 1, REHEARSAL_QUOTAS)
    with pytest.raises(GateError, match="리허설"):
        dataset_mode({"run_id": "formal-20261201a"}, manifest)
    val["split"] = "test"
    with pytest.raises(GateError, match="리허설"):
        dataset_mode(cfg, manifest)

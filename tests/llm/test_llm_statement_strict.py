import copy
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from synthetic_knowledge_port import SyntheticKnowledgePort

from llm.knowledge_adapter import KnowledgeAdapter, StrictFailure, encoded, sha
from llm.statement_adapter import load_policy, wire_statement
from llm.statement_validation import parse, request, validate

ROOT = Path(__file__).resolve().parents[2]


def components(category=302, *, hold=False, empty=False, constraint=None):
    """D형 검증 port의 명시적인 모사. 실제 원장·자료/사람 검수가 아니다."""
    policy, pin = load_policy(ROOT / "configs/llm/statement_s1.json")
    catalog = json.loads(policy)["catalog"]
    manifest_pin, policy_ref = sha(b"SYN-L-only-bundle"), "SYN-L-policy"
    entries = []
    for area in ("domain", "common", "extension"):
        for kind in ("definition", "observation", "check", "cause", "action"):
            e = {
                "entry_id": f"SYN-L:{area}:{kind}",
                "chunk_id": "SYN-chunk",
                "kind": kind,
                "text": f"합성 {kind} 검증 자료.",
                "scope": {
                    "summary": "SYN scope",
                    "constraints": constraint
                    if constraint is not None
                    else {"substrate": ["steel"]},
                },
                "source": {
                    "source_id": "SYN-source",
                    "pdf_sha256": "a" * 64,
                    "pdf_page": 1,
                    "printed_page": "i",
                    "section": None,
                    "quote_sha256": "b" * 64,
                },
                "rights_id": "SYN-right",
                "dependencies": [],
                "provenance": {"synthetic": True},
                "relation": {
                    "domain": "direct",
                    "common": "common_reference",
                    "extension": "extension_reference",
                }[area],
            }
            e.update(
                {"category_id": category}
                if area == "domain"
                else {"concept_id": "GEN" if area == "common" else "EXT-rust"}
            )
            e["entry_sha256"] = sha(encoded(e))
            approval = {
                "decision": "approve",
                "actor_type": "human",
                "unresolved": "none",
                "approver": "SYNTHETIC NOT A REAL REVIEW",
                "role": "SYN",
                "decided_at": "2026-11-11T00:00:00Z",
                "semantic_review": True,
                "scope_review": True,
                "class_review": True,
                "general_scope_approved": True,
            }
            entries.append(
                SimpleNamespace(
                    payload=e,
                    approval=approval,
                    area=area,
                    synthetic=True,
                    manifest_sha256=manifest_pin,
                    approval_policy_ref=policy_ref,
                    knowledge_version="SYN-L-v1",
                )
            )
    manifest = {
        "synthetic": True,
        "purpose": "phone_distribution",
        "knowledge_version": "SYN-L-v1",
        "class_map": {
            "name": "SYN-L-map",
            "file_sha256": "c" * 64,
            "index_to_category": [{"class_index": 0, "category_id": category}],
        },
    }
    port = SyntheticKnowledgePort(manifest=manifest, manifest_sha256=manifest_pin, entries=entries)
    kb = KnowledgeAdapter.from_validated(
        port, expected_manifest_sha256=manifest_pin, policy=policy_ref
    )
    observations = (
        []
        if empty
        else [
            {
                "detection_index": 0,
                "class_index": 0,
                "category_id": category,
                "score": 0.75,
                "bbox_xywh": [1, 2, 3, 4],
            }
        ]
    )
    snapshot = {
        "event_id": str(uuid.UUID(int=1)),
        "observations": observations,
        "hold": {"flag": hold, "reasons": ["blur"] if hold else []},
    }
    snap_raw = encoded(snapshot)
    doc = {
        "schema_version": "nova508.phone_analysis.proposal.v1",
        "request_id": str(uuid.UUID(int=2)),
        "task": "report",
        "event_id": snapshot["event_id"],
        "event_snapshot_sha256": sha(snap_raw),
        "observations": observations,
        "hold": snapshot["hold"],
        "context": {"substrate": {"value": "steel", "origin": "human"}},
        "question": "SYN 검사 설명",
        "evidence_policy": "synthetic_fixture",
        "bundle_ref": {
            "manifest_sha256": manifest_pin,
            "approval_policy_ref": policy_ref,
            "synthetic": True,
        },
        "generation_config_sha256": pin,
    }
    req = request(
        encoded(doc), snap_raw, request_id=doc["request_id"], class_map={0: category}, kb=kb
    )
    retrieval = kb.retrieve(
        request_id=req["request_id"],
        category_ids={category} if observations else set(),
        context={"substrate": "steel"},
    )
    # 모델 호출 전에 고정한 별도 합성 지지 대응표. ID만 있으면 통과시키지 않는다.
    ledger = frozenset(
        (
            sha(c["text"].encode()),
            e.payload["entry_id"],
            e.payload["entry_sha256"],
            c["section"],
            c["assertion"],
        )
        for c in catalog
        if c["role"] == "grounded"
        for e in entries
        if e.payload["kind"] == c["kind"] and e.payload["relation"] in c["relations"]
    )
    rows = [
        wire_statement(
            catalog, "empty" if empty else "observed", detections=() if empty else ("d0",)
        ),
        wire_statement(catalog, "cause_unknown"),
        wire_statement(catalog, "missing_context"),
        wire_statement(catalog, "action_hold"),
    ]
    return {
        "kb": kb,
        "port": port,
        "req": req,
        "request_doc": doc,
        "snapshot_raw": snap_raw,
        "request_raw": encoded(doc),
        "retrieval": retrieval,
        "policy": policy,
        "pin": pin,
        "catalog": catalog,
        "support": ledger,
        "rows": rows,
    }


def score(c, rows=None, raw=None, **options):
    return validate(
        raw
        if raw is not None
        else encoded({"statements": rows if rows is not None else c["rows"]}),
        req=c["req"],
        retrieval=c["retrieval"],
        catalog=c["catalog"],
        support=options.pop("support", c["support"]),
        **options,
    )


@pytest.mark.parametrize(
    "raw",
    [
        b'{"statements":[],"statements":[]}',
        b'{"a":{"x":1,"x":1}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b"{} trailing",
        b"```json\n{}\n```",
        b"\xff",
    ],
)
def test_raw_strict_json_no_repair(raw):
    with pytest.raises(StrictFailure):
        parse(raw)


def test_minimal_scratch_abstention_and_empty_are_valid_without_numeric_regeneration():
    for empty in (False, True):
        c = components(empty=empty)
        result = score(c)
        assert result["status"] == "draft" and result["event_snapshot_sha256"] == sha(
            c["snapshot_raw"]
        )
        assert [
            s["text"] for s in result["statements"] if s["section"] in ("causes", "actions")
        ] == ["미상", "보류"]
        assert not any(k in result for k in ("hold", "score", "bbox_xywh"))
        assert len({s["statement_id"] for s in result["statements"]}) == 4
        assert not any(e["kind"] == "cause" for e in c["retrieval"]["items"])


def test_grounded_common_procedure_and_document_kinds_keep_per_statement_references():
    c = components()
    rows = copy.deepcopy(c["rows"])
    for kind, key in (
        ("check", "grounded_check"),
        ("action", "grounded_action"),
        ("definition", "definition"),
        ("observation", "literature_observation"),
    ):
        e = next(e for e in c["retrieval"]["items"] if e["area"] == "common" and e["kind"] == kind)
        rows.append(wire_statement(c["catalog"], key, evidence=[e["handle"]]))
    result = score(c, rows)
    assert all(len(s["evidence_refs"]) == 1 for s in result["statements"][4:])
    assert result["statements"][-1]["evidence_refs"][0]["kind"] == "observation"


def test_id_validity_and_semantic_support_have_separate_results():
    c = components(category=9000)
    e = next(e for e in c["retrieval"]["items"] if e["kind"] == "cause")
    rows = copy.deepcopy(c["rows"])
    rows[1] = wire_statement(
        c["catalog"], "grounded_cause", detections=["d0"], evidence=[e["handle"]]
    )
    assert score(c, rows)["statements"][1]["assertion"] == "candidate"
    trace = {}
    with pytest.raises(StrictFailure, match="SUPPORT_UNVERIFIED"):
        score(c, rows, support=frozenset(), trace=trace)
    assert trace == {
        "json": "passed",
        "schema": "passed",
        "references": "passed",
        "semantic_support": "failed",
    }


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda r: r[0].update(score=0.99), "NUMERIC_REWRITE"),
        (lambda r: r[0].update(hold=False), "HOLD_RELEASE"),
        (lambda r: r[0].update(extra="x"), "UNKNOWN_FIELD"),
        (lambda r: r[0].update(statement_id="forged"), "UNKNOWN_FIELD"),
        (lambda r: r[0].update(detection_handles=["d-new"]), "NEW_DEFECT"),
        (lambda r: r[2].update(evidence_handles=["e-never-retrieved"]), "UNKNOWN_ID"),
        (lambda r: r[0].update(text="수치 0.99"), "NUMERIC_REWRITE"),
        (lambda r: r[0].update(text=r[0]["text"] + r[2]["text"]), "SUPPORT_UNVERIFIED"),
        (lambda r: r[0].update(limitation_codes=[]), "SUPPORT_UNVERIFIED"),
        (lambda r: r.pop(3), "REQUIRED_ABSTENTION_MISSING"),
        (lambda r: r[0].update(detection_handles=[]), "MISSING_DETECTION"),
    ],
)
def test_output_attacks_fail_explicitly(mutation, code):
    c = components()
    rows = copy.deepcopy(c["rows"])
    mutation(rows)
    with pytest.raises(StrictFailure, match=code):
        score(c, rows)


def test_unknown_outside_parent_and_wrong_kind_cannot_support_candidates():
    c = components(constraint={"coating_product": ["SYN-product"]})
    assert all(
        e["applicability"] == "unknown" and e["text"] is None for e in c["retrieval"]["items"]
    )
    e = next(e for e in c["retrieval"]["items"] if e["kind"] == "action" and e["area"] == "common")
    rows = copy.deepcopy(c["rows"])
    rows[3] = wire_statement(c["catalog"], "grounded_action", evidence=[e["handle"]])
    with pytest.raises(StrictFailure, match="UNKNOWN_APPLICABILITY"):
        score(c, rows)
    rows[3] = c["rows"][3]
    rows[2] = wire_statement(c["catalog"], "scope_question", evidence=[e["handle"]])
    assert score(c, rows)["statements"][2]["assertion"] == "check"
    outside = c["kb"].retrieve(
        request_id=c["req"]["request_id"], category_ids={302}, context={"coating_product": "other"}
    )
    assert not outside["items"]
    c = components()
    e = next(e for e in c["retrieval"]["items"] if e["kind"] == "definition")
    rows = copy.deepcopy(c["rows"])
    rows[3] = wire_statement(c["catalog"], "grounded_action", evidence=[e["handle"]])
    with pytest.raises(StrictFailure, match="WRONG_KIND"):
        score(c, rows)
    c["port"].entries[0].payload["relation"] = "parent_reference"
    p = c["port"].entries[0].payload
    p["entry_sha256"] = sha(encoded({k: v for k, v in p.items() if k != "entry_sha256"}))
    with pytest.raises(StrictFailure, match="RELATION_DISABLED"):
        KnowledgeAdapter.from_validated(
            c["port"], expected_manifest_sha256=c["kb"].manifest_sha256, policy=c["kb"].policy
        )


def test_hold_and_missing_cause_evidence_do_not_get_repaired():
    c = components(hold=True)
    e = next(e for e in c["retrieval"]["items"] if e["kind"] == "action" and e["area"] == "common")
    rows = copy.deepcopy(c["rows"])
    rows[3] = wire_statement(c["catalog"], "grounded_action", evidence=[e["handle"]])
    with pytest.raises(StrictFailure, match="HOLD_RELEASE"):
        score(c, rows)
    c = components()
    rows = copy.deepcopy(c["rows"])
    rows[1] = wire_statement(c["catalog"], "grounded_cause")
    with pytest.raises(StrictFailure, match="MISSING_EVIDENCE"):
        score(c, rows)


def test_request_token_identity_map_and_context_origin_are_strict():
    c = components()
    # 같은 수치라도 원본 토큰/타입을 바꾸면 변조다.
    bad = c["request_raw"].replace(b"0.75", b"0.750")
    with pytest.raises(StrictFailure, match="NUMERIC_REWRITE"):
        request(
            bad,
            c["snapshot_raw"],
            request_id=c["req"]["request_id"],
            class_map={0: 302},
            kb=c["kb"],
        )
    for edit, code in [
        (lambda d: d["observations"][0].update(category_id=True), "NUMERIC_REWRITE"),
        (lambda d: d["hold"].update(flag=True), "HOLD_RELEASE"),
        (lambda d: d["context"]["substrate"].update(origin="model"), "INPUT_INVALID"),
        (lambda d: d.update(evidence_policy="production_approved"), "UNSUPPORTED_VERSION"),
    ]:
        doc = json.loads(c["request_raw"])
        edit(doc)
        with pytest.raises(StrictFailure, match=code):
            request(
                encoded(doc),
                c["snapshot_raw"],
                request_id=c["req"]["request_id"],
                class_map={0: 302},
                kb=c["kb"],
            )


def test_shared_dependency_scope_consumes_port_and_context_is_not_reused():
    c = components(category=9000)
    root = copy.deepcopy(
        next(e for e in c["port"].entries if e.area == "domain" and e.payload["kind"] == "action")
    )
    template = next(
        e for e in c["port"].entries if e.area == "common" and e.payload["kind"] == "check"
    )
    nodes = []
    previous = []
    for level in range(12):
        current = []
        for pos in range(2):
            e = copy.deepcopy(template)
            e.payload["entry_id"] = f"SYN-DAG-{level}-{pos}"
            e.payload["scope"]["constraints"] = {"coating_product": ["SYN-product"]}
            e.payload["dependencies"] = [
                {"entry_id": d.payload["entry_id"], "entry_sha256": d.payload["entry_sha256"]}
                for d in previous
            ]
            e.payload["entry_sha256"] = sha(
                encoded({k: v for k, v in e.payload.items() if k != "entry_sha256"})
            )
            current.append(e)
            nodes.append(e)
        previous = current
    root.payload["dependencies"] = [
        {"entry_id": e.payload["entry_id"], "entry_sha256": e.payload["entry_sha256"]}
        for e in previous
    ]
    root.payload["entry_sha256"] = sha(
        encoded({k: v for k, v in root.payload.items() if k != "entry_sha256"})
    )
    c["port"].entries = [root, *nodes]
    kb = KnowledgeAdapter.from_validated(
        c["port"], expected_manifest_sha256=c["kb"].manifest_sha256, policy=c["kb"].policy
    )
    for context, expected in [
        ({"substrate": "steel", "coating_product": "SYN-product"}, "matched"),
        ({"substrate": "steel"}, "unknown"),
        ({"substrate": "steel", "coating_product": "other"}, "outside"),
    ]:
        r = kb.retrieve(request_id=c["req"]["request_id"], category_ids={9000}, context=context)
        assert r["selection_calls"] == 10
        if expected == "outside":
            assert not r["items"]
        else:
            assert (
                next(e for e in r["items"] if e["entry_id"] == root.payload["entry_id"])[
                    "applicability"
                ]
                == expected
            )

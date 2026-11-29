"""Deterministic evidence references and explicit v0 cause/action projection."""

from .knowledge import Knowledge, KnowledgeEntry
from .knowledge_v1 import SelectedEntry, Selection, thaw
from .knowledge_v1_validation import canonical, fail, sha256

TITLES = {
    "definition": "용어 설명",
    "observation": "문헌의 관찰 사례",
    "check": "추가 확인 사항",
    "cause": "가능한 원인",
    "action": "조치 후보",
}


def evidence_reference(entry: SelectedEntry):
    e, a = entry.payload, entry.approval
    return {
        "entry_id": e["entry_id"],
        "entry_sha256": e["entry_sha256"],
        "chunk_id": e["chunk_id"],
        "area": entry.area,
        "kind": e["kind"],
        "relation": e["relation"],
        "source": thaw(e["source"]),
        "scope": thaw(e["scope"]),
        "dependencies": thaw(e["dependencies"]),
        "knowledge_version": entry.knowledge_version,
        "manifest_sha256": entry.manifest_sha256,
        "approval": {
            "policy_ref": entry.approval_policy_ref,
            "approver": a["approver"],
            "role": a["role"],
            "decided_at": a["decided_at"],
        },
        "synthetic": entry.synthetic,
    }


def project_legacy_candidates(selection: Selection) -> Knowledge:
    if not isinstance(selection, Selection):
        fail("K_SELECTION", "context-checked Selection required")
    entries = []
    for e in selection.eligible:
        p, a = e.payload, e.approval
        if e.area != "domain" or p["kind"] not in ("cause", "action"):
            continue
        s = p["source"]
        entries.append(
            KnowledgeEntry(
                p["category_id"],
                p["kind"],
                p["text"],
                s["source_id"],
                str(s["pdf_page"]),
                s["section"],
                p["scope"]["summary"],
                a["approver"],
                a["decided_at"],
                e.synthetic,
            )
        )
    identity = {
        "manifest_sha256": selection.manifest_sha256,
        "context": thaw(selection.context),
        "entries": [
            evidence_reference(e)
            for e in selection.eligible
            if e.area == "domain" and e.payload["kind"] in ("cause", "action")
        ],
    }
    return Knowledge(
        selection.knowledge_version,
        tuple(entries),
        sha256(canonical(identity)),
        "explicit-v1-projection:" + selection.manifest_sha256,
    )


def render_evidence_refs(selection: Selection) -> str:
    if not isinstance(selection, Selection):
        fail("K_SELECTION", "context-checked Selection required")
    lines = []
    for e in selection.eligible:
        p, s = e.payload, e.payload["source"]
        area = {"domain": "직접 근거", "common": "공통 참고", "extension": "검출 범위 밖 참고"}[
            e.area
        ]
        lines.append(
            f"[적용 가능 · {area} · {TITLES[p['kind']]}] {p['text']} "
            f"(출처 {s['source_id']} PDF p.{s['pdf_page']}; "
            f"적용 범위: {p['scope']['summary']}; {p['entry_id']})"
        )
    for e in selection.unknown_scope:
        eid = e.payload["entry_id"]
        conditions = sorted(
            {
                issue["condition"]
                for issue in selection.scope_issues[eid]
                if issue["reason"] == "missing"
            }
        )
        question = (
            ", ".join(conditions) + " 값을 확인해 주세요."
            if conditions
            else "확장 근거 활성 여부를 확인해 주세요."
        )
        lines.append(f"[범위 확인 필요] {question} 적용 여부는 미확인입니다. (감사 참조 {eid})")
    return "\n".join(lines)

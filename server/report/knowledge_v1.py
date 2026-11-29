"""Explicit knowledge v1 loader. Never installed as the default server knowledge."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .knowledge_v1_schema import AREAS, KINDS
from .knowledge_v1_validation import dependency_order, fail, read_bundle, validate_entries


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def thaw(value):
    if hasattr(value, "items"):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class SelectedEntry:
    area: str
    payload: object
    approval: object
    knowledge_version: str
    approval_policy_ref: str
    manifest_sha256: str
    synthetic: bool


@dataclass(frozen=True)
class Selection:
    eligible: tuple[SelectedEntry, ...]
    unknown_scope: tuple[SelectedEntry, ...]
    outside_scope: tuple[SelectedEntry, ...]
    context: object
    knowledge_version: str
    manifest_sha256: str
    scope_issues: object


@dataclass(frozen=True)
class KnowledgeV1:
    entries: tuple[SelectedEntry, ...]
    manifest: object
    manifest_sha256: str
    path: str

    def category_for_index(self, index: int) -> int:
        if type(index) is not int:
            fail("K_QUERY", "class index must be an integer")
        for row in self.manifest["class_map"]["index_to_category"]:
            if row["class_index"] == index:
                return row["category_id"]
        fail("K_QUERY", "unregistered model class index")

    def _select(self, area, ids, kind, context, enabled=True):
        if kind not in KINDS or not isinstance(context, dict):
            fail("K_QUERY", "kind and explicit context are required")
        if any(
            not isinstance(k, str) or not isinstance(v, str) or not v.strip()
            for k, v in context.items()
        ):
            fail("K_QUERY", "context values must be nonempty exact strings")
        byid = {e.payload["entry_id"]: e for e in self.entries}

        states, own_issues = {}, {}
        for eid in dependency_order({eid: e.payload for eid, e in byid.items()}):
            e = byid[eid]
            issues = []
            if e.area == "extension" and not (area == "extension" and enabled):
                issues.append({"entry_id": eid, "condition": None, "reason": "extension_disabled"})
            cs = e.payload["scope"]["constraints"]
            for k, accepted in cs.items():
                if k not in context or context[k] not in accepted:
                    issues.append(
                        {
                            "entry_id": eid,
                            "condition": k,
                            "reason": "missing" if k not in context else "mismatch",
                            "accepted": list(accepted),
                            "actual": context.get(k),
                        }
                    )
            own_issues[eid] = issues
            values = [
                "outside_scope" if issue["reason"] == "mismatch" else "unknown_scope"
                for issue in issues
            ]
            values += [states[d["entry_id"]] for d in e.payload["dependencies"]]
            states[eid] = (
                "outside_scope"
                if "outside_scope" in values
                else "unknown_scope"
                if "unknown_scope" in values
                else "eligible"
            )

        groups = {s: [] for s in ("eligible", "unknown_scope", "outside_scope")}
        scope_issues = {}
        key = "category_id" if area == "domain" else "concept_id"
        if enabled:
            for e in self.entries:
                if e.area == area and e.payload[key] in ids and e.payload["kind"] == kind:
                    eid = e.payload["entry_id"]
                    groups[states[eid]].append(e)
                    if states[eid] != "eligible":
                        # Collect each transitive reason once for this result, preserving
                        # the originating dependency ID without exposing candidate text.
                        seen, pending, issues = set(), [eid], []
                        while pending:
                            target = pending.pop()
                            if target in seen:
                                continue
                            seen.add(target)
                            issues.extend(own_issues[target])
                            pending.extend(
                                d["entry_id"] for d in byid[target].payload["dependencies"]
                            )
                        scope_issues[eid] = sorted(
                            issues, key=lambda x: (x["entry_id"], x["condition"] or "", x["reason"])
                        )
        return Selection(
            **{k: tuple(v) for k, v in groups.items()},
            context=freeze(context),
            knowledge_version=self.manifest["knowledge_version"],
            manifest_sha256=self.manifest_sha256,
            scope_issues=freeze(scope_issues),
        )

    def select_domain(self, category_id, kind, context):
        if (
            type(category_id) is not int
            or category_id not in self.manifest["class_map"]["registered_category_ids"]
        ):
            fail("K_QUERY", "category ID required; model index is not a category")
        return self._select("domain", (category_id,), kind, context)

    def select_common(self, concept_ids, kind, context):
        if not isinstance(concept_ids, (list, tuple)):
            fail("K_QUERY", "explicit concept ID list required")
        return self._select("common", concept_ids, kind, context)

    def select_extension(self, concept_ids, kind, context, *, explicitly_enabled=False):
        if type(explicitly_enabled) is not bool or not isinstance(concept_ids, (list, tuple)):
            fail("K_QUERY", "explicit extension switch and concept ID list required")
        return self._select("extension", concept_ids, kind, context, explicitly_enabled)


def load_knowledge_v1(
    bundle_dir, expected_manifest_sha256, approval_policy_ref, purpose, allow_synthetic=False
) -> KnowledgeV1:
    docs = read_bundle(
        bundle_dir, expected_manifest_sha256, approval_policy_ref, purpose, allow_synthetic
    )
    _, approvals, excluded = validate_entries(docs)
    if excluded:
        fail("K_INELIGIBLE_BUNDLE", repr(excluded))
    manifest, knowledge = docs["manifest.json"], docs["knowledge.json"]
    entries = tuple(
        SelectedEntry(
            a,
            freeze(e),
            freeze(approvals[e["entry_id"]]),
            knowledge["knowledge_version"],
            approval_policy_ref,
            expected_manifest_sha256,
            manifest["synthetic"],
        )
        for a in AREAS
        for e in sorted(knowledge[f"{a}_entries"], key=lambda e: e["entry_id"])
    )
    return KnowledgeV1(entries, freeze(manifest), expected_manifest_sha256, str(bundle_dir))

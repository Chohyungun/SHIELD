"""단위시험용 Selection port 모사. 실제 D 로더 검증은 별도 통합시험에서 한다."""

from types import SimpleNamespace


class SyntheticKnowledgePort(SimpleNamespace):
    def _select(self, area, identifiers, kind, context):
        byid = {e.payload["entry_id"]: e for e in self.entries}
        memo = {}

        def issues(eid):
            if eid not in memo:
                e = byid[eid]
                result = {}
                if e.area == "extension":
                    result[(eid, None)] = {
                        "entry_id": eid,
                        "condition": None,
                        "reason": "extension_disabled",
                    }
                for key, accepted in e.payload["scope"]["constraints"].items():
                    if key not in context or context[key] not in accepted:
                        result[(eid, key)] = {
                            "entry_id": eid,
                            "condition": key,
                            "reason": "missing" if key not in context else "mismatch",
                            "accepted": accepted,
                            "actual": context.get(key),
                        }
                for dep in e.payload["dependencies"]:
                    result.update(issues(dep["entry_id"]))
                memo[eid] = result
            return memo[eid]

        groups = {key: [] for key in ("eligible", "unknown_scope", "outside_scope")}
        scope_issues = {}
        for e in self.entries:
            key = "category_id" if area == "domain" else "concept_id"
            if e.area != area or e.payload[key] not in identifiers or e.payload["kind"] != kind:
                continue
            eid = e.payload["entry_id"]
            reasons = list(issues(eid).values())
            bucket = (
                "outside_scope"
                if any(i["reason"] == "mismatch" for i in reasons)
                else "unknown_scope"
                if reasons
                else "eligible"
            )
            groups[bucket].append(e)
            if reasons:
                scope_issues[eid] = reasons
        return SimpleNamespace(
            **groups,
            context=context,
            scope_issues=scope_issues,
            manifest_sha256=self.manifest_sha256,
            knowledge_version=self.manifest["knowledge_version"],
        )

    def select_domain(self, category_id, kind, context):
        return self._select("domain", [category_id], kind, context)

    def select_common(self, concept_ids, kind, context):
        return self._select("common", concept_ids, kind, context)

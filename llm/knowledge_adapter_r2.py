"""Explicit pinned loader-v2 consumer; shared Selection content, revised provenance."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

KINDS = {"definition", "observation", "check", "cause", "action"}
SCOPE_KEYS = {"substrate", "coating_product", "inspection_area", "exposure", "process_stage"}
RELATIONS = {"domain": "direct", "common": "common_reference", "extension": "extension_reference"}


from llm.knowledge_adapter import StrictFailure


def plain(value):
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def encoded(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def bounded_integers(value):
    if type(value) is int and abs(value) > 2**53 - 1:
        raise StrictFailure("TYPE_MISMATCH", "S1의 언어 간 정확 정수 범위 밖")
    if isinstance(value, dict):
        for child in value.values():
            bounded_integers(child)
    if isinstance(value, list):
        for child in value:
            bounded_integers(child)



@dataclass(frozen=True)
class LoaderIdentity:
    """Application-trusted profile bytes, source pin and explicitly selected release."""

    snapshot: Path
    pin_raw: bytes = field(repr=False)
    expected_pin_sha256: str
    release_commit: str
    module: object = field(repr=False, compare=False)

    @property
    def pin(self):
        return json.loads(self.pin_raw)

    @property
    def scope_authority(self):
        pin = self.pin
        return (f"{pin['loader_profile']};oracle={pin['oracle_commit']};"
                f"release={self.release_commit};profile_sha256={sha(self.pin_raw)};type=Selection")

    def verify_sources(self):
        if sha(self.pin_raw) != self.expected_pin_sha256:
            raise StrictFailure("BUNDLE_HASH_MISMATCH", "loader profile pin mismatch", stage="knowledge")
        pin = self.pin
        if (pin.get("loader_profile") != "nova508.knowledge-loader.v2"
                or pin.get("reader_profile") != "nova508.s1.json-reader.v1"
                or pin.get("time_profile") != "nova508.knowledge-review-time.rfc3339.v1"
                or re.fullmatch(r"[0-9a-f]{40}", pin.get("oracle_commit", "")) is None
                or re.fullmatch(r"[0-9a-f]{40}", self.release_commit) is None):
            raise StrictFailure("UNSUPPORTED_VERSION", "unsupported loader profile", stage="knowledge")
        for path, ref in pin["source_files"].items():
            target = self.snapshot / path
            if (Path(path).is_absolute() or ".." in Path(path).parts
                    or target.is_symlink() or self.snapshot not in target.resolve().parents):
                raise StrictFailure("BUNDLE_HASH_MISMATCH", "invalid source path", stage="knowledge")
            try:
                raw = target.read_bytes()
            except OSError as exc:
                raise StrictFailure("BUNDLE_HASH_MISMATCH", "loader source unavailable", stage="knowledge") from exc
            if len(raw) != ref["size_bytes"] or sha(raw) != ref["sha256"]:
                raise StrictFailure("BUNDLE_HASH_MISMATCH", "loader source pin mismatch", stage="knowledge")

    @classmethod
    def from_snapshot(cls, snapshot, *, pin_raw, expected_pin_sha256, release_commit):
        snapshot = Path(snapshot).resolve()
        provisional = cls(snapshot, pin_raw, expected_pin_sha256, release_commit, None)
        provisional.verify_sources()
        # Private package isolates the pinned relative imports from any server runtime.
        package_name = "_nova508_knowledge_" + sha(str(snapshot).encode())[:16]
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(snapshot / "server/report")]
            sys.modules[package_name] = package
        module = importlib.import_module(package_name + ".knowledge_v1_r2")
        if Path(module.__file__).resolve() != snapshot / "server/report/knowledge_v1_r2.py":
            raise StrictFailure("BUNDLE_HASH_MISMATCH", "loader import source mismatch", stage="knowledge")
        return cls(snapshot, pin_raw, expected_pin_sha256, release_commit, module)

    def load(self, bundle_dir, expected_manifest_sha256, policy, *, purpose="phone_distribution", allow_synthetic=True):
        self.verify_sources()
        try:
            return self.module.load_knowledge_v1(
                bundle_dir, expected_manifest_sha256, policy, purpose, allow_synthetic
            )
        except Exception as exc:
            if str(getattr(exc, "code", "")).startswith("K_"):
                raise StrictFailure(exc.code, str(exc), stage="knowledge") from exc
            raise

@dataclass(frozen=True)
class KnowledgeAdapter:
    """검증된 D port를 받는다. 검증되지 않은 모델 JSON에서 구성하면 안 된다."""

    manifest_sha256: str
    policy: str
    knowledge_version: str
    entries_json: bytes
    class_map_json: bytes
    validated_port: object = field(repr=False, compare=False)
    scope_authority: str

    @classmethod
    def from_validated(
        cls, kb, *, expected_manifest_sha256: str, policy: str, loader: LoaderIdentity, mode="synthetic_fixture"
    ):
        if mode != "synthetic_fixture":
            raise StrictFailure(
                "UNSUPPORTED_VERSION", "production 어댑터는 미지원", stage="knowledge"
            )
        if not isinstance(loader, LoaderIdentity) or type(kb) is not loader.module.KnowledgeV1:
            raise StrictFailure("UNSUPPORTED_VERSION", "pinned loader-v2 object required", stage="knowledge")
        loader.verify_sources()
        m = plain(kb.manifest)
        bounded_integers(m)
        if (
            kb.manifest_sha256 != expected_manifest_sha256
            or m.get("synthetic") is not True
            or m.get("purpose") != "phone_distribution"
        ):
            raise StrictFailure(
                "BUNDLE_HASH_MISMATCH", "합성 폰 배포본 pin/목적 불일치", stage="knowledge"
            )
        rows, ids = [], set()
        for selected in kb.entries:
            e, a = plain(selected.payload), plain(selected.approval)
            bounded_integers(e)
            if (
                selected.synthetic is not True
                or selected.manifest_sha256 != expected_manifest_sha256
                or selected.approval_policy_ref != policy
                or selected.knowledge_version != m["knowledge_version"]
            ):
                raise StrictFailure("BUNDLE_HASH_MISMATCH", "항목과 묶음 판본 불일치")
            if e["entry_id"] in ids:
                raise StrictFailure("UNKNOWN_ID", "중복 지식 ID")
            ids.add(e["entry_id"])
            if e["entry_sha256"] != sha(
                encoded({k: v for k, v in e.items() if k != "entry_sha256"})
            ):
                raise StrictFailure("EVIDENCE_VERSION_MISMATCH", "D canonical entry hash 불일치")
            if (
                selected.area not in RELATIONS
                or e["relation"] != RELATIONS[selected.area]
                or e["kind"] not in KINDS
            ):
                raise StrictFailure("RELATION_DISABLED", "영역/종류/관계 불일치")
            if (
                a.get("decision") != "approve"
                or a.get("actor_type") != "human"
                or a.get("unresolved") != "none"
                or not all(
                    a.get(k) is True for k in ("semantic_review", "scope_review", "class_review")
                )
                or not all(a.get(k) for k in ("approver", "role", "decided_at"))
            ):
                raise StrictFailure("UNAPPROVED_EVIDENCE", "합성 모사 원장 조건 불충족")
            if not e["scope"]["constraints"] and a.get("general_scope_approved") is not True:
                raise StrictFailure("UNKNOWN_APPLICABILITY", "일반 적용 승인 없음")
            rows.append({"area": selected.area, "payload": e, "approval": a})
        # D 로더의 권리·출처·sidecar 검증을 대체하지 않는다. 검증된 port만 수용한다.
        return cls(
            expected_manifest_sha256,
            policy,
            m["knowledge_version"],
            encoded(rows),
            encoded(m["class_map"]),
            kb,
            loader.scope_authority,
        )

    def retrieve(
        self,
        *,
        request_id: str,
        category_ids: set[int],
        context: dict,
        common_concepts=("GEN",),
        query="",
    ) -> dict:
        rows = json.loads(self.entries_json)
        byid = {r["payload"]["entry_id"]: r for r in rows}
        # 지식 로더가 검증한 Selection bucket/전이 조건 사유를 그대로 소비한다.
        # depth_observation은 사건 관찰이며 D 적용 조건으로 변환하지 않는다.
        context = {k: v for k, v in context.items() if k in SCOPE_KEYS}
        states, issues = {}, {}
        selections = 0
        try:
            for kind in sorted(KINDS):
                selected = [
                    self.validated_port.select_domain(category, kind, context)
                    for category in sorted(category_ids)
                ]
                selected.append(
                    self.validated_port.select_common(
                        tuple(sorted(set(common_concepts))), kind, context
                    )
                )
                for selection in selected:
                    selections += 1
                    if (
                        selection.manifest_sha256 != self.manifest_sha256
                        or selection.knowledge_version != self.knowledge_version
                        or plain(selection.context) != context
                    ):
                        raise StrictFailure("BUNDLE_HASH_MISMATCH", "Selection 판본/context 불일치")
                    for bucket in ("eligible", "unknown_scope", "outside_scope"):
                        for entry in getattr(selection, bucket):
                            e = plain(entry.payload)
                            eid = e["entry_id"]
                            if eid not in byid or e != byid[eid]["payload"] or eid in states:
                                raise StrictFailure(
                                    "EVIDENCE_VERSION_MISMATCH", "Selection 항목 불일치/중복"
                                )
                            states[eid] = bucket
                            issues[eid] = plain(selection.scope_issues.get(eid, ()))
                            if (bucket == "eligible") != (not issues[eid]):
                                raise StrictFailure(
                                    "UNKNOWN_APPLICABILITY", "Selection bucket/조건 사유 불일치"
                                )
        except Exception as exc:
            # D 오류를 빈 결과나 v0로 바꾸지 않는다.
            if str(getattr(exc, "code", "")).startswith("K_"):
                raise StrictFailure(exc.code, str(exc), stage="knowledge") from exc
            raise
        items, excluded = [], []
        for eid in sorted(byid):
            row, bucket = byid[eid], states.get(eid)
            state = {
                "eligible": "matched",
                "unknown_scope": "unknown",
                "outside_scope": "outside",
            }.get(bucket)
            e, area = row["payload"], row["area"]
            reason = None
            if area == "extension":
                reason = "extension_disabled"
            elif area == "domain" and e["category_id"] not in category_ids:
                reason = "different_category"
            elif area == "common" and e["concept_id"] not in common_concepts:
                reason = "unrequested_concept"
            elif area == "common" and e["kind"] == "cause":
                reason = "common_not_direct_cause"
            elif e["kind"] == "cause" and e.get("category_id") == 302:
                reason = "scratch_direct_cause_unavailable"
            elif state == "outside":
                reason = "outside"
            if reason:
                excluded.append(
                    {
                        "entry_id": eid,
                        "reason": reason,
                        "selection_bucket": bucket,
                        "scope_issues": issues.get(eid, []),
                    }
                )
                continue
            if bucket is None:
                raise StrictFailure("UNKNOWN_APPLICABILITY", "D Selection에 없는 검색 항목")
            items.append(
                {
                    "handle": f"e{len(items)}",
                    "entry_id": eid,
                    "entry_sha256": e["entry_sha256"],
                    "kind": e["kind"],
                    "relation": e["relation"],
                    "area": area,
                    "category_id": e["category_id"] if area == "domain" else None,
                    "applicability": state,
                    "source": e["source"],
                    "scope": e["scope"] if state == "matched" else None,
                    "selection_bucket": bucket,
                    "scope_issues": issues[eid],
                    "dependencies": e["dependencies"],
                    "text": e["text"] if state == "matched" else None,
                    "rank": len(items) + 1,
                    "score": None,
                }
            )
        query_record = {
            "schema": "nova508.llm.retrieval-query.v1",
            "question_as_data": query,
            "category_ids": sorted(category_ids),
            "context": context,
            "common_concepts": sorted(set(common_concepts)),
        }
        config = {
            "schema": "nova508.llm.synthetic-retrieval.v2",
            "scope_authority": self.scope_authority,
            "scope_keys": sorted(SCOPE_KEYS),
            "class_map_sha256": sha(self.class_map_json),
            "ranking_mode": "synthetic_id_order_not_embedding",
            "extension_enabled": False,
            "parent_reference_enabled": False,
            "scratch_direct_cause_enabled": False,
            "common_cause_enabled": False,
        }
        return {
            "request_id": request_id,
            "knowledge_version": self.knowledge_version,
            "manifest_sha256": self.manifest_sha256,
            "approval_policy_ref": self.policy,
            "synthetic": True,
            "ranking_mode": "synthetic_id_order_not_embedding",
            "query": query_record,
            "query_sha256": sha(encoded(query_record)),
            "retrieval_config": config,
            "retrieval_config_sha256": sha(encoded(config)),
            "index_sha256": None,
            "index_reason": "not_applicable_synthetic_id_order_no_embedding_index",
            "items": items,
            "excluded": excluded,
            "selection_calls": selections,
        }

"""Explicit loader v2 validation; immutable wire v1 with bounded JSON and review times."""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from pathlib import Path

from pydantic import ValidationError

from .knowledge_v1_schema import AREAS, FILES, KINDS, MAX_INTEGER, MODELS
from .knowledge_v1_validation import KnowledgeV1Error

MAX_ENTRIES = 4096
MAX_DEPENDENCIES = 16384
MAX_DEPENDENCY_DEPTH = 128


LOADER_PROFILE = "nova508.knowledge-loader.v2"
READER_PROFILE = "nova508.s1.json-reader.v1"
TIME_PROFILE = "nova508.knowledge-review-time.rfc3339.v1"
MAX_JSON_DEPTH = 64
MAX_NUMBER_TOKEN = 64
MAX_EXPONENT_DIGITS = 4
NUMBER_CHARS = frozenset("0123456789+-.eE")
TIME_PATTERN = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})T"
    r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.[0-9]+)?(?P<zone>Z|[+-][0-9]{2}:[0-9]{2})"
)


def fail(code, detail):
    # Invalid Unicode must never break serialization of the rejection itself.
    safe = str(detail).encode("utf-8", errors="backslashreplace").decode("utf-8")
    raise KnowledgeV1Error(code, safe)


def scalar_string(value, code="K_JSON"):
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        fail(code, "lone surrogate in string")


def unicode_tree(value, *, max_depth=None):
    """Check keys and values iteratively; root scalar depth 0, root container depth 1."""
    pending = [(value, 0)]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, str):
            scalar_string(node)
        elif isinstance(node, (dict, list, tuple)):
            depth += 1
            if max_depth is not None and depth > max_depth:
                fail("K_JSON", "canonical nesting depth")
            if isinstance(node, dict):
                for key in node:
                    if isinstance(key, str):
                        scalar_string(key)
                children = node.values()
            else:
                children = node
            pending.extend((child, depth) for child in children)


def prescan(text):
    """Reader v1 limits, before syntax/duplicates/constants, excluding all string content."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if c in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                fail("K_JSON", "reader limit: nesting depth")
        elif c in "]}":
            depth = max(0, depth - 1)
        elif c == "-" or "0" <= c <= "9":
            j = i
            while j < n and text[j] in NUMBER_CHARS:
                j += 1
            token = text[i:j]
            if len(token) > MAX_NUMBER_TOKEN:
                fail("K_JSON", "reader limit: number token length")
            e = min((p for p in (token.find("e"), token.find("E")) if p >= 0), default=-1)
            if e >= 0:
                k = e + 1
                if k < len(token) and token[k] in "+-":
                    k += 1
                start = k
                while k < len(token) and "0" <= token[k] <= "9":
                    k += 1
                if k - start > MAX_EXPONENT_DIGITS:
                    fail("K_JSON", "reader limit: exponent digits")
            i = j
            continue
        i += 1


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> bytes:
    unicode_tree(value, max_depth=MAX_JSON_DEPTH)

    def check(v):
        if type(v) is int and not -MAX_INTEGER <= v <= MAX_INTEGER:
            fail("K_SCHEMA", "integer outside interoperable canonical range")
        if isinstance(v, dict):
            for item in v.values():
                check(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                check(item)

    try:
        check(value)
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except RecursionError:
        fail("K_JSON", "canonical runtime recursion limit")


def entry_hash(entry: dict) -> str:
    return sha256(canonical({k: v for k, v in entry.items() if k != "entry_sha256"}))


def strict_json(raw: bytes):
    def pairs(rows):
        result = {}
        for k, v in rows:
            if k in result:
                fail("K_JSON", f"duplicate key: {k}")
            result[k] = v
        return result

    def invalid(token):
        fail("K_JSON", f"non-finite number: {token}")

    try:
        text = raw.decode("utf-8")
        prescan(text)
        obj = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except (UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, KnowledgeV1Error):
            raise
        fail("K_JSON", str(exc))
    unicode_tree(obj)
    return obj


def parse_document(name, raw):
    obj = strict_json(raw)
    try:
        MODELS[name].model_validate_json(raw, strict=True)
    except ValidationError as exc:
        raise KnowledgeV1Error("K_SCHEMA", f"{name}: {exc}") from exc
    return obj


def unique(rows, key):
    out = {}
    for r in rows:
        if r[key] in out:
            fail("K_DUPLICATE", f"{key}: {r[key]}")
        out[r[key]] = r
    return out


def dependency_order(entries):
    """Dependency-first order in O(V+E), with explicit size/depth failures."""
    if (
        len(entries) > MAX_ENTRIES
        or sum(len(e["dependencies"]) for e in entries.values()) > MAX_DEPENDENCIES
    ):
        fail("K_DEPENDENCY_LIMIT", "entry/edge budget exceeded")
    dependents = {eid: [] for eid in entries}
    remaining = {}
    depth = dict.fromkeys(entries, 1)
    for eid, e in entries.items():
        deps = [d["entry_id"] for d in e["dependencies"] if d["entry_id"] in entries]
        remaining[eid] = len(deps)
        for target in deps:
            dependents[target].append(eid)
    queue = deque(eid for eid, n in remaining.items() if not n)
    order = []
    while queue:
        eid = queue.popleft()
        if depth[eid] > MAX_DEPENDENCY_DEPTH:
            fail("K_DEPENDENCY_LIMIT", "dependency path exceeds 128 entries")
        order.append(eid)
        for child in dependents[eid]:
            depth[child] = max(depth[child], depth[eid] + 1)
            remaining[child] -= 1
            if not remaining[child]:
                queue.append(child)
    if len(order) != len(entries):
        fail("K_DEPENDENCY_CYCLE", "cyclic dependencies")
    return order


def counts(knowledge):
    return {
        a: {k: sum(e["kind"] == k for e in knowledge[f"{a}_entries"]) for k in KINDS} for a in AREAS
    }


def checked_time(value):
    match = TIME_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        fail("K_SCHEMA", "review timestamp grammar")
    year, month, day = (int(match[k]) for k in ("year", "month", "day"))
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    max_day = days[month - 1] if 1 <= month <= 12 else 0
    if not (1 <= year <= 9999 and 1 <= day <= max_day):
        fail("K_SCHEMA", "review timestamp calendar")
    if int(match["hour"]) > 23 or int(match["minute"]) > 59 or int(match["second"]) > 59:
        fail("K_SCHEMA", "review timestamp clock range")
    zone = match["zone"]
    if zone not in (None, "Z") and (int(zone[1:3]) > 23 or int(zone[4:6]) > 59):
        fail("K_SCHEMA", "review timestamp offset range")


class BundleDocuments(dict):
    def __init__(self, docs, raw):
        super().__init__(docs)
        self.raw = raw


def read_bundle(
    directory, expected_manifest_sha256, approval_policy_ref, purpose, allow_synthetic=False
):
    """Returns fresh raw objects, never coerces or rewrites hash-bound input."""
    root = Path(directory).absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        fail("K_PATH", "symlink in bundle path")
    if not root.is_dir():
        fail("K_PATH", "bundle directory missing")
    expected = set(FILES) | {"manifest.json"}
    if {p.name for p in root.iterdir()} != expected:
        fail("K_PATH", "bundle must contain exactly six fixed files")
    raw = {}
    for name in sorted(expected):
        p = root / name
        if p.is_symlink() or not p.is_file():
            fail("K_PATH", f"not a regular bundle file: {name}")
        raw[name] = p.read_bytes()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256 or ""):
        fail("K_MANIFEST_HASH", "external expected hash required")
    if sha256(raw["manifest.json"]) != expected_manifest_sha256:
        fail("K_MANIFEST_HASH", "manifest differs from external pin")
    docs = {n: parse_document(n, b) for n, b in raw.items()}
    manifest = docs["manifest.json"]
    if manifest["synthetic"] and not allow_synthetic:
        fail("K_SYNTHETIC", "synthetic bundle rejected by production loader")
    if manifest["purpose"] != purpose:
        fail("K_PURPOSE", "bundle purpose differs from caller purpose")
    if (
        not approval_policy_ref
        or docs["approvals.json"]["approval_policy_ref"] != approval_policy_ref
    ):
        fail("K_POLICY", "approval policy differs from external pin")
    if set(manifest["files"]) != set(FILES):
        fail("K_SCHEMA", "manifest file list differs")
    for name in FILES:
        actual = {"file_sha256": sha256(raw[name]), "size_bytes": len(raw[name])}
        if manifest["files"][name] != actual:
            fail("K_FILE_HASH", name)
    knowledge = docs["knowledge.json"]
    if knowledge["knowledge_version"] != manifest["knowledge_version"]:
        fail("K_SCHEMA", "knowledge version differs")
    if manifest["counts"] != counts(knowledge):
        fail("K_SCHEMA", "manifest area/kind counts differ")
    if set(manifest["inputs"]) != {"original", "ai_review"}:
        fail("K_SCHEMA", "input identities required")
    return BundleDocuments(docs, raw)


def validate_entries(docs):
    """Global corruption raises. Ordinary ineligibility returns per-entry reason codes."""
    m, k = docs["manifest.json"], docs["knowledge.json"]
    entries = unique([e for a in AREAS for e in k[f"{a}_entries"]], "entry_id")
    sources = unique(docs["sources.json"]["sources"], "source_id")
    evidence = unique(docs["evidence.json"]["evidence"], "chunk_id")
    rights = unique(docs["rights.json"]["rights"], "rights_id")
    approvals = unique(docs["approvals.json"]["approvals"], "entry_id")
    cm = m["class_map"]
    cats = cm["registered_category_ids"]
    if len(set(cats)) != len(cats) or not cats:
        fail("K_CLASS_MAP", "registered category IDs must be unique and nonempty")
    unique(cm["index_to_category"], "class_index")
    if any(x["category_id"] not in cats for x in cm["index_to_category"]):
        fail("K_CLASS_MAP", "unregistered category in index map")
    if cm["name"] == "e01-scratch-nc1-v1" and cm["index_to_category"] != [
        {"class_index": 0, "category_id": 302}
    ]:
        fail("K_CLASS_MAP", "E01 is index 0 -> category 302")
    bindings = {
        f"{n}_sha256": m["files"][f"{n}.json"]["file_sha256"]
        for n in ("sources", "evidence", "rights")
    }
    for ev in evidence.values():
        if ev["source_id"] not in sources or sha256(ev["quote"].encode()) != ev["quote_sha256"]:
            fail("K_EVIDENCE", f"source/quote mismatch: {ev['chunk_id']}")
        checked_time(ev["validation"]["checked_at"])
    for r in rights.values():
        if r["source_id"] not in sources:
            fail("K_RIGHTS", "unknown rights source")
        checked_time(r["reviewed_at"])
    for a in approvals.values():
        if a["entry_id"] not in entries or a["bindings"] != bindings:
            fail("K_APPROVAL_BINDING", "approval entry or bound sidecar differs")
        if a["entry_sha256"] != entries[a["entry_id"]]["entry_sha256"]:
            fail("K_APPROVAL_BINDING", "approval binds a different entry hash")
        if a["decided_at"] is not None:
            checked_time(a["decided_at"])
    excluded = {}
    for eid, e in entries.items():
        if e["entry_sha256"] != entry_hash(e):
            fail("K_ENTRY_HASH", eid)
        if e.get("category_id") is not None and e["category_id"] not in cats:
            fail("K_CLASS_MAP", f"unregistered category: {eid}")
        if any(v is None for v in e["scope"]["constraints"].values()):
            fail("K_SCHEMA", "scope constraint cannot be null; omit it")
        p = e["provenance"]
        if (
            p["original_file_sha256"] != m["inputs"]["original"]
            or p["ai_review_file_sha256"] != m["inputs"]["ai_review"]
        ):
            fail("K_INPUT_HASH", eid)
        s, ev, r = (
            sources.get(e["source"]["source_id"]),
            evidence.get(e["chunk_id"]),
            rights.get(e["rights_id"]),
        )
        if s is None or ev is None or r is None:
            fail("K_EVIDENCE", f"missing source/evidence/rights: {eid}")
        want = {
            key: ev[key]
            for key in ("source_id", "pdf_page", "printed_page", "section", "quote_sha256")
        }
        want["pdf_sha256"] = s["pdf_sha256"]
        if e["source"] != want or r["source_id"] != s["source_id"]:
            fail("K_EVIDENCE", f"source/page/quote/rights mismatch: {eid}")
        a = approvals.get(eid)
        why = []
        if a is None or a["decision"] != "approve":
            why.append("K_NOT_APPROVED")
        elif a["actor_type"] != "human" or not all(
            a[v] for v in ("approver", "role", "decided_at")
        ):
            why.append("K_NOT_HUMAN")
        elif a["unresolved"] != "none" or not all(
            a[v] for v in ("semantic_review", "scope_review", "class_review")
        ):
            why.append("K_REVIEW_PENDING")
        elif not e["scope"]["constraints"] and not a["general_scope_approved"]:
            why.append("K_SCOPE_APPROVAL")
        if ev["validation"]["result"] != "pass":
            why.append("K_EXCERPT_PENDING")
        if (
            r["status"] != "allowed"
            or not r["conditions_satisfied"]
            or m["purpose"] not in r["allowed_purposes"]
            or m["audience"] not in r["audience"]
        ):
            why.append("K_RIGHTS_DENIED")
        if why:
            excluded[eid] = why
    # Validate hashes, then propagate exclusions once in dependency-first order.
    order = dependency_order(entries)
    for eid, e in entries.items():
        unique(e["dependencies"], "entry_id")
        for dep in e["dependencies"]:
            target = entries.get(dep["entry_id"])
            if target is None:
                excluded.setdefault(eid, []).append("K_DEPENDENCY_MISSING")
                continue
            if target["entry_sha256"] != dep["entry_sha256"]:
                fail("K_DEPENDENCY_HASH", eid)
    for eid in order:
        if eid not in excluded and any(
            d["entry_id"] in excluded for d in entries[eid]["dependencies"]
        ):
            excluded[eid] = ["K_DEPENDENCY_UNAPPROVED"]
    return entries, approvals, excluded

"""Edition 2 of the S1 D-oracle comparison catalog (SYN only, new directory only).

Edition-1 inputs, including the app bundle, are copied from committed edition-1 Git objects and
checked against the pinned edition-1 catalog; edition-1 expected bytes must come out unchanged.
Expected values come only from the D implementation (edition-1 ``run_oracle`` plus
``validate_entries`` for the exclusion reasons behind ``K_INELIGIBLE_BUNDLE``). Bundle sealing
below is authoring, never judgement. No loader, app asset, model or phone is touched.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

from server.report.knowledge_v1_schema import AREAS, FILES
from server.report.knowledge_v1_validation import (
    canonical,
    counts,
    entry_hash,
    read_bundle,
    sha256,
    strict_json,
    validate_entries,
)
from server.tools import s1_syn_bundle as v1

PRODUCER = "server/tools/s1_syn_bundle_v2.py"
V1_PRODUCER = "server/tools/s1_syn_bundle.py"
V1_PRODUCER_COMMIT = "335d8d2bc27843c3a6d45ebce604a391b6ae9716"
V1_DATA_COMMIT = "e473163374a5cd68fd3898ed4533711ffa72b90d"
V1_DIR = "server/knowledge_v1_s1/20261116"
V1_CATALOG_SHA = "51a1b1561da084aa813f786237cb929f2abe3494b548becbc58a0fc7e99bf8a1"
APP_MANIFEST_SHA = "07c7e9dcb0970e8d63924a4764557d840e04d54998ef1b5a39cc5085fc5e4d91"
DATASET = "SYN-S1-20261116b"
BUNDLE = (*FILES, "manifest.json")
# Edition-1 inputs reused byte for byte. candidates/ and export_checks.json stay edition-1
# provenance (export proof bound to the pdftotext build); no edition-2 case reads them.
COPY_PREFIXES = ("app/", "jvm/", "rejections/", "integers/", "maps/", "support/")
VAL = "server/report/knowledge_v1_validation.py"
SEL = "server/report/knowledge_v1.py"
SCH = "server/report/knowledge_v1_schema.py"
E01 = "SYN-E01-D01-definition"
KW = ("expected_manifest_sha256", "approval_policy_ref", "purpose", "allow_synthetic")


def rule(path, lines, code, what):
    return {"file": path, "lines": lines, "code": code, "rule": what}


def change(base, edits, resealed, rules, note=None):
    out = {"base": base, "edits": edits, "resealed": resealed, "rule": rules}
    if note:
        out["note"] = note
    return out


def run_oracle(root, inputs):
    """Edition-1 oracle; for K_INELIGIBLE_BUNDLE also D's own per-entry exclusion reasons."""
    result = v1.run_oracle(root, inputs)
    if result.get("error_code") == "K_INELIGIBLE_BUNDLE":
        b = inputs["bundle"]
        docs = read_bundle(
            root / b["bundle_dir"],
            b["expected_manifest_sha256"],
            b["approval_policy_ref"],
            b["purpose"],
            b["allow_synthetic"],
        )
        result["excluded"] = validate_entries(docs)[2]
    return result


def identity(raw):
    return {"file_sha256": sha256(raw), "size_bytes": len(raw)}


def reseal(docs):
    """Rebind an authored edit: entry/dependency hashes, approval hash and sidecar bindings,
    manifest file identities and counts. Approval decisions and every other field stay."""
    k = docs["knowledge.json"]
    rows = [e for a in AREAS for e in k[a + "_entries"]]
    byid = {e["entry_id"]: e for e in rows}
    done = set()
    while len(done) < len(rows):
        progress = False
        for e in rows:
            deps = [d for d in e["dependencies"] if d["entry_id"] in byid]
            if id(e) in done or any(id(byid[d["entry_id"]]) not in done for d in deps):
                continue
            for d in deps:
                d["entry_sha256"] = byid[d["entry_id"]]["entry_sha256"]
            e["entry_sha256"] = entry_hash(e)
            done.add(id(e))
            progress = True
        if not progress:
            raise ValueError("reseal needs an acyclic authored dependency graph")
    raw = {n: canonical(docs[n]) for n in FILES if n != "approvals.json"}
    bindings = {n + "_sha256": sha256(raw[n + ".json"]) for n in ("sources", "evidence", "rights")}
    for a in docs["approvals.json"]["approvals"]:
        if a["entry_id"] in byid:
            a["entry_sha256"] = byid[a["entry_id"]]["entry_sha256"]
        a["bindings"] = dict(bindings)
    raw["approvals.json"] = canonical(docs["approvals.json"])
    m = docs["manifest.json"]
    m["files"] = {n: identity(raw[n]) for n in FILES}
    m["counts"] = counts(k)
    raw["manifest.json"] = canonical(m)
    return raw


def rehash(docs, eid):
    """Recompute one entry's own hash and its approval only; dependents stay stale on purpose."""
    e = next(
        x for a in AREAS for x in docs["knowledge.json"][a + "_entries"] if x["entry_id"] == eid
    )
    e["entry_sha256"] = entry_hash(e)
    for a in docs["approvals.json"]["approvals"]:
        if a["entry_id"] == eid:
            a["entry_sha256"] = e["entry_sha256"]


def sync(docs, raw=None):
    """Encode (no range check) and refresh manifest file identities in place, then the pin."""
    raw = dict(raw or {})
    for n in FILES:
        raw.setdefault(n, v1.encoded(docs[n]))
        if n in docs["manifest.json"]["files"]:
            docs["manifest.json"]["files"][n] = identity(raw[n])
    raw["manifest.json"] = v1.encoded(docs["manifest.json"])
    return raw


def entry(docs, eid):
    return next(
        e for a in AREAS for e in docs["knowledge.json"][a + "_entries"] if e["entry_id"] == eid
    )


def approval(docs, eid):
    return next(a for a in docs["approvals.json"]["approvals"] if a["entry_id"] == eid)


def git(repo, *args, text=False):
    return subprocess.check_output(["git", *args], cwd=repo, text=text)


# Edition-1 rejection inputs, described from s1_syn_bundle.py (335d8d2) for consumers.
V1_CHANGES = {
    "REJECT-missing-file": (
        ["rights.json removed from the bundle directory"],
        [],
        [rule(VAL, "156-158", "K_PATH", "exactly six fixed files")],
    ),
    "REJECT-extra-file": (
        ["extra.json with bytes {} added to the bundle directory"],
        [],
        [rule(VAL, "156-158", "K_PATH", "exactly six fixed files")],
    ),
    "REJECT-duplicate-key": (
        ['knowledge.json: second root key "schema_version" appended before the final brace'],
        ["manifest files", "external manifest pin"],
        [rule(VAL, "57-63", "K_JSON", "duplicate key when an object closes")],
    ),
    "REJECT-content-hash": (
        ["knowledge.json: one trailing space appended (size also +1)"],
        [],
        [rule(VAL, "182-185", "K_FILE_HASH", "manifest file sha256 and size")],
    ),
    "REJECT-file-size": (
        ["manifest.json: files[knowledge.json].size_bytes + 1"],
        ["external manifest pin"],
        [rule(VAL, "182-185", "K_FILE_HASH", "manifest file sha256 and size (size part)")],
    ),
    "REJECT-policy": (
        ["loader argument approval_policy_ref = SYN-other-policy"],
        [],
        [rule(VAL, "175-179", "K_POLICY", "approval policy equals external pin")],
    ),
    "REJECT-purpose": (
        ["loader argument purpose = rag_index"],
        [],
        [rule(VAL, "173-174", "K_PURPOSE", "bundle purpose equals caller purpose")],
    ),
    "REJECT-synthetic-disabled": (
        ["loader argument allow_synthetic = false"],
        [],
        [rule(VAL, "171-172", "K_SYNTHETIC", "synthetic bundle needs explicit allowance")],
    ),
    "REJECT-external-manifest-pin": (
        ["loader argument expected_manifest_sha256 = sha256(support/config.json)"],
        [],
        [rule(VAL, "167-168", "K_MANIFEST_HASH", "manifest bytes equal external pin")],
    ),
    "REJECT-map-index": (
        ["manifest.json: class_map.index_to_category[0].category_id 302 -> 9000"],
        ["external manifest pin"],
        [rule(VAL, "209-210", "K_CLASS_MAP", "index map uses registered categories")],
        (
            "9000 is unregistered, so the general rule fires before the E01 rule (211-214); "
            "REJECT-map-e01-rule isolates the E01 rule"
        ),
    ),
    "REJECT-map-category": (
        ["knowledge.json: first domain entry category_id 302 -> 9000"],
        [
            "entry hashes",
            "approvals regenerated",
            "manifest files",
            "counts",
            "external manifest pin",
        ],
        [rule(VAL, "238-239", "K_CLASS_MAP", "entry category is registered")],
    ),
    "INT-canonical-max-plus-one": (
        ['primitive {"value": 9007199254740992} (2^53)'],
        [],
        [rule(VAL, "36-38", "K_SCHEMA", "canonical integers within +-(2^53 - 1)")],
    ),
    "INT-canonical-min-minus-one": (
        ['primitive {"value": -9007199254740992} (-2^53)'],
        [],
        [rule(VAL, "36-38", "K_SCHEMA", "canonical integers within +-(2^53 - 1)")],
    ),
    "LOAD-path129-jvm": (
        ["authored 129-entry linear dependency chain (path128-jvm plus one link), sealed"],
        [],
        [rule(VAL, "18, 113-114", "K_DEPENDENCY_LIMIT", "dependency path <= 128 entries")],
    ),
    "QUERY-category-is-index": (
        ["select_domain(category_id=0)"],
        [],
        [rule(SEL, "140-144", "K_QUERY", "category must be a registered int")],
    ),
    "QUERY-bool-index": (
        ["category_for_index(true)"],
        [],
        [rule(SEL, "58-59", "K_QUERY", "class index must be int, not bool")],
        (
            "true == 1 is also unregistered (63), so the type rule is not isolated here; "
            "QUERY-false-index isolates it"
        ),
    ),
    "QUERY-unregistered-index": (
        ["category_for_index(1)"],
        [],
        [rule(SEL, "63", "K_QUERY", "registered class index")],
    ),
    "QUERY-context-number": (
        ["context.substrate = 1 (number)"],
        [],
        [rule(SEL, "68-72", "K_QUERY", "context values are non-blank strings")],
    ),
    "QUERY-kind-unknown": (
        ["kind = repair"],
        [],
        [rule(SEL, "66-67", "K_QUERY", "kind is one of five")],
    ),
}
for _label, _token in [
    ("zero", "0"),
    ("negative", "-1"),
    ("decimal", "302.0"),
    ("exponent", "302e0"),
    ("bool", "true"),
    ("max-plus-one", "9007199254740992"),
]:
    V1_CHANGES["INT-category-" + _label] = (
        [f"knowledge.json: first domain entry category_id raw token -> {_token}"],
        ["manifest files", "external manifest pin"],
        [rule(SCH, "11, 76", "K_SCHEMA", "strict Positive integer category")],
    )

TIMES = [
    # Python 3.11 datetime.fromisoformat (validation.py:132-138), fixed until decision D9.
    ("z-suffix", "2026-11-16T00:00:00Z"),
    ("space-separator", "2026-11-16 00:00:00+00:00"),
    ("any-separator", "2026-11-16X00:00:00+00:00"),
    ("basic-format", "20261116T000000+0000"),
    ("week-date", "2026-W46-1T00:00:00+00:00"),
    ("hour-only", "2026-11-16T00+00:00"),
    ("comma-fraction", "2026-11-16T00:00:00,5+00:00"),
    ("nine-digit-fraction", "2026-11-16T00:00:00.123456789+00:00"),
    ("offset-hours-only", "2026-11-16T00:00:00+00"),
    ("offset-seconds", "2026-11-16T00:00:00+00:00:30"),
    ("lowercase-z", "2026-11-16T00:00:00z"),
    ("date-only", "2026-11-16"),
    ("naive", "2026-11-16T00:00:00"),
    ("ordinal-date", "2026-320T00:00:00+00:00"),
    ("hour-24", "2026-11-16T24:00:00+00:00"),
    ("second-60", "2026-11-16T00:00:60+00:00"),
    ("invalid-date", "2026-02-29T00:00:00+00:00"),
    ("trailing-lf", "2026-11-16T00:00:00+00:00\n"),
]

CONSUMPTION = {
    "expected_bytes": (
        "Every expected/*.json is D canonical bytes: UTF-8, object keys sorted by Unicode code "
        "point (not UTF-16 units), separators ',' and ':', no whitespace, non-ASCII unescaped, "
        "control characters as lowercase \\u00xx except the short escapes, integers as tokens, "
        "no floats. Serialize the port result the same way and compare bytes."
    ),
    "must_match": {
        "load": ["valid", "error_code", "entries", "dependency_order"],
        "query": [
            "valid",
            "error_code",
            "buckets",
            "scope_issues",
            "context",
            "knowledge_version",
            "manifest_sha256",
            "rendered",
            "eligible_evidence",
        ],
        "class_index": ["valid", "error_code", "category_id"],
        "canonical": ["valid", "error_code", "canonical_utf8", "canonical_sha256", "size_bytes"],
        "rejected": [
            "valid",
            "error_code",
            "excluded (only when error_code is K_INELIGIBLE_BUNDLE)",
        ],
    },
    "field_sources": {
        "entries": "loader entries: area order domain, common, extension; then entry_id by code "
        "point (knowledge_v1.py:178-179), never file order",
        "buckets": "loader entry order filtered by area, key, kind; then grouped (knowledge_v1.py:"
        "107-115); not dependency order",
        "rendered": "D renderer render_evidence_refs (knowledge_v1_adapter.py:80-109), part of the "
        "port; unknown entries expose condition names and audit ID only",
        "eligible_evidence": "D evidence_reference (knowledge_v1_adapter.py:16-37), per eligible "
        "entry in bucket order",
        "excluded": "D validate_entries third return value (validation.py:234-303): entry_id -> "
        "reasons in check order [one approval reason, K_EXCERPT_PENDING, K_RIGHTS_DENIED, then "
        "K_DEPENDENCY_MISSING per missing dependency], or [K_DEPENDENCY_UNAPPROVED] when only "
        "propagated",
    },
    "dependency_order": (
        "D dependency_order (validation.py:94-123) over the loaded entries in loader order "
        "(the LOAD output). Only dependencies present in the bundle are edges, counted once per "
        "listing. Initial queue = entries with no remaining dependency, in loader order. FIFO "
        "queue (popleft). Each target keeps its dependents in loader order of the dependent, "
        "once per listed edge; when the target is popped they are visited in that order, each "
        "visit lowers the dependent's remaining count, and the dependent is appended when it "
        "reaches zero. depth = 1 + max depth over its dependencies, checked when popped "
        "(> 128 -> K_DEPENDENCY_LIMIT). Before ordering: more than 4096 entries, or more than "
        "16384 listed dependencies (duplicates and missing targets included) -> "
        "K_DEPENDENCY_LIMIT. Entries never popped -> K_DEPENDENCY_CYCLE."
    ),
    "bucket_state": (
        "Per entry in dependency_order: own issues (mismatch -> outside_scope; missing or "
        "extension_disabled -> unknown_scope) plus the states of its dependencies; "
        "outside_scope wins over unknown_scope over eligible (knowledge_v1.py:75-105)."
    ),
    "scope_issues": (
        "Object keyed by each non-eligible result entry_id. Value = own issues of the entry and "
        "of every transitive dependency, each entry visited once, sorted ascending by "
        "(entry_id, condition or '', reason) with code-point string order (knowledge_v1.py:"
        "116-130). Issue = {entry_id, condition, reason} with condition null for "
        "extension_disabled; missing/mismatch issues add accepted (list) and actual (string or "
        "null)."
    ),
    "rejection_change": (
        "cases[].change describes what was edited relative to change.base and which pins were "
        "resealed so that the intended rule is the first failure; change.rule names the D rule "
        "by file and line at the D oracle commit. Descriptive only, never compared."
    ),
    "not_isolable": (
        "change.note marks rules that no input can isolate by error code; the case still pins "
        "the observable result."
    ),
}


def build(root, repo, generation):
    """Write edition 2 into a fresh root. generation is recorded verbatim in the catalog."""
    v1_catalog_raw = git(repo, "show", f"{V1_DATA_COMMIT}:{V1_DIR}/manifest.json")
    if sha256(v1_catalog_raw) != V1_CATALOG_SHA:
        raise ValueError("edition-1 catalog pin mismatch")
    v1_catalog = json.loads(v1_catalog_raw)
    root.mkdir(parents=True)
    for path, ref in sorted(v1_catalog["files"].items()):
        if not path.startswith(COPY_PREFIXES):
            continue
        raw = git(repo, "show", f"{V1_DATA_COMMIT}:{V1_DIR}/{path}")
        if identity(raw) != {"file_sha256": ref["sha256"], "size_bytes": ref["size_bytes"]}:
            raise ValueError("edition-1 file differs from its catalog: " + path)
        v1.put(root, path, raw)
    if sha256((root / "maps/e01-scratch-nc1-v1.yaml").read_bytes()) != v1.E_MAP_SHA:
        raise ValueError("E01 map pin mismatch")
    v1_pins_raw = git(repo, "show", f"{V1_DATA_COMMIT}:{V1_DIR}/release_pins.json")
    if sha256(v1_pins_raw) != v1_catalog["release_pins"]["sha256"]:
        raise ValueError("edition-1 release pins differ from its catalog")
    v1_pins = json.loads(v1_pins_raw)
    if v1_pins["e01-phone"]["expected_manifest_sha256"] != APP_MANIFEST_SHA:
        raise ValueError("app bundle pin mismatch")
    bundles = {name: {k: p[k] for k in ("bundle_dir", "files", *KW)} for name, p in v1_pins.items()}
    cases = []

    def case(case_id, profile, operation, bundle=None, primitive=None, **meta):
        inputs = {
            "operation": operation,
            "bundle": bundle or bundles.get(profile),
            "primitive": primitive,
        }
        raw = canonical(run_oracle(root, inputs))
        record = {
            "case_id": case_id,
            "profile": profile,
            "layer": "D-canonical" if primitive else "D-loader-query",
            "inputs": inputs,
            "expected": v1.put(root, "expected/" + case_id + ".json", raw),
            "mutation_of": meta.pop("mutation_of", None),
            "edition": meta.pop("edition", 2),
        }
        record.update(meta)
        cases.append(record)
        return raw

    # 1. Edition-1 cases: identical inputs, expected bytes re-derived from D and compared.
    for old in v1_catalog["cases"]:
        meta = {"mutation_of": old["mutation_of"], "edition": 1}
        if old["case_id"] in V1_CHANGES:
            edits, resealed, rules, *note = V1_CHANGES[old["case_id"]]
            meta["change"] = change(old["mutation_of"], edits, resealed, rules, *note)
        raw = case(
            old["case_id"],
            old["profile"],
            old["inputs"]["operation"],
            old["inputs"]["bundle"],
            old["inputs"]["primitive"],
            **meta,
        )
        before = git(repo, "show", f"{V1_DATA_COMMIT}:{V1_DIR}/{old['expected']['path']}")
        if raw != before or cases[-1]["inputs"] != old["inputs"]:
            raise ValueError("edition-1 case changed: " + old["case_id"])
    base_docs = {
        name: {
            n: strict_json((root / bundles[name]["bundle_dir"] / n).read_bytes()) for n in BUNDLE
        }
        for name in ("e01-phone", "logic-jvm")
    }
    for name, docs in base_docs.items():
        if reseal(copy.deepcopy(docs)) != {
            n: (root / bundles[name]["bundle_dir"] / n).read_bytes() for n in BUNDLE
        }:
            raise ValueError("reseal is not the identity on " + name)
    sha_config = sha256((root / "support/config.json").read_bytes())
    extra_profiles = {}

    def variant(case_id, base, *, before=None, after=None, raw_edit=None, sync_raw=True, **kw):
        docs = copy.deepcopy(base_docs[base])
        raw = {n: (root / bundles[base]["bundle_dir"] / n).read_bytes() for n in BUNDLE}
        if before:
            before(docs)
            raw = reseal(docs)
        if after:
            after(docs)
            raw = sync(docs)
        if raw_edit:
            edited = raw_edit(raw)
            if sync_raw:
                raw = sync(docs, {n: raw[n] for n in FILES if n in raw})
            else:
                raw = edited
        bundle = v1.write_bundle(root, "rejections/" + case_id, raw)
        bundle.update(kw.pop("overrides", lambda b: {})(bundle))
        op = kw.pop("operation", {"type": "load"})
        return case(case_id, base, op, bundle, mutation_of="LOAD-" + base, **kw)

    def profile(name, docs, folder, class_map_path):
        raw = reseal(docs)
        bundle = v1.write_bundle(root, folder, raw)
        bundles[name] = {k: bundle[k] for k in ("bundle_dir", "files", *KW)}
        extra_profiles[name] = {
            "knowledge_version": docs["knowledge.json"]["knowledge_version"],
            "map_path": class_map_path,
        }
        return bundle

    def map_file(cm):
        body = {k: cm[k] for k in ("name", "registered_category_ids", "index_to_category")}
        ref = v1.put(root, "maps/" + cm["name"] + ".json", canonical(body))
        cm["file_sha256"] = ref["sha256"]
        return ref["path"]

    def replace_once(name, old, new):
        def edit(raw):
            if raw[name].count(old) < 1:
                raise ValueError("edit anchor missing in " + name)
            raw[name] = raw[name].replace(old, new, 1)
            return raw

        return edit

    # 2. D-M1: same-length one-byte change, no reseal.
    def one_byte(raw):
        data = raw["knowledge.json"]
        anchor = "용 definition".encode()
        i = data.index(anchor) + len("용 ".encode())
        raw["knowledge.json"] = data[:i] + b"D" + data[i + 1 :]
        assert len(raw["knowledge.json"]) == len(data)
        return raw

    variant(
        "REJECT-content-hash-same-length",
        "e01-phone",
        raw_edit=one_byte,
        sync_raw=False,
        change=change(
            "LOAD-e01-phone",
            [
                (
                    "knowledge.json: first '용 definition' in file order (SYN-E01-C-definition text) "
                    "-> '용 Definition' (1 byte, same size)"
                )
            ],
            [],
            [rule(VAL, "182-185", "K_FILE_HASH", "manifest file sha256 (size unchanged)")],
        ),
    )

    # 3. D-M2: each map rule alone.
    def e01_rule(d):
        cm = d["manifest.json"]["class_map"]
        cm["registered_category_ids"] = [302, 303]
        cm["index_to_category"] = [{"class_index": 0, "category_id": 303}]

    variant(
        "REJECT-map-e01-rule",
        "e01-phone",
        after=e01_rule,
        change=change(
            "LOAD-e01-phone",
            [
                "manifest.json: registered_category_ids [302] -> [302, 303]",
                "manifest.json: index_to_category [{0: 302}] -> [{0: 303}]",
            ],
            ["external manifest pin"],
            [rule(VAL, "211-214", "K_CLASS_MAP", "E01 map is exactly index 0 -> 302")],
        ),
    )

    def general_rule(d):
        d["manifest.json"]["class_map"]["index_to_category"][1]["category_id"] = 9002

    variant(
        "REJECT-map-unregistered-nonE01",
        "logic-jvm",
        after=general_rule,
        change=change(
            "LOAD-logic-jvm",
            ["manifest.json (map SYN-S1-9000-v1): index_to_category[1].category_id 9001 -> 9002"],
            ["external manifest pin"],
            [rule(VAL, "209-210", "K_CLASS_MAP", "index map uses registered categories")],
        ),
    )

    # 4. D-M3: reversed authored order; >= 2 results in one bucket; LOAD.
    docs = copy.deepcopy(base_docs["e01-phone"])
    for area in AREAS:
        docs["knowledge.json"][area + "_entries"].reverse()
    version = DATASET + "-e01-reversed-jvm"
    docs["knowledge.json"]["knowledge_version"] = version
    docs["manifest.json"]["knowledge_version"] = version
    profile("e01-reversed-jvm", docs, "jvm/e01-reversed", "maps/e01-scratch-nc1-v1.yaml")
    reversed_change = change(
        "LOAD-e01-phone",
        [
            "knowledge.json: domain_entries and common_entries written in reverse entry_id order",
            "knowledge_version -> " + version,
        ],
        ["manifest files", "external manifest pin"],
        [rule(SEL, "178-179", None, "loader sorts each area by entry_id")],
    )
    case("LOAD-e01-reversed-jvm", "e01-reversed-jvm", {"type": "load"}, change=reversed_change)
    for variant_name, ctx in [("full", v1.CONTEXT), ("missing", {})]:
        case(
            "E01R-" + variant_name + "-check",
            "e01-reversed-jvm",
            {
                "type": "query",
                "area": "domain",
                "category_id": 302,
                "kind": "check",
                "context": ctx,
            },
            change=reversed_change,
        )

    # 5. D-m2: one case per remaining integrity rule (e01-phone base unless stated).
    def text_edit(d):
        e = entry(d, E01)
        e["text"] = e["text"].replace("연결 대조용", "연결 대조용 변경")

    def bindings_edit(d):
        d["approvals.json"]["approvals"][0]["bindings"]["rights_sha256"] = sha_config

    def approval_unknown(d):
        d["approvals.json"]["approvals"][0]["entry_id"] = "SYN-E01-absent"

    def approval_hash(d):
        d["approvals.json"]["approvals"][0]["entry_sha256"] = entry(d, E01)["entry_sha256"]

    def dependency_hash(d):
        e = entry(d, "SYN-E01-D03-check-dependent")
        e["dependencies"][0]["entry_sha256"] = entry(d, E01)["entry_sha256"]
        rehash(d, "SYN-E01-D03-check-dependent")

    def input_hash(d):
        d["manifest.json"]["inputs"]["original"] = sha_config

    def quote_edit(d):
        ev = d["evidence.json"]["evidence"][0]
        ev["quote"] = ev["quote"].replace("ask for context", "ask for more context")

    def page_edit(d):
        entry(d, E01)["source"]["pdf_page"] = 2

    def chunk_edit(d):
        entry(d, E01)["chunk_id"] = "SYN-S1-absent-chunk"

    def purpose_edit(d):
        d["rights.json"]["rights"][0]["allowed_purposes"] = ["rag_index"]

    def audience_edit(d):
        d["rights.json"]["rights"][0]["audience"] = ["SYN-other-audience"]

    def counts_edit(d):
        d["manifest.json"]["counts"]["domain"]["definition"] += 1

    def version_edit(d):
        d["manifest.json"]["knowledge_version"] += "-other"

    def approval_field(eid, **fields):
        return lambda d: approval(d, eid).update(fields)

    def excerpt_edit(d):
        d["evidence.json"]["evidence"][0]["validation"]["result"] = "pending"

    def missing_dependency(d):
        entry(d, "SYN-E01-D03-check-dependent")["dependencies"].append(
            {"entry_id": "SYN-E01-absent", "entry_sha256": sha_config}
        )

    def file_list_edit(d):
        d["manifest.json"]["files"]["extra.json"] = identity(b"{}")

    def duplicate_entry(d):
        d["knowledge.json"]["domain_entries"].append(copy.deepcopy(entry(d, E01)))

    def cycle_edit(d):
        d3 = entry(d, "SYN-E01-D03-check-dependent")
        entry(d, "SYN-E01-D02-observation")["dependencies"] = [
            {"entry_id": d3["entry_id"], "entry_sha256": d3["entry_sha256"]}
        ]
        rehash(d, "SYN-E01-D02-observation")

    def index_duplicate(d):
        d["manifest.json"]["class_map"]["index_to_category"] = [
            {"class_index": 0, "category_id": 302},
            {"class_index": 0, "category_id": 302},
        ]

    pin = "external manifest pin"
    mf = "manifest files"
    full = ["entry hashes", "approval entry hashes", "approval bindings", mf, "counts", pin]
    integrity = [
        (
            "REJECT-entry-hash",
            {"after": text_edit},
            [f"knowledge.json: {E01} text '연결 대조용' -> '연결 대조용 변경', entry_sha256 kept"],
            [mf, pin],
            [rule(VAL, "236-237", "K_ENTRY_HASH", "entry_sha256 equals entry hash")],
        ),
        (
            "REJECT-approval-bindings",
            {"after": bindings_edit},
            ["approvals.json: approvals[0].bindings.rights_sha256 -> sha256(support/config.json)"],
            [mf, pin],
            [rule(VAL, "228-229", "K_APPROVAL_BINDING", "approval binds sidecar hashes")],
        ),
        (
            "REJECT-approval-unknown-entry",
            {"after": approval_unknown},
            ["approvals.json: approvals[0].entry_id SYN-E01-C-action -> SYN-E01-absent"],
            [mf, pin],
            [rule(VAL, "228-229", "K_APPROVAL_BINDING", "approval names a bundle entry")],
        ),
        (
            "REJECT-approval-entry-hash",
            {"after": approval_hash},
            [f"approvals.json: approvals[0].entry_sha256 -> entry_sha256 of {E01}"],
            [mf, pin],
            [rule(VAL, "230-231", "K_APPROVAL_BINDING", "approval binds the entry hash")],
        ),
        (
            "REJECT-dependency-hash",
            {"after": dependency_hash},
            [
                f"knowledge.json: SYN-E01-D03-check-dependent dependency sha -> sha of {E01}",
                "D03 entry_sha256 and its approval recomputed",
            ],
            [mf, pin],
            [rule(VAL, "296-297", "K_DEPENDENCY_HASH", "dependency pins target hash")],
        ),
        (
            "REJECT-input-hash",
            {"after": input_hash},
            ["manifest.json: inputs.original -> sha256(support/config.json)"],
            [pin],
            [rule(VAL, "243-247", "K_INPUT_HASH", "entry provenance equals manifest inputs")],
        ),
        (
            "REJECT-quote-hash",
            {"before": quote_edit},
            ["evidence.json: quote 'ask for context' -> 'ask for more context', quote_sha256 kept"],
            ["approval bindings", mf, pin],
            [rule(VAL, "220-221", "K_EVIDENCE", "quote_sha256 equals sha256(quote)")],
        ),
        (
            "REJECT-entry-evidence-mismatch",
            {"before": page_edit},
            [f"knowledge.json: {E01} source.pdf_page 1 -> 2 (evidence page stays 1)"],
            full,
            [rule(VAL, "255-261", "K_EVIDENCE", "entry source equals its evidence")],
        ),
        (
            "REJECT-entry-evidence-missing",
            {"before": chunk_edit},
            [f"knowledge.json: {E01} chunk_id -> SYN-S1-absent-chunk"],
            full,
            [rule(VAL, "248-254", "K_EVIDENCE", "entry evidence/source/rights exist")],
        ),
        (
            "REJECT-rights-purpose",
            {"before": purpose_edit},
            ["rights.json: allowed_purposes [phone_distribution] -> [rag_index]"],
            ["approval bindings", mf, pin],
            [
                rule(VAL, "278-284", "K_RIGHTS_DENIED", "manifest purpose allowed by rights (281)"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-rights-audience",
            {"before": audience_edit},
            ["rights.json: audience [SYN-S1-only] -> [SYN-other-audience]"],
            ["approval bindings", mf, pin],
            [
                rule(
                    VAL, "278-284", "K_RIGHTS_DENIED", "manifest audience allowed by rights (282)"
                ),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-counts",
            {"after": counts_edit},
            ["manifest.json: counts.domain.definition 1 -> 2"],
            [pin],
            [rule(VAL, "189-190", "K_SCHEMA", "manifest counts equal area/kind counts")],
        ),
        (
            "REJECT-knowledge-version",
            {"after": version_edit},
            ["manifest.json: knowledge_version + '-other'"],
            [pin],
            [rule(VAL, "187-188", "K_SCHEMA", "manifest and knowledge versions match")],
        ),
        (
            "REJECT-ineligible-not-approved",
            {"before": approval_field(E01, decision="pending")},
            [f"approvals.json: {E01} decision approve -> pending"],
            [mf, pin],
            [
                rule(VAL, "264-265", "K_NOT_APPROVED", "approval decision is approve"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-not-human",
            {"before": approval_field(E01, actor_type="ai")},
            [f"approvals.json: {E01} actor_type human -> ai"],
            [mf, pin],
            [
                rule(VAL, "266-269", "K_NOT_HUMAN", "human actor with approver, role, time"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-review-pending",
            {"before": approval_field(E01, unresolved="fix")},
            [f"approvals.json: {E01} unresolved none -> fix"],
            [mf, pin],
            [
                rule(VAL, "270-273", "K_REVIEW_PENDING", "reviews done and nothing unresolved"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-scope-approval",
            {"before": approval_field(E01, general_scope_approved=False)},
            [f"approvals.json: {E01} (no constraints) general_scope_approved true -> false"],
            [mf, pin],
            [
                rule(VAL, "274-275", "K_SCOPE_APPROVAL", "unconstrained entry needs general scope"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-excerpt-pending",
            {"before": excerpt_edit},
            ["evidence.json: validation.result pass -> pending"],
            ["approval bindings", mf, pin],
            [
                rule(VAL, "276-277", "K_EXCERPT_PENDING", "evidence excerpt check passed"),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-dependency-missing",
            {"before": missing_dependency},
            ["knowledge.json: SYN-E01-D03-check-dependent also depends on absent SYN-E01-absent"],
            full,
            [
                rule(
                    VAL, "293-295", "K_DEPENDENCY_MISSING", "missing dependency excludes the entry"
                ),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-ineligible-dependency-unapproved",
            {"before": approval_field("SYN-E01-D02-observation", decision="pending")},
            [
                "approvals.json: SYN-E01-D02-observation decision approve -> pending (D03 depends on it)"
            ],
            [mf, pin],
            [
                rule(
                    VAL, "298-302", "K_DEPENDENCY_UNAPPROVED", "exclusion propagates to dependents"
                ),
                rule(SEL, "165-166", "K_INELIGIBLE_BUNDLE", "any exclusion fails the load"),
            ],
        ),
        (
            "REJECT-manifest-file-list-extra",
            {"after": file_list_edit},
            ["manifest.json: files gains key extra.json {sha256('{}'), 2}"],
            [pin],
            [
                rule(SCH, "208-213", "K_SCHEMA", "manifest file list is exactly the five files"),
                rule(
                    VAL, "180-181", "K_SCHEMA", "manifest file list (same condition, after schema)"
                ),
            ],
            (
                "validation.py:180-181 is unreachable: the strict FileList schema (extra=forbid, five "
                "required aliases) rejects every differing list first with the same code; the case pins "
                "the observable K_SCHEMA, not line 180"
            ),
        ),
        (
            "REJECT-duplicate-entry-id",
            {"before": duplicate_entry},
            [f"knowledge.json: exact copy of {E01} appended to domain_entries"],
            [mf, "counts", pin],
            [rule(VAL, "199", "K_DUPLICATE", "entry_id unique across areas")],
        ),
        (
            "REJECT-dependency-cycle",
            {"after": cycle_edit},
            [
                (
                    "knowledge.json: SYN-E01-D02-observation now depends on SYN-E01-D03-check-dependent "
                    "(D03 already depends on D02)"
                ),
                "D02 entry_sha256 and its approval recomputed; D03's dependency sha on D02 left stale",
            ],
            [mf, pin],
            [rule(VAL, "121-122", "K_DEPENDENCY_CYCLE", "dependency graph is acyclic")],
        ),
        (
            "REJECT-class-index-duplicate",
            {"after": index_duplicate},
            ["manifest.json: index_to_category [{0: 302}] -> [{0: 302}, {0: 302}]"],
            [pin],
            [rule(VAL, "208", "K_DUPLICATE", "class_index unique")],
        ),
    ]
    for case_id, edits_fn, edits, resealed, rules, *note in integrity:
        variant(
            case_id,
            "e01-phone",
            **edits_fn,
            change=change("LOAD-e01-phone", edits, resealed, rules, *note),
        )
    variant(
        "REJECT-pin-format-uppercase",
        "e01-phone",
        overrides=lambda b: {"expected_manifest_sha256": b["expected_manifest_sha256"].upper()},
        change=change(
            "LOAD-e01-phone",
            ["loader argument expected_manifest_sha256 = uppercase hex of the true manifest sha"],
            [],
            [rule(VAL, "165-166", "K_MANIFEST_HASH", "external pin is 64 lowercase hex")],
            "not isolable by error code: a pin failing the format check also fails the sha "
            "comparison (167-168) with the same K_MANIFEST_HASH",
        ),
    )

    # 6. D-m3: bool index and bool category, each isolated; non-list concept IDs.
    case(
        "QUERY-false-index",
        "e01-phone",
        {"type": "class_index", "class_index": False},
        change=change(
            "LOAD-e01-phone",
            ["category_for_index(false); index 0 is registered, so only the type rule rejects"],
            [],
            [rule(SEL, "58-59", "K_QUERY", "class index must be int, not bool")],
        ),
    )
    docs = copy.deepcopy(base_docs["logic-jvm"])
    for e in docs["knowledge.json"]["domain_entries"]:
        if e["category_id"] == 9000:
            e["category_id"] = 1
    cm = docs["manifest.json"]["class_map"]
    cm.update(
        name="SYN-S1-cat1-v1",
        registered_category_ids=[1, 9001],
        index_to_category=[
            {"class_index": 0, "category_id": 1},
            {"class_index": 1, "category_id": 9001},
        ],
    )
    cat1_map = map_file(cm)
    version = DATASET + "-cat1-jvm"
    docs["knowledge.json"]["knowledge_version"] = version
    docs["manifest.json"]["knowledge_version"] = version
    profile("cat1-jvm", docs, "jvm/cat1", cat1_map)
    cat1_change = change(
        "LOAD-logic-jvm",
        [
            "category 9000 -> 1 in entries and map SYN-S1-cat1-v1 (registered [1, 9001])",
            "knowledge_version -> " + version,
        ],
        ["entry hashes", "approval entry hashes", "approval bindings", mf, "counts", pin],
        [rule(SEL, "139-145", "K_QUERY", "select_domain needs an int, not bool")],
    )
    case("LOAD-cat1-jvm", "cat1-jvm", {"type": "load"}, change=cat1_change)
    query = {"type": "query", "area": "domain", "kind": "check", "context": v1.CONTEXT}
    case("CAT1-category-one", "cat1-jvm", dict(query, category_id=1), change=cat1_change)
    case(
        "QUERY-category-true",
        "cat1-jvm",
        dict(query, category_id=True),
        change=dict(cat1_change, edits=["select_domain(true) where category 1 is registered"]),
    )
    e01_query = dict(query, category_id=302)
    case(
        "QUERY-concepts-string",
        "e01-phone",
        {
            "type": "query",
            "area": "common",
            "concept_ids": "GEN",
            "kind": "check",
            "context": v1.CONTEXT,
        },
        change=change(
            "COMMON-full-check",
            ['select_common(concept_ids="GEN") (a string, not a list)'],
            [],
            [rule(SEL, "148-149", "K_QUERY", "concept IDs must be a list")],
        ),
    )
    for label, value in [("nbsp", " "), ("unit-separator", "\u001f"), ("nel", "\u0085")]:
        case(
            "QUERY-context-" + label,
            "e01-phone",
            dict(e01_query, context={"substrate": value}),
            change=change(
                "E01-partial-check",
                [f"context.substrate = U+{ord(value):04X} only"],
                [],
                [rule(SEL, "68-72", "K_QUERY", "Python str.strip() whitespace set")],
            ),
        )

    # 7. C D5: entry 4096 / edge 16384 budgets, accept and reject.
    template = base_docs["logic-jvm"]
    t_entry = entry(template, "SYN-JVM-D9000-check")
    t_approval = approval(template, "SYN-JVM-D9000-check")

    def limit_profile(name, graph):
        docs = copy.deepcopy(template)
        rows, oks = [], []
        for eid, deps in graph:
            e = copy.deepcopy(t_entry)
            e.update(entry_id=eid, text=f"[합성] {eid}: 한도 경계 대조용 문장.")
            e["scope"] = {"summary": "[합성] 한도 경계 적용 조건", "constraints": {}}
            e["dependencies"] = [{"entry_id": d, "entry_sha256": None} for d in deps]
            e["provenance"]["original_row_id"] = eid
            rows.append(e)
            oks.append(dict(copy.deepcopy(t_approval), entry_id=eid, general_scope_approved=True))
        version = DATASET + "-" + name
        docs["knowledge.json"].update(
            domain_entries=rows, common_entries=[], extension_entries=[], knowledge_version=version
        )
        docs["approvals.json"]["approvals"] = oks
        docs["manifest.json"]["knowledge_version"] = version
        profile(name, docs, "jvm/" + name.removesuffix("-jvm"), "maps/SYN-S1-9000-v1.json")
        case(
            "LOAD-" + name,
            name,
            {"type": "load"},
            change=change(
                "LOAD-logic-jvm",
                [
                    (
                        f"{len(rows)} unconstrained check entries, "
                        f"{sum(len(d) for _, d in graph)} dependencies, depth <= 3"
                    )
                ],
                ["entry hashes", "approvals", mf, "counts", pin],
                [rule(VAL, "96-100", "K_DEPENDENCY_LIMIT", "entries <= 4096, edges <= 16384")],
            ),
        )

    limit_profile("entries4096-jvm", [(f"SYN-LIM-E{i:04d}", ()) for i in range(4096)])
    limit_profile("entries4097-jvm", [(f"SYN-LIM-E{i:04d}", ()) for i in range(4097)])
    layer_a = [f"SYN-LIM-A{i:03d}" for i in range(128)]
    edges = [(a, ()) for a in layer_a] + [(f"SYN-LIM-B{i:03d}", layer_a) for i in range(128)]
    limit_profile("edges16384-jvm", edges)
    limit_profile("edges16385-jvm", edges + [("SYN-LIM-C000", layer_a[:1])])

    # 8. C D6: D-namespace parser order (every parse failure is K_JSON in D).
    parser_rule = [rule(VAL, "56-73", "K_JSON", "strict JSON reader")]
    parser_cases = [
        (
            "REJECT-json-nan",
            replace_once("knowledge.json", b'"pdf_page":1', b'"pdf_page":NaN'),
            ["knowledge.json: first pdf_page token in file order (SYN-E01-C-action) 1 -> NaN"],
        ),
        (
            "REJECT-json-trailing-text",
            lambda raw: raw.update({"knowledge.json": raw["knowledge.json"] + b"SYN"}) or raw,
            ["knowledge.json: 'SYN' appended after the root object"],
        ),
        (
            "REJECT-json-nested-duplicate",
            replace_once(
                "knowledge.json",
                b'"constraints":{},"summary"',
                b'"constraints":{},"constraints":{},"summary"',
            ),
            [
                (
                    "knowledge.json: first empty-constraints scope in file order (SYN-E01-C-definition) "
                    "gets a second 'constraints' key; that object closes before the root"
                )
            ],
        ),
    ]
    for case_id, edit, edits in parser_cases:
        variant(
            case_id,
            "e01-phone",
            raw_edit=edit,
            change=change("LOAD-e01-phone", edits, [mf, pin], parser_rule),
        )
    order_rule = [
        rule(
            VAL,
            "159-164, 169, 76-82",
            None,
            "files read in sorted name order; each parsed then schema-checked",
        )
    ]

    def extra_root_key(name):
        return lambda d: d[name].update({"SYN_extra": "[합성] schema defect"})

    def trailing(name):
        return lambda raw: raw.update({name: raw[name] + b"SYN"}) or raw

    variant(
        "REJECT-order-approvals-schema-knowledge-json",
        "e01-phone",
        after=extra_root_key("approvals.json"),
        raw_edit=trailing("knowledge.json"),
        change=change(
            "LOAD-e01-phone",
            [
                "approvals.json: extra root key SYN_extra (schema defect, parses)",
                "knowledge.json: 'SYN' after the root (JSON defect)",
            ],
            [mf, pin],
            order_rule,
            "approvals.json sorts before knowledge.json and is schema-checked before the next "
            "file is parsed: K_SCHEMA, not K_JSON",
        ),
    )
    variant(
        "REJECT-order-approvals-json-knowledge-schema",
        "e01-phone",
        after=extra_root_key("knowledge.json"),
        raw_edit=trailing("approvals.json"),
        change=change(
            "LOAD-e01-phone",
            [
                "approvals.json: 'SYN' after the root (JSON defect)",
                "knowledge.json: extra root key SYN_extra (schema defect, parses)",
            ],
            [mf, pin],
            order_rule,
            "sorted order, not FILES order (knowledge first): K_JSON, not K_SCHEMA",
        ),
    )

    # 9. C D7: keys whose code-point order differs from UTF-16 unit order.
    astral = (
        '{"\U0001f600":1,"\U00010000":2,"z":3,"｡":4,"":5,"nested":{"\U0001f600":6,"":7}}'
    ).encode()
    case(
        "CANON-astral-key-order",
        "parser-boundary",
        {"type": "canonical"},
        primitive=v1.put(root, "primitives/astral-key-order.json", astral),
        change=change(
            None,
            ["keys U+1F600, U+10000, z, U+FF61, U+E000 (and a nested pair) in UTF-16 order"],
            [],
            [rule(VAL, "35-49", None, "canonical sorts keys by code point")],
        ),
    )
    case(
        "QUERY-context-astral-keys",
        "e01-phone",
        dict(e01_query, context=dict(v1.CONTEXT, **{"\U0001f600": "SYN-y", "": "SYN-x"})),
        change=change(
            "E01-full-check",
            ["context gains unused keys U+1F600 and U+E000; context echo order is code point"],
            [],
            [rule(VAL, "35-49", None, "canonical sorts keys by code point")],
        ),
    )

    # 10. D4: pydantic pattern semantics (rust-regex: \S is Unicode White_Space aware, $ is end).
    for case_id, field, value, what in [
        ("SCHEMA-text-nbsp-only", "approver", " ", "Text \\S: U+00A0 is whitespace"),
        ("SCHEMA-text-nel-only", "approver", "\u0085", "Text \\S: U+0085 is whitespace"),
        (
            "SCHEMA-text-unit-separator-only",
            "approver",
            "\u001f",
            "Text \\S: U+001F is not Unicode White_Space (Python isspace disagrees)",
        ),
        (
            "SCHEMA-ident-trailing-lf",
            "entry_id",
            "SYN-E01-C-action\n",
            "Ident $: end of text only, a trailing LF does not match",
        ),
    ]:
        variant(
            case_id,
            "e01-phone",
            after=lambda d, f=field, v=value: d["approvals.json"]["approvals"][0].update({f: v}),
            change=change(
                "LOAD-e01-phone",
                [f"approvals.json: approvals[0].{field} -> {value!r}"],
                [mf, pin],
                [rule(SCH, "7-8, 22", "K_SCHEMA", what)],
            ),
        )

    # 11. D9: Python 3.11 fromisoformat with a required offset, until the format is decided.
    for label, value in TIMES:
        variant(
            "TIME-" + label,
            "e01-phone",
            after=lambda d, v=value: d["approvals.json"]["approvals"][0].update(decided_at=v),
            change=change(
                "LOAD-e01-phone",
                [f"approvals.json: approvals[0].decided_at -> {value!r}"],
                [mf, pin],
                [
                    rule(
                        VAL,
                        "132-138, 232-233",
                        "K_SCHEMA",
                        "datetime.fromisoformat (3.11) with tzinfo required",
                    )
                ],
                "current D behaviour fixed before decision D9; narrowing to RFC 3339 needs a "
                "loader change and a new edition",
            ),
        )

    release = {}
    for name, bundle in bundles.items():
        if name in v1_pins:
            pinned = dict(v1_pins[name])
        else:
            pinned = dict(
                bundle,
                knowledge_version=extra_profiles[name]["knowledge_version"],
                synthetic=True,
                real_approved_count=0,
                app_assets=False,
                total_size_bytes=sum(r["size_bytes"] for r in bundle["files"].values()),
            )
        manifest = strict_json((root / bundle["bundle_dir"] / "manifest.json").read_bytes())
        map_path = (
            extra_profiles[name]["map_path"]
            if name in extra_profiles
            else "maps/e01-scratch-nc1-v1.yaml"
            if name == "e01-phone"
            else "maps/SYN-S1-9000-v1.json"
        )
        pinned["class_map"] = {
            "name": manifest["class_map"]["name"],
            "file_sha256": manifest["class_map"]["file_sha256"],
            "map_path": map_path,
        }
        if sha256((root / map_path).read_bytes()) != pinned["class_map"]["file_sha256"]:
            raise ValueError("class map pin differs from map file: " + name)
        release[name] = pinned
    v1.put(root, "release_pins.json", canonical(release))
    catalog = {
        "schema_version": "nova508.s1.knowledge-comparisons.v2",
        "dataset_version": DATASET,
        "edition": 2,
        "synthetic": True,
        "app_bundle": "e01-phone",
        "app_bundle_manifest_sha256": APP_MANIFEST_SHA,
        "edition1": {
            "data_commit": V1_DATA_COMMIT,
            "catalog_path": V1_DIR + "/manifest.json",
            "catalog_sha256": V1_CATALOG_SHA,
            "cases": len(v1_catalog["cases"]),
            "reused_prefixes": list(COPY_PREFIXES),
        },
        "jvm_only_profiles": sorted(set(release) - {"e01-phone"}) + ["parser-boundary"],
        "oracles": v1_catalog["oracles"],
        "generation": generation,
        "release_pins": v1.ref(root, "release_pins.json"),
        "consumption": CONSUMPTION,
        "semantics": v1_catalog["semantics"],
        "cases": cases,
        "files": {
            p.relative_to(root).as_posix(): v1.ref(root, p.relative_to(root))
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    }
    mref = v1.put(root, "manifest.json", canonical(catalog))
    v1.put(root, "catalog_pin.json", canonical(mref))
    return catalog, mref


def generate(destination, generator_commit, repository=None):
    repo = Path(repository or Path(__file__).resolve().parents[2]).resolve()
    generator_commit = git(repo, "rev-parse", generator_commit, text=True).strip()
    if git(repo, "show", generator_commit + ":" + PRODUCER) != (repo / PRODUCER).read_bytes():
        raise ValueError("generator_commit must identify the exact committed producer bytes")
    if (
        git(repo, "show", V1_PRODUCER_COMMIT + ":" + V1_PRODUCER)
        != (repo / V1_PRODUCER).read_bytes()
    ):
        raise ValueError("edition-1 producer differs from its pinned commit")
    for name, ref in json.loads(git(repo, "show", f"{V1_DATA_COMMIT}:{V1_DIR}/manifest.json"))[
        "oracles"
    ]["D"]["files"].items():
        if sha256((repo / name).read_bytes()) != ref["sha256"]:
            raise ValueError("D oracle differs: " + name)
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError("fresh non-symlink destination required")
    generation = {
        "generator_commit": generator_commit,
        "generator_sha256": sha256((repo / PRODUCER).read_bytes()),
        "edition1_producer": {
            "commit": V1_PRODUCER_COMMIT,
            "path": V1_PRODUCER,
            "sha256": sha256((repo / V1_PRODUCER).read_bytes()),
        },
        "command": [
            "python",
            "-m",
            "server.tools.s1_syn_bundle_v2",
            "--output",
            "{OUTPUT}",
            "--generator-commit",
            generator_commit,
        ],
    }
    return build(root, repo, generation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator-commit", required=True)
    args = parser.parse_args()
    catalog, pin = generate(args.output, args.generator_commit)
    print(
        json.dumps(
            {"manifest": pin, "cases": len(catalog["cases"]), "synthetic": True},
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

"""Produce SYN-only S1 assets and D-oracle JVM comparisons into a fresh directory.

No loader, server default, model or phone is modified. Output paths never enter frozen bytes.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

from server.report.knowledge_v1 import load_knowledge_v1, thaw
from server.report.knowledge_v1_adapter import evidence_reference, render_evidence_refs
from server.report.knowledge_v1_schema import AREAS, FILES, KINDS, MAX_INTEGER, METHOD
from server.report.knowledge_v1_validation import (
    KnowledgeV1Error,
    canonical,
    counts,
    dependency_order,
    entry_hash,
    sha256,
    strict_json,
)
from server.tools.knowledge_v1_export import export_candidates

D_COMMIT = "adea206aef9808386cfee07f853d50ceb816d057"
E_COMMIT = "e93faa6"
E_MAP = "server/class_maps/e01-scratch-nc1-v1.yaml"
E_MAP_SHA = "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"
VERSION = "SYN-S1-20261116-v1"
TIME = "2026-11-16T00:00:00+00:00"
PURPOSE = "phone_distribution"
POLICY = "SYN-S1-1116-fixture-approval-v1"
QUOTE = "[합성] SYN S1 fixture: ask for context; this is not real inspection knowledge."
CONTEXT = {
    "substrate": "SYN-steel",
    "coating_product": "SYN-coat",
    "inspection_area": "SYN-area-A",
    "exposure": "SYN-dry",
    "process_stage": "SYN-check",
}
SOURCE_FILES = [
    "server/report/knowledge.py",
    "server/report/knowledge_v1.py",
    "server/report/knowledge_v1_schema.py",
    "server/report/knowledge_v1_validation.py",
    "server/report/knowledge_v1_adapter.py",
    "server/report/knowledge_v1_excerpt.py",
    "server/tools/knowledge_v1_export.py",
]


def encoded(value):
    """Wire bytes, including deliberately out-of-range mutation inputs (not an oracle)."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def fresh_pdf():
    """New one-page UTF-16 source; predefined Korean CID font plus explicit ToUnicode."""
    text = QUOTE.encode("utf-16-be").hex().upper().encode()
    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (SYN) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /SYN-Unicode def /CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        b"1 beginbfrange\n<0000> <FFFF> <0000>\nendbfrange\nendcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    stream = b"BT /F1 10 Tf 25 760 Td <" + text + b"> Tj ET\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /HYGoThic-Medium /Encoding /UniKS-UCS2-H /DescendantFonts [5 0 R] /ToUnicode 7 0 R >>",
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /HYGoThic-Medium /CIDSystemInfo << /Registry (Adobe) /Ordering (Korea1) /Supplement 1 >> /DW 500 >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"endstream",
        b"<< /Length " + str(len(cmap)).encode() + b" >>\nstream\n" + cmap + b"endstream",
    ]
    out = b"%PDF-1.4\n"
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010} 00000 n \n".encode() for offset in offsets[1:])
    return (
        out
        + f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )


def put(root, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    return {"path": name, "sha256": sha256(raw), "size_bytes": len(raw)}


def ref(root, path):
    path = Path(path)
    raw = (root / path).read_bytes()
    return {"path": path.as_posix(), "sha256": sha256(raw), "size_bytes": len(raw)}


def seal_documents(docs):
    """Rebind explicitly authored synthetic approvals, never real human approvals."""
    knowledge = docs["knowledge.json"]
    entries = {e["entry_id"]: e for a in AREAS for e in knowledge[a + "_entries"]}
    # Inputs may arrive child-first; compute dependent content hashes after parents.
    done = set()
    while len(done) < len(entries):
        progress = False
        for eid, e in entries.items():
            if eid in done or any(d["entry_id"] not in done for d in e["dependencies"]):
                continue
            for dep in e["dependencies"]:
                dep["entry_sha256"] = entries[dep["entry_id"]]["entry_sha256"]
            e["entry_sha256"] = entry_hash(e)
            done.add(eid)
            progress = True
        if not progress:
            raise ValueError("generator dependency cycle")
    raw = {n: canonical(docs[n]) for n in FILES if n != "approvals.json"}
    bindings = {n + "_sha256": sha256(raw[n + ".json"]) for n in ("sources", "evidence", "rights")}
    docs["approvals.json"]["approvals"] = [
        {
            "entry_id": e["entry_id"],
            "entry_sha256": e["entry_sha256"],
            "decision": "approve",
            "approver": "[합성] SYN reviewer",
            "role": "[합성] fixture actor, not an actual approver",
            "actor_type": "human",
            "decided_at": TIME,
            "semantic_review": True,
            "scope_review": True,
            "class_review": True,
            "general_scope_approved": not e["scope"]["constraints"],
            "unresolved": "none",
            "bindings": bindings,
        }
        for e in entries.values()
    ]
    raw["approvals.json"] = canonical(docs["approvals.json"])
    docs["manifest.json"]["files"] = {
        n: {"file_sha256": sha256(b), "size_bytes": len(b)} for n, b in raw.items()
    }
    docs["manifest.json"]["counts"] = counts(knowledge)
    raw["manifest.json"] = canonical(docs["manifest.json"])
    return raw


def documents(profile, support, class_map, depth=None):
    version = VERSION + "-" + profile
    knowledge = {
        "schema_version": "nova508.knowledge.v1",
        "knowledge_version": version,
        "domain_entries": [],
        "common_entries": [],
        "extension_entries": [],
    }
    source = {
        "source_id": "SYN-S1-source",
        "title": "[합성] SYN S1 source note",
        "publisher": "[합성] SYN fictional author",
        "edition": "[합성] SYN edition 1",
        "url": "urn:synthetic:s1-source",
        "pdf_sha256": support["source.pdf"]["sha256"],
        "page_system": "pdf_1_based_with_optional_printed_label",
    }
    ev = {
        "chunk_id": "SYN-S1-chunk",
        "source_id": source["source_id"],
        "pdf_page": 1,
        "printed_page": None,
        "section": "[합성] SYN section",
        "quote": QUOTE,
        "quote_sha256": sha256(QUOTE.encode()),
        "validation": {
            "method": METHOD,
            "extractor": "[합성] SYN source checked by exporter",
            "result": "pass",
            "reviewer": "[합성] SYN verifier",
            "checked_at": TIME,
        },
    }
    right = {
        "rights_id": "SYN-S1-rights",
        "source_id": source["source_id"],
        "evidence_ref": "urn:synthetic:s1-rights",
        "evidence_file_sha256": support["rights.txt"]["sha256"],
        "allowed_purposes": [PURPOSE],
        "audience": ["SYN-S1-only"],
        "conditions_satisfied": True,
        "reviewed_by": "[합성] SYN rights actor",
        "reviewed_at": TIME,
        "status": "allowed",
    }
    docs = {
        "knowledge.json": knowledge,
        "sources.json": {"schema_version": "nova508.knowledge_sources.v1", "sources": [source]},
        "evidence.json": {"schema_version": "nova508.knowledge_evidence.v1", "evidence": [ev]},
        "rights.json": {"schema_version": "nova508.knowledge_rights.v1", "rights": [right]},
        "approvals.json": {
            "schema_version": "nova508.knowledge_approvals.v1",
            "approval_policy_ref": POLICY,
            "approvals": [],
        },
    }
    source_ref = {
        k: ev[k] for k in ("source_id", "pdf_page", "printed_page", "section", "quote_sha256")
    }
    source_ref["pdf_sha256"] = source["pdf_sha256"]

    def add(eid, area, kind, scope, dep=(), category=9000, concept="GEN"):
        e = {
            "entry_id": eid,
            "chunk_id": ev["chunk_id"],
            "kind": kind,
            "text": f"[합성] {eid}: 연결 대조용 {kind} 문장. 실제 검사 판단에 사용하지 않는다.",
            "scope": {"summary": f"[합성] {eid} 적용 조건", "constraints": scope},
            "source": source_ref,
            "rights_id": right["rights_id"],
            "dependencies": [{"entry_id": d, "entry_sha256": None} for d in dep],
            "provenance": {
                "original_row_id": eid,
                "original_file_sha256": support["original.txt"]["sha256"],
                "ai_review_ref": "SYN-S1-review",
                "ai_review_file_sha256": support["ai_review.txt"]["sha256"],
                "model": None,
                "run": None,
                "shard": None,
            },
        }
        if area == "domain":
            e.update(category_id=category, relation="direct")
        else:
            e.update(concept_id=concept, relation=area + "_reference")
        knowledge[area + "_entries"].append(e)

    if profile == "e01-phone":
        add("SYN-E01-D01-definition", "domain", "definition", {}, category=302)
        add(
            "SYN-E01-D02-observation",
            "domain",
            "observation",
            {"substrate": ["SYN-steel"]},
            category=302,
        )
        add(
            "SYN-E01-D03-check-dependent",
            "domain",
            "check",
            {"process_stage": ["SYN-check"]},
            ["SYN-E01-D02-observation"],
            category=302,
        )
        add(
            "SYN-E01-D04-check-context",
            "domain",
            "check",
            {"exposure": ["SYN-dry"], "coating_product": ["SYN-coat"]},
            category=302,
        )
        add(
            "SYN-E01-D05-check-outside",
            "domain",
            "check",
            {"inspection_area": ["SYN-area-B"]},
            category=302,
        )
        for kind in ("definition", "observation", "check", "action"):
            add(
                "SYN-E01-C-" + kind,
                "common",
                kind,
                {"substrate": ["SYN-steel"]} if kind != "definition" else {},
            )
    elif depth is not None:
        for i in range(depth):
            add(
                f"SYN-LIMIT-{i:03d}",
                "domain",
                "cause" if i == depth - 1 else "check",
                {"substrate": ["SYN-steel"]} if i == 0 else {},
                [f"SYN-LIMIT-{i - 1:03d}"] if i else (),
            )
    else:
        for category in (9000, 9001):
            add(
                f"SYN-JVM-D{category}-check",
                "domain",
                "check",
                {"substrate": ["SYN-steel"]},
                category=category,
            )
            add(
                f"SYN-JVM-D{category}-cause",
                "domain",
                "cause",
                {"process_stage": ["SYN-check"]},
                ["SYN-JVM-C-check"],
                category=category,
            )
        add("SYN-JVM-C-definition", "common", "definition", {"coating_product": ["SYN-coat"]})
        add(
            "SYN-JVM-C-check",
            "common",
            "check",
            {"substrate": ["SYN-steel"]},
            ["SYN-JVM-C-definition"],
        )
        add("SYN-JVM-C-observation", "common", "observation", {})
        add("SYN-JVM-C-action", "common", "action", {"process_stage": ["SYN-check"]})
        add(
            "SYN-JVM-X-check",
            "extension",
            "check",
            {"exposure": ["SYN-UV"]},
            ["SYN-JVM-C-check"],
            concept="EXT-SYN",
        )
        add("SYN-JVM-D9000-check-extension", "domain", "check", {}, ["SYN-JVM-X-check"])
    docs["manifest.json"] = {
        "schema_version": "nova508.knowledge_bundle.v1",
        "knowledge_version": version,
        "files": {},
        "counts": {},
        "class_map": class_map,
        "generator": {
            "version": "SYN-S1-producer-v1",
            "config_sha256": support["config.json"]["sha256"],
        },
        "purpose": PURPOSE,
        "audience": "SYN-S1-only",
        "synthetic": True,
        "inputs": {k: support[k + ".txt"]["sha256"] for k in ("original", "ai_review")},
    }
    return docs


def write_bundle(root, name, raw):
    for filename, data in raw.items():
        put(root, name + "/" + filename, data)
    return {
        "bundle_dir": name,
        "files": {n: ref(root, name + "/" + n) for n in sorted(raw)},
        "expected_manifest_sha256": sha256(raw["manifest.json"]),
        "approval_policy_ref": POLICY,
        "purpose": PURPOSE,
        "allow_synthetic": True,
    }


def run_oracle(root, inputs):
    """Only D implementation return values form expected records; no hand-authored outcomes."""
    try:
        op = inputs["operation"]
        value = None
        if op["type"] == "canonical":
            value = canonical(strict_json((root / inputs["primitive"]["path"]).read_bytes()))
            return {
                "valid": True,
                "error_code": None,
                "canonical_utf8": value.decode(),
                "canonical_sha256": sha256(value),
                "size_bytes": len(value),
            }
        bundle = inputs["bundle"]
        kwargs = {
            k: bundle[k]
            for k in (
                "expected_manifest_sha256",
                "approval_policy_ref",
                "purpose",
                "allow_synthetic",
            )
        }
        kb = load_knowledge_v1(root / bundle["bundle_dir"], **kwargs)
        if op["type"] == "load":
            ordered = dependency_order({e.payload["entry_id"]: e.payload for e in kb.entries})
            return {
                "valid": True,
                "error_code": None,
                "entries": [
                    {"entry_id": e.payload["entry_id"], "entry_sha256": e.payload["entry_sha256"]}
                    for e in kb.entries
                ],
                "dependency_order": ordered,
            }
        if op["type"] == "class_index":
            return {
                "valid": True,
                "error_code": None,
                "category_id": kb.category_for_index(op["class_index"]),
            }
        args = (op["kind"], op["context"])
        if op["area"] == "domain":
            selection = kb.select_domain(op["category_id"], *args)
        elif op["area"] == "common":
            selection = kb.select_common(op["concept_ids"], *args)
        else:
            selection = kb.select_extension(
                op["concept_ids"], *args, explicitly_enabled=op.get("explicitly_enabled", False)
            )
        buckets = {
            bucket: [
                {"entry_id": e.payload["entry_id"], "entry_sha256": e.payload["entry_sha256"]}
                for e in getattr(selection, bucket)
            ]
            for bucket in ("eligible", "unknown_scope", "outside_scope")
        }
        return {
            "valid": True,
            "error_code": None,
            "buckets": buckets,
            "scope_issues": thaw(selection.scope_issues),
            "context": thaw(selection.context),
            "knowledge_version": selection.knowledge_version,
            "manifest_sha256": selection.manifest_sha256,
            "rendered": render_evidence_refs(selection),
            "eligible_evidence": [evidence_reference(e) for e in selection.eligible],
        }
    except KnowledgeV1Error as exc:
        return {"valid": False, "error_code": exc.code}


def generate(destination, generator_commit, repository=None):
    repo = Path(repository or Path(__file__).resolve().parents[2]).resolve()
    producer = "server/tools/s1_syn_bundle.py"
    generator_commit = subprocess.check_output(
        ["git", "rev-parse", generator_commit], cwd=repo, text=True
    ).strip()
    if (
        subprocess.check_output(["git", "show", generator_commit + ":" + producer], cwd=repo)
        != (repo / producer).read_bytes()
    ):
        raise ValueError("generator_commit must identify the exact committed producer bytes")
    oracle_files = {}
    for name in SOURCE_FILES:
        raw = subprocess.check_output(["git", "show", D_COMMIT + ":" + name], cwd=repo)
        if (repo / name).read_bytes() != raw:
            raise ValueError("D oracle differs: " + name)
        oracle_files[name] = {"sha256": sha256(raw), "size_bytes": len(raw)}
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError("fresh non-symlink destination required")
    # E map is a Git object, not a live mutable external configuration.
    emap = subprocess.check_output(["git", "show", E_COMMIT + ":" + E_MAP], cwd=repo)
    if sha256(emap) != E_MAP_SHA:
        raise ValueError("E01 map pin mismatch")
    root.mkdir(parents=True)
    support = {}
    values = {
        "source.pdf": fresh_pdf(),
        "original.txt": "[합성] SYN S1 신규 원문 행. 실자료/지식표에서 만들지 않았다.\n".encode(),
        "ai_review.txt": "[합성] SYN 형식 검토 모사. 사람 승인 기록이 아니다.\n".encode(),
        "rights.txt": "[합성] SYN 저자가 신규 예문을 연결 시험용 phone_distribution에 허용한 가상 권리 기록.\n".encode(),
        "config.json": canonical({"synthetic": True, "version": VERSION, "real_approvals": 0}),
    }
    for name, raw in values.items():
        support[name] = put(root, "support/" + name, raw)
    put(root, "maps/e01-scratch-nc1-v1.yaml", emap)
    cmap9000 = {
        "name": "SYN-S1-9000-v1",
        "registered_category_ids": [9000, 9001],
        "index_to_category": [
            {"class_index": 0, "category_id": 9000},
            {"class_index": 1, "category_id": 9001},
        ],
    }
    jmap = put(root, "maps/SYN-S1-9000-v1.json", canonical(cmap9000))
    map_e = {
        "name": "e01-scratch-nc1-v1",
        "file_sha256": E_MAP_SHA,
        "canonical_digest": None,
        "registered_category_ids": [302],
        "index_to_category": [{"class_index": 0, "category_id": 302}],
    }
    map_j = dict(cmap9000, file_sha256=jmap["sha256"], canonical_digest=None)
    bundles = {}
    docs_by_profile = {}
    exports = {}
    for profile, cmap in [
        ("e01-phone", map_e),
        ("logic-jvm", map_j),
        ("path128-jvm", map_j),
        ("path129-jvm", map_j),
    ]:
        depth = 128 if profile == "path128-jvm" else 129 if profile == "path129-jvm" else None
        docs = documents(profile, support, cmap, depth)
        raw = seal_documents(docs)
        docs_by_profile[profile] = docs
        if profile == "path129-jvm":
            bundles[profile] = write_bundle(root, "jvm/path129", raw)
            continue
        candidate = root / "candidates" / profile
        write_bundle(root, "candidates/" + profile, raw)
        target = "app/e01" if profile == "e01-phone" else "jvm/" + profile
        report = export_candidates(
            candidate,
            root / target,
            expected_manifest_sha256=sha256(raw["manifest.json"]),
            approval_policy_ref=POLICY,
            purpose=PURPOSE,
            allow_synthetic=True,
            input_files={k: root / support[k + ".txt"]["path"] for k in ("original", "ai_review")},
            pdf_files={"SYN-S1-source": root / support["source.pdf"]["path"]},
            rights_files={"SYN-S1-rights": root / support["rights.txt"]["path"]},
        )
        exports[profile] = report
        bundles[profile] = {
            "bundle_dir": target,
            "files": {n: ref(root, target + "/" + n) for n in (*FILES, "manifest.json")},
            "expected_manifest_sha256": report["manifest_sha256"],
            "approval_policy_ref": POLICY,
            "purpose": PURPOSE,
            "allow_synthetic": True,
        }
    # Export proof includes mechanical excerpt checks, never real human approval claims.
    put(root, "export_checks.json", canonical(exports))
    release = {}
    for name, bundle in bundles.items():
        release[name] = dict(
            bundle,
            knowledge_version=docs_by_profile[name]["knowledge.json"]["knowledge_version"],
            synthetic=True,
            real_approved_count=0,
            app_assets=name == "e01-phone",
            total_size_bytes=sum(r["size_bytes"] for r in bundle["files"].values()),
        )
    put(root, "release_pins.json", canonical(release))
    cases = []

    def case(case_id, profile, operation, bundle=None, primitive=None, mutation_of=None):
        inputs = {
            "operation": operation,
            "bundle": bundle or bundles.get(profile),
            "primitive": primitive,
        }
        expected = run_oracle(root, inputs)
        eref = put(root, "expected/" + case_id + ".json", canonical(expected))
        cases.append(
            {
                "case_id": case_id,
                "profile": profile,
                "layer": "D-canonical" if primitive else "D-loader-query",
                "inputs": inputs,
                "expected": eref,
                "mutation_of": mutation_of,
            }
        )

    for profile in bundles:
        case("LOAD-" + profile, profile, {"type": "load"})
    contexts = {
        "full": CONTEXT,
        "partial": {"substrate": "SYN-steel"},
        "missing": {},
        "mismatch": dict(CONTEXT, substrate="SYN-wood"),
    }
    for variant, ctx in contexts.items():
        for kind in KINDS:
            case(
                "E01-" + variant + "-" + kind,
                "e01-phone",
                {
                    "type": "query",
                    "area": "domain",
                    "category_id": 302,
                    "kind": kind,
                    "context": ctx,
                },
            )
            case(
                "COMMON-" + variant + "-" + kind,
                "e01-phone",
                {
                    "type": "query",
                    "area": "common",
                    "concept_ids": ["GEN"],
                    "kind": kind,
                    "context": ctx,
                },
            )
    case(
        "E01-empty-concept",
        "e01-phone",
        {
            "type": "query",
            "area": "common",
            "concept_ids": ["SYN-absent"],
            "kind": "check",
            "context": CONTEXT,
        },
    )
    case("E01-index-zero", "e01-phone", {"type": "class_index", "class_index": 0})
    for category in (9000, 9001):
        for variant, ctx in contexts.items():
            for kind in ("cause", "check"):
                case(
                    f"JVM-{category}-{variant}-{kind}",
                    "logic-jvm",
                    {
                        "type": "query",
                        "area": "domain",
                        "category_id": category,
                        "kind": kind,
                        "context": ctx,
                    },
                )
    for enabled in (False, True):
        for variant, ctx in [
            ("full", CONTEXT),
            ("missing", {}),
            ("matched", dict(CONTEXT, exposure="SYN-UV")),
        ]:
            case(
                f"EXT-{enabled}-{variant}",
                "logic-jvm",
                {
                    "type": "query",
                    "area": "extension",
                    "concept_ids": ["EXT-SYN"],
                    "kind": "check",
                    "context": ctx,
                    "explicitly_enabled": enabled,
                },
            )
    case(
        "JVM-extension-dependency-disabled",
        "logic-jvm",
        {
            "type": "query",
            "area": "domain",
            "category_id": 9000,
            "kind": "check",
            "context": dict(CONTEXT, exposure="SYN-UV"),
        },
    )
    for variant, ctx in [("full", CONTEXT), ("missing", {})]:
        case(
            "PATH128-" + variant,
            "path128-jvm",
            {
                "type": "query",
                "area": "domain",
                "category_id": 9000,
                "kind": "cause",
                "context": ctx,
            },
        )

    def mutant(case_id, edit, profile="e01-phone", tokens=None):
        raw = {
            n: (root / bundles[profile]["bundle_dir"] / n).read_bytes()
            for n in (*FILES, "manifest.json")
        }
        # Mutate the exported bytes, whose sorted entry/approval order may differ
        # from the authored candidate. Keep all unrelated sidecar pins intact.
        docs = {name: strict_json(data) for name, data in raw.items()}
        overrides = {}
        edit(docs, raw, overrides)
        if tokens:
            name, field, token = tokens
            needle = ('"' + field + '":"SYN_INTEGER_TOKEN"').encode()
            data = encoded(docs[name])
            assert needle in data
            raw[name] = data.replace(needle, ('"' + field + '":' + token).encode())
            docs["manifest.json"]["files"][name] = {
                "file_sha256": sha256(raw[name]),
                "size_bytes": len(raw[name]),
            }
            raw["manifest.json"] = encoded(docs["manifest.json"])
        bundle = write_bundle(root, "rejections/" + case_id, raw)
        bundle.update(overrides)
        case(case_id, profile, {"type": "load"}, bundle, mutation_of="LOAD-" + profile)

    def mutate_document(docs, raw, overrides, filename, mutate):
        mutate(docs[filename])
        raw[filename] = encoded(docs[filename])
        if filename != "manifest.json":
            docs["manifest.json"]["files"][filename] = {
                "file_sha256": sha256(raw[filename]),
                "size_bytes": len(raw[filename]),
            }
        raw["manifest.json"] = encoded(docs["manifest.json"])

    mutant("REJECT-missing-file", lambda d, r, o: r.pop("rights.json"))
    mutant("REJECT-extra-file", lambda d, r, o: r.update({"extra.json": b"{}"}))

    def duplicate(d, r, o):
        r["knowledge.json"] = (
            r["knowledge.json"][:-1] + b',"schema_version":"nova508.knowledge.v1"}'
        )
        d["manifest.json"]["files"]["knowledge.json"] = {
            "file_sha256": sha256(r["knowledge.json"]),
            "size_bytes": len(r["knowledge.json"]),
        }
        r["manifest.json"] = encoded(d["manifest.json"])

    mutant("REJECT-duplicate-key", duplicate)
    mutant(
        "REJECT-content-hash",
        lambda d, r, o: r.update({"knowledge.json": r["knowledge.json"] + b" "}),
    )
    mutant(
        "REJECT-file-size",
        lambda d, r, o: mutate_document(
            d,
            r,
            o,
            "manifest.json",
            lambda m: m["files"]["knowledge.json"].update(
                size_bytes=m["files"]["knowledge.json"]["size_bytes"] + 1
            ),
        ),
    )
    mutant("REJECT-policy", lambda d, r, o: o.update(approval_policy_ref="SYN-other-policy"))
    mutant("REJECT-purpose", lambda d, r, o: o.update(purpose="rag_index"))
    mutant("REJECT-synthetic-disabled", lambda d, r, o: o.update(allow_synthetic=False))
    mutant(
        "REJECT-external-manifest-pin",
        lambda d, r, o: o.update(expected_manifest_sha256=support["config.json"]["sha256"]),
    )
    mutant(
        "REJECT-map-index",
        lambda d, r, o: mutate_document(
            d,
            r,
            o,
            "manifest.json",
            lambda m: m["class_map"]["index_to_category"][0].update(category_id=9000),
        ),
    )

    def unregistered_category(d, r, o):
        d["knowledge.json"]["domain_entries"][0]["category_id"] = 9000
        r.update(seal_documents(d))

    mutant("REJECT-map-category", unregistered_category)
    # Raw integer tokens reach strict typed loader unchanged; entry hash is irrelevant after schema failure.
    for label, token in [
        ("zero", "0"),
        ("negative", "-1"),
        ("decimal", "302.0"),
        ("exponent", "302e0"),
        ("bool", "true"),
        ("max-plus-one", str(MAX_INTEGER + 1)),
    ]:
        mutant(
            "INT-category-" + label,
            lambda d, r, o: d["knowledge.json"]["domain_entries"][0].update(
                category_id="SYN_INTEGER_TOKEN"
            ),
            tokens=("knowledge.json", "category_id", token),
        )
    for label, value in [("max-minus-one", MAX_INTEGER - 1), ("max", MAX_INTEGER)]:
        docs = copy.deepcopy(docs_by_profile["logic-jvm"])
        for entry in docs["knowledge.json"]["domain_entries"]:
            if entry["category_id"] == 9000:
                entry["category_id"] = value
        cm = docs["manifest.json"]["class_map"]
        cm["name"] = "SYN-INT-" + label
        cm["registered_category_ids"] = [value, 9001]
        cm["index_to_category"][0]["category_id"] = value
        mref = put(
            root,
            "maps/" + cm["name"] + ".json",
            canonical(
                {k: v for k, v in cm.items() if k not in ("file_sha256", "canonical_digest")}
            ),
        )
        cm["file_sha256"] = mref["sha256"]
        bundle = write_bundle(root, "jvm/INT-" + label, seal_documents(docs))
        case(
            "INT-category-" + label,
            "logic-jvm",
            {
                "type": "query",
                "area": "domain",
                "category_id": value,
                "kind": "cause",
                "context": CONTEXT,
            },
            bundle,
        )
    fixture = "tests/server/fixtures/knowledge_v1/canonical_integer_boundaries.json"
    original = (repo / fixture).read_bytes()
    if original != subprocess.check_output(["git", "show", D_COMMIT + ":" + fixture], cwd=repo):
        raise ValueError("canonical fixture changed")
    pref = put(root, "integers/canonical_integer_boundaries.json", original)
    case("INT-canonical-original", "parser-boundary", {"type": "canonical"}, primitive=pref)
    for label, value in [
        ("max-minus-one", MAX_INTEGER - 1),
        ("max", MAX_INTEGER),
        ("max-plus-one", MAX_INTEGER + 1),
        ("min-minus-one", -MAX_INTEGER - 1),
        ("min", -MAX_INTEGER),
        ("min-plus-one", -MAX_INTEGER + 1),
    ]:
        pref = put(root, "integers/" + label + ".json", encoded({"value": value}))
        case("INT-canonical-" + label, "parser-boundary", {"type": "canonical"}, primitive=pref)
    for label, op in [
        (
            "category-is-index",
            {
                "type": "query",
                "area": "domain",
                "category_id": 0,
                "kind": "check",
                "context": CONTEXT,
            },
        ),
        ("bool-index", {"type": "class_index", "class_index": True}),
        ("unregistered-index", {"type": "class_index", "class_index": 1}),
        (
            "context-number",
            {
                "type": "query",
                "area": "domain",
                "category_id": 302,
                "kind": "check",
                "context": {"substrate": 1},
            },
        ),
        (
            "kind-unknown",
            {
                "type": "query",
                "area": "domain",
                "category_id": 302,
                "kind": "repair",
                "context": CONTEXT,
            },
        ),
    ]:
        case("QUERY-" + label, "e01-phone", op)
    manifest = {
        "schema_version": "nova508.s1.knowledge-comparisons.v1",
        "dataset_version": VERSION,
        "synthetic": True,
        "app_bundle": "e01-phone",
        "jvm_only_profiles": ["logic-jvm", "path128-jvm", "path129-jvm", "parser-boundary"],
        "oracles": {
            "D": {"commit": D_COMMIT, "files": oracle_files},
            "E_map": {
                "commit": subprocess.check_output(
                    ["git", "rev-parse", E_COMMIT], cwd=repo, text=True
                ).strip(),
                "path": E_MAP,
                "sha256": E_MAP_SHA,
            },
        },
        "generation": {
            "generator_commit": generator_commit,
            "generator_sha256": sha256((repo / producer).read_bytes()),
            "command": [
                "python",
                "-m",
                "server.tools.s1_syn_bundle",
                "--output",
                "{OUTPUT}",
                "--generator-commit",
                generator_commit,
            ],
        },
        "release_pins": ref(root, "release_pins.json"),
        "cases": cases,
        "files": {
            p.relative_to(root).as_posix(): ref(root, p.relative_to(root))
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
        "semantics": {
            "eligible": "matched; exact D field name remains eligible",
            "selection_order": "D loaded area order then entry_id; not dependency order",
            "dependency_order": "separate D dependency_order output on load cases",
            "unknown_rendering": "D renderer asks conditions and exposes audit ID only; unknown payload is not model text",
            "map_boundary": "D validates internal index/category invariants; external map file SHA is a separate app admission pin",
            "canonical_boundary": "generic canonical checks integer magnitude; strict integer token typing is tested via D loader, not inferred from generic serialization",
        },
    }
    mref = put(root, "manifest.json", canonical(manifest))
    put(root, "catalog_pin.json", canonical(mref))
    return manifest, mref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator-commit", required=True)
    args = parser.parse_args()
    manifest, pin = generate(args.output, args.generator_commit)
    print(
        json.dumps(
            {"manifest": pin, "cases": len(manifest["cases"]), "synthetic": True},
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

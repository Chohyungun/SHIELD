"""Explicit export to a new directory; no activation, indexing, or model execution.

The externally pinned candidate bundle has already been mechanically checked and
its human approval ledger issued separately. This exporter never issues approvals.
"""

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path

from server.report.knowledge_v1 import load_knowledge_v1
from server.report.knowledge_v1_excerpt import verify_pdf_excerpt
from server.report.knowledge_v1_schema import AREAS, FILES
from server.report.knowledge_v1_validation import (
    canonical,
    counts,
    fail,
    read_bundle,
    sha256,
    strict_json,
    validate_entries,
)


def export_candidates(
    candidate_dir,
    destination,
    *,
    expected_manifest_sha256,
    approval_policy_ref,
    purpose,
    input_files,
    pdf_files,
    rights_files,
    allow_synthetic=False,
):
    """All source paths are caller-supplied; evidence_ref is never followed as a path."""
    dst = Path(destination).absolute()
    if dst.exists() or dst.is_symlink() or any(p.is_symlink() for p in dst.parents):
        fail("K_OUTPUT_EXISTS", "new non-symlink destination required")
    docs = read_bundle(
        candidate_dir, expected_manifest_sha256, approval_policy_ref, purpose, allow_synthetic
    )
    entries, _, excluded = validate_entries(docs)
    manifest = docs["manifest.json"]
    if set(input_files) != {"original", "ai_review"}:
        fail("K_INPUT_HASH", "both read-only input files required")
    for key, path in input_files.items():
        if sha256(Path(path).read_bytes()) != manifest["inputs"][key]:
            fail("K_INPUT_HASH", key)
    selected = set(entries) - set(excluded)
    report = {
        "input_count": len(entries),
        "included_count": len(selected),
        "real_knowledge_count": 0 if manifest["synthetic"] else len(selected),
        "synthetic": manifest["synthetic"],
        "excluded": excluded,
        "reason_counts": dict(
            sorted(Counter(c for v in excluded.values() for c in set(v)).items())
        ),
        "approval_policy_ref": approval_policy_ref,
        "input_manifest_sha256": expected_manifest_sha256,
    }
    out = copy.deepcopy(docs)
    k = out["knowledge.json"]
    for area in AREAS:
        k[f"{area}_entries"] = sorted(
            (e for e in k[f"{area}_entries"] if e["entry_id"] in selected),
            key=lambda e: e["entry_id"],
        )
    out["approvals.json"]["approvals"] = sorted(
        (a for a in out["approvals.json"]["approvals"] if a["entry_id"] in selected),
        key=lambda a: a["entry_id"],
    )
    verification = []
    if selected:
        # Preserve the exact sidecar bytes bound by the human ledger. Do not silently
        # reissue a person's approval against newly pruned/rehashed evidence files.
        sources = {s["source_id"]: s for s in docs["sources.json"]["sources"]}
        rights = {r["rights_id"]: r for r in docs["rights.json"]["rights"]}
        by_chunk = {}
        for entry in entries.values():
            by_chunk.setdefault(entry["chunk_id"], set()).add(entry["rights_id"])
        for ev in docs["evidence.json"]["evidence"]:
            sid = ev["source_id"]
            # Only the exact chunk -> entry -> rights link grants this excerpt.
            # All references, including excluded entries, must agree. A different
            # chunk's permission or an orphan source-level permission is insufficient.
            linked = [rights[rid] for rid in sorted(by_chunk.get(ev["chunk_id"], ()))]
            allowed = [
                r
                for r in linked
                if r["status"] == "allowed"
                and r["conditions_satisfied"]
                and purpose in r["allowed_purposes"]
                and manifest["audience"] in r["audience"]
            ]
            if not linked or len(allowed) != len(linked):
                fail(
                    "K_EXPORT_REVIEW_REQUIRED",
                    "unreleasable sidecar excerpt: prepare a scoped "
                    "candidate and issue approvals for its sidecar hashes before export",
                )
            if sid not in pdf_files:
                fail("K_PDF_HASH", f"explicit PDF path missing: {sid}")
            verification.append(
                {
                    "chunk_id": ev["chunk_id"],
                    **verify_pdf_excerpt(
                        pdf_files[sid], sources[sid]["pdf_sha256"], ev["pdf_page"], ev["quote"]
                    ),
                }
            )
            for r in allowed:
                path = rights_files.get(r["rights_id"])
                if path is None or sha256(Path(path).read_bytes()) != r["evidence_file_sha256"]:
                    fail("K_RIGHTS", f"rights evidence file mismatch: {r['rights_id']}")
    else:
        # No retained approval references: an empty bundle contains no source excerpts.
        out["sources.json"]["sources"] = []
        out["evidence.json"]["evidence"] = []
        out["rights.json"]["rights"] = []
    raw = {}
    for name in FILES:
        if selected and name in ("sources.json", "evidence.json", "rights.json"):
            raw[name] = docs.raw[name]
        else:
            raw[name] = canonical(out[name])
    # No timestamps or destination path in the bundle: repeated export is deterministic.
    mout = out["manifest.json"]
    mout["files"] = {n: {"file_sha256": sha256(b), "size_bytes": len(b)} for n, b in raw.items()}
    mout["counts"] = counts(k)
    raw["manifest.json"] = canonical(mout)
    digest = sha256(raw["manifest.json"])
    # Validate everything in memory before creating the new directory.
    validate_entries(out)
    dst.mkdir(parents=True, exist_ok=False)
    for name, data in raw.items():
        with (dst / name).open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    load_knowledge_v1(dst, digest, approval_policy_ref, purpose, allow_synthetic)
    report.update(manifest_sha256=digest, excerpt_checks=verification)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("candidate", "destination", "inputs", "pdfs", "rights"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--approval-policy-ref", required=True)
    ap.add_argument("--purpose", choices=("rag_index", "phone_distribution", "sft"), required=True)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    print(
        json.dumps(
            export_candidates(
                a.candidate,
                a.destination,
                expected_manifest_sha256=a.manifest_sha256,
                approval_policy_ref=a.approval_policy_ref,
                purpose=a.purpose,
                input_files=strict_json(a.inputs.read_bytes()),
                pdf_files=strict_json(a.pdfs.read_bytes()),
                rights_files=strict_json(a.rights.read_bytes()),
                allow_synthetic=a.allow_synthetic,
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

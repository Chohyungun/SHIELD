"""Compare the Android corpus probe with the Mac reference. Corpus text stays out of the output."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from stage_report6_assets import CORPUS_RELEASE, PROFILE

MIN_EMBEDDING_COSINE = 0.9999
MAX_SCORE_DELTA = 0.0001


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit_vector(encoded: str) -> np.ndarray:
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != 4096:
        raise ValueError("Expected 1024 little-endian float32 values")
    vector = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or not 0.99 < norm < 1.01:
        raise ValueError("Invalid L2-normalized embedding")
    return vector / norm


def reference(args: argparse.Namespace, release: dict, release_sha: str) -> dict:
    runtime = json.loads(PROFILE.read_bytes())["runtime_revision"]
    for name, pin in release["files"].items():
        source = args.corpus / name
        if source.is_symlink() or source.stat().st_size != pin["bytes"] or file_sha256(source) != pin["sha256"]:
            raise ValueError(f"Corpus release mismatch: {name}")
    if file_sha256(args.model) != release["embedding_sha256"]:
        raise ValueError("Wrong embedding model")
    if subprocess.check_output([args.cli, "runtime"], timeout=15).decode().strip() != runtime:
        raise ValueError("Wrong Mac runtime")
    with (args.corpus / "chunks.jsonl").open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream]
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != release["rows"] or len(set(ids)) != len(ids):
        raise ValueError("Wrong row count or duplicated chunk IDs")
    vectors = np.fromfile(args.corpus / "index/vectors.f16le", dtype="<f2").reshape(len(ids), 1024).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid corpus vector")
    probes = []
    for row in release["probe_rows"]:
        raw = subprocess.run([args.cli, "embed", args.model, "-"], input=chunks[row]["original"].encode(),
                             capture_output=True, timeout=30, check=True).stdout
        embedding = base64.b64encode(raw).decode("ascii")
        scores = np.clip((vectors @ unit_vector(embedding)) / norms, -1, 1)
        best = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:4]
        probes.append({"row": row, "embedding_f32le": embedding,
                       "hits": [{"chunk_id": ids[i], "cosine": float(scores[i])} for i in best]})
    return {"release_sha256": release_sha, "probes": probes}


def compare(host: dict, phone: dict, release_sha: str, rows: list[int]) -> list[dict]:
    for receipt in (host, phone):
        if receipt["release_sha256"] != release_sha or [p["row"] for p in receipt["probes"]] != rows:
            raise ValueError("Probe release or rows differ")
    comparisons = []
    for expected, actual in zip(host["probes"], phone["probes"], strict=True):
        host_embedding = expected["embedding_f32le"]
        phone_embedding = actual["embedding_f32le"]
        similarity = float(np.clip(unit_vector(host_embedding) @ unit_vector(phone_embedding), -1, 1))
        expected_ids = [hit["chunk_id"] for hit in expected["hits"]]
        actual_ids = [hit["chunk_id"] for hit in actual["hits"]]
        order_matches = len(set(expected_ids)) == 4 and expected_ids == actual_ids
        if order_matches:
            deltas = [abs(e["cosine"] - a["cosine"]) for e, a in zip(expected["hits"], actual["hits"], strict=True)]
            max_delta = max(deltas) if np.all(np.isfinite(deltas)) else None
        else:
            max_delta = None
        comparisons.append({
            "row": expected["row"], "embedding_exact": host_embedding == phone_embedding,
            "embedding_cosine": similarity, "top4_order_matches": order_matches, "max_score_delta": max_delta,
            "pass": similarity >= MIN_EMBEDDING_COSINE and max_delta is not None and max_delta <= MAX_SCORE_DELTA,
        })
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    mac = sub.add_parser("reference")
    for name in ("corpus", "model", "cli", "out"):
        mac.add_argument("--" + name, required=True, type=Path)
    phone = sub.add_parser("compare")
    phone.add_argument("--host", required=True, type=Path)
    phone.add_argument("--phone", required=True, type=Path)
    args = parser.parse_args()
    release_bytes = CORPUS_RELEASE.read_bytes()
    release_sha = hashlib.sha256(release_bytes).hexdigest()
    release = json.loads(release_bytes)
    if args.command == "reference":
        result = reference(args, release, release_sha)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, allow_nan=False)
        return
    host, android = (json.loads(path.read_bytes()) for path in (args.host, args.phone))
    results = compare(host, android, release_sha, release["probe_rows"])
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
    if not all(result["pass"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

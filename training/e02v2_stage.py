"""Stage only the approved E02 v2 split's image members into the runtime."""

from __future__ import annotations

import csv
import io
import json
import tarfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp

from training.e02_subset import BASE_REFS
from training.hashing import sha256_bytes, sha256_file
from training.importer import _check_member, _safe_rel, subset_manifest
from training.paths import check_data_source, load_approval


def _read_sealed(source, listed, name):
    data = (source / name).read_bytes()
    if sha256_bytes(data) != listed.get(name):
        raise ValueError(f"Sealed subset metadata differs: {name}")
    return data


def _matches_stage(dest, metadata, selected):
    if dest.is_symlink() or not dest.is_dir():
        return False
    try:
        resolved = dest.resolve()
        for name, payload in metadata.items():
            path = dest / name
            if path.is_symlink() or path.read_bytes() != payload:
                return False
        for members in selected.values():
            for rel, digest in members.items():
                path = dest / rel
                if path.resolve() != resolved / rel or sha256_file(path) != digest:
                    return False
    except (OSError, RuntimeError):
        return False
    return True


def stage_splits(work, vm, subset_id, approval, complete, splits, *, reuse=False):
    """Verify metadata and individual selected image bytes without extracting other images."""
    if set(splits) not in ({"train"}, {"val"}, {"train", "val"}, {"test"}, {"r0"}):
        raise ValueError("Unexpected split selection for E02 v2")
    return _stage_splits(work, vm, subset_id, approval, complete, splits, reuse=reuse)


def _stage_splits(
    work,
    vm,
    subset_id,
    approval,
    complete,
    splits,
    *,
    reuse=False,
    verify_rows=None,
):
    if "holdout" in splits and (set(splits) != {"test", "holdout"} or verify_rows is None):
        raise ValueError("Common holdout staging requires the separate verified evaluation scope")
    if Path(subset_id).name != subset_id:
        raise ValueError("Invalid E02 v2 subset identifier")
    source = work / "subsets" / subset_id
    granted = load_approval(approval)
    if (granted.subset_id, granted.complete_sha256) != (subset_id, complete):
        raise PermissionError("Subset approval differs from the frozen data identity")
    check_data_source(source, approval)
    listed = subset_manifest(source)
    source_csv = csv.DictReader(
        io.StringIO(_read_sealed(source, listed, "subset_images.csv").decode())
    )
    rows = [r for r in source_csv if r["scheme"] == "noniid" and r["split"] in splits]
    if not rows:
        raise ValueError("The approved split selection has no image rows")
    if verify_rows is not None:
        verify_rows(listed, rows)
    keys = {r["image_key"] for r in rows}
    annotations = _read_sealed(source, listed, "annotations.jsonl").splitlines()
    classes = _read_sealed(source, listed, "classes.yaml")
    meta = _read_sealed(source, listed, "meta.json")
    selected = defaultdict(dict)
    for row in rows:
        shard, member = (_safe_rel(row[k]) for k in ("tar_shard", "tar_member"))
        digest = row["image_sha256"]
        if shard not in listed or selected[shard].setdefault(member, digest) != digest:
            raise ValueError("Selected image differs from the sealed subset index")

    base_shards = set()
    base = source
    if BASE_REFS in listed:
        refs = json.loads(_read_sealed(source, listed, BASE_REFS))
        if Path(refs["subset_id"]).name != refs["subset_id"]:
            raise ValueError("Invalid pinned base subset identifier")
        base = source.parent / refs["subset_id"]
        if base == source or (base / "COMPLETE").read_text().strip() != refs["complete_sha256"]:
            raise ValueError("Referenced base subset differs")
        base_shards = set(refs["shards"])
        base_listed = subset_manifest(base)
        if any(
            listed.get(shard) != base_listed.get(shard) for shard in selected.keys() & base_shards
        ):
            raise ValueError("Referenced E01 shard digest differs")

    csv_buffer = io.StringIO(newline="")
    csv_out = csv.DictWriter(csv_buffer, fieldnames=source_csv.fieldnames)
    csv_out.writeheader()
    csv_out.writerows(rows)
    metadata = {
        "subset_images.csv": csv_buffer.getvalue().encode(),
        "annotations.jsonl": b"".join(
            line + b"\n"
            for line in annotations
            if line.strip() and json.loads(line)["image_key"] in keys
        ),
        "classes.yaml": classes,
        "meta.json": meta,
        "COMPLETE": (complete + "\n").encode(),
    }
    vm.mkdir(parents=True, exist_ok=True)
    if reuse:
        for candidate in sorted(vm.glob(f"{subset_id}-*")):
            if _matches_stage(candidate, metadata, selected):
                return candidate
    dest = Path(mkdtemp(prefix=f"{subset_id}-", dir=vm))
    for shard, members in sorted(selected.items()):
        root = base if shard in base_shards else source
        with tarfile.open(root / shard, "r:") as archive:
            found = {}
            for entry in archive.getmembers():
                rel = _check_member(entry)
                if rel in members:
                    if rel in found:
                        raise ValueError("Duplicate selected image member")
                    found[rel] = entry
            if found.keys() != members.keys():
                raise ValueError("Selected image member is missing")
            for rel, entry in found.items():
                with closing(archive.extractfile(entry)) as member:
                    payload = member.read()
                if sha256_bytes(payload) != members[rel]:
                    raise ValueError("Selected image checksum differs")
                path = dest / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(payload)
    for name, payload in metadata.items():
        with (dest / name).open("xb") as file:
            file.write(payload)
    return dest

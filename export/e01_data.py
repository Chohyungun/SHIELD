"""E01 tar shard에서 허용된 train/val 이미지만 추출하고 선택표를 봉인한다."""

from __future__ import annotations

import csv
import os
import re
import shutil
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from export.e01_common import check_deadline, digest, new_bytes, new_json, safe_rel, sha256_file

SPLITS = ("train", "val", "test", "holdout")
SIZES = {"calibration": 128, "compare": 8, "phone": 50}
META = ("subset_images.csv", "assignments.csv", "annotations.jsonl", "classes.yaml", "meta.json")


def read_assignments(root: Path, scheme: str) -> list[dict]:
    from training.data import _join_assignments

    with (root / "subset_images.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty subset")
    if not {"scheme", "bucket", "split"} <= rows[0].keys():
        keys = {r["image_key"] for r in rows}
        rows = _join_assignments(root, rows)
        if {r["image_key"] for r in rows if r["scheme"] == scheme
                or r.get("bucket") == "holdout" or r.get("split") == "holdout"} != keys:
            raise ValueError("missing assignment for selected scheme")
    selected, holdout_seen = [], {}
    for row in rows:
        held = row.get("bucket") == "holdout" or row.get("split") == "holdout"
        if row["scheme"] != scheme and not held:
            continue
        if held:
            # 공통 보류가 scheme별로 반복될 수 있다. 분할/출처가 같을 때만 한 번 센다.
            signature = {k: v for k, v in row.items() if k != "scheme"}
            old = holdout_seen.get(row["image_key"])
            if old is not None:
                if old != signature:
                    raise ValueError("inconsistent common holdout assignments")
                continue
            holdout_seen[row["image_key"]] = signature
        selected.append(row)
    return selected


@dataclass(frozen=True)
class Isolation:
    excluded_val_keys: frozenset[str]
    summary: dict


def intersections(groups: dict) -> dict:
    return {f"{left}/{right}": {key: len(groups[left][key] & groups[right][key])
                              for key in groups[left]}
            for i, left in enumerate(SPLITS) for right in SPLITS[i + 1:]}


def check_isolation(rows: list[dict]) -> Isolation:
    """선택 전에 모든 해당 scheme 분할을 검사(이미지 해독 없음)."""
    groups = {s: {k: set() for k in ("image_key", "image_sha256", "group_id")}
              for s in SPLITS}
    seen = set()
    members = {}
    for r in rows:
        if r.get("quarantine"):
            continue
        split = r.get("split")
        if split not in SPLITS or ((r.get("bucket") == "holdout") != (split == "holdout")):
            raise ValueError("unknown or contradictory split/bucket")
        if split != "holdout" and r.get("bucket") not in ("s1", "s2", "s3"):
            raise ValueError("unknown silo")
        if not all(r.get(k) for k in groups[split]):
            raise ValueError("missing split identity")
        if not re.fullmatch(r"[0-9a-f]{64}", r["image_sha256"]):
            raise ValueError("invalid image SHA")
        if r["image_key"] in seen:
            raise ValueError("duplicate image key/assignment")
        seen.add(r["image_key"])
        member = safe_rel(r["tar_member"])
        safe_rel(r["tar_shard"])
        if not member.startswith("images/") or Path(member).suffix.lower() not in {
                ".jpg", ".jpeg", ".png"}:
            raise ValueError("unsupported image member")
        if member in members and members[member] != r["image_sha256"]:
            raise ValueError("same member has different SHA")
        members[member] = r["image_sha256"]
        for k in groups[split]:
            groups[split][k].add(r[k])
    before = intersections(groups)
    for pair, counts in before.items():
        for key, n in counts.items():
            if n and not (key == "image_sha256" and pair in {"val/test", "val/holdout"}):
                raise ValueError(f"split leakage: {pair} {key}")
    active = [r for r in rows if not r.get("quarantine")]
    matches = {split: {r["image_key"] for r in active if r["split"] == "val"
                      and r["image_sha256"] in groups[split]["image_sha256"]}
               for split in ("test", "holdout")}
    excluded = frozenset(matches["test"] | matches["holdout"])
    # 합성 시험에도 같은 1장 규칙을 적용한다. 중복 SHA 수가 아니라 val 행 수다.
    if len(excluded) != 1:
        raise ValueError(f"val exclusion count: {len(excluded)} != 1")
    after_groups = {s: {k: {r[k] for r in active if r["split"] == s
                            and r["image_key"] not in excluded}
                       for k in groups[s]} for s in SPLITS}
    after = intersections(after_groups)
    if any(n for pair in after.values() for n in pair.values()):
        raise ValueError("split leakage remains after val exclusion")
    return Isolation(excluded, {
        "split_counts": {s: len(groups[s]["image_key"]) for s in SPLITS},
        "cross_split_intersections": {"before_exclusion": before, "after_exclusion": after},
        "same_split_duplicate_sha256_rows": {
            s: len(groups[s]["image_key"]) - len(groups[s]["image_sha256"]) for s in SPLITS},
        "val_exclusion": {"reason": "image_sha256_matches_test_or_holdout", "count": len(excluded),
                          "matches_by_split": {s: len(keys) for s, keys in matches.items()}},
    })


def alias(item) -> str:
    return digest(item.image_key.encode()) + Path(item.rel_path).suffix.lower()


def choose(items: list, n: int, *, image_shas: dict | None = None) -> list:
    ordered = sorted(items, key=alias)
    names = [alias(it) for it in ordered]
    if len(set(names)) != len(names):
        raise ValueError("duplicate aliases")
    if image_shas is not None:
        unique = {}
        for it in ordered:
            unique.setdefault(image_shas[it.image_key], it)
        ordered = list(unique.values())
    if len(ordered) < n:
        raise ValueError("duplicate aliases or insufficient selection candidates")
    indices = sorted(np.random.default_rng(0).choice(len(ordered), n, replace=False))
    return [ordered[i] for i in indices]


@dataclass
class Prepared:
    index: object
    train: list
    val: list
    choices: dict
    identity: dict
    summary: dict
    private_file: Path


def prepare(src: Path, dst: Path, cfg, approval: Path | None, *, deadline: float) -> Prepared:
    from training.data import data_inputs, load_index, select
    from training.importer import _check_member, verify_subset
    from training.paths import check_data_source

    src, dst = Path(src), Path(dst)
    check_deadline(deadline)
    kind = check_data_source(src, approval)
    # verify_subset의 manifest 경로를 읽기 전에 symlink/탈출을 거부한다.
    for line in (src / "SHA256SUMS").read_text().splitlines():
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError("bad SHA256SUMS")
        p = src / safe_rel(parts[1])
        if p.is_symlink() or not p.resolve().is_relative_to(src.resolve()):
            raise ValueError("subset source escapes its root")
    listed = verify_subset(src)
    for name in META:
        if (src / name).exists() and name not in listed:
            raise ValueError(f"unhashed metadata: {name}")
    rows = read_assignments(src, cfg.data.scheme)
    isolation = check_isolation(rows)
    index = load_index(src, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude)
    train = select(index, "train", cfg.data.silos)
    original_val = select(index, "val", cfg.data.silos)
    if not isolation.excluded_val_keys <= {it.image_key for it in original_val}:
        raise ValueError("excluded val is missing from the training validation index")
    val = [it for it in original_val if it.image_key not in isolation.excluded_val_keys]
    if {it.bucket for it in val} != {"s1", "s2", "s3"}:
        raise ValueError("val must contain every silo")
    val_by_silo = {s: sum(it.bucket == s for it in val) for s in ("s1", "s2", "s3")}
    if kind == "approved" and (len(original_val) != 602
                               or val_by_silo != {"s1": 182, "s2": 191, "s3": 228}):
        raise ValueError("E01 val counts differ from the frozen 602 -> 601 gate")
    image_shas = {r["image_key"]: r["image_sha256"] for r in rows}
    choices = {"calibration": choose(train, 128), "compare": choose(val, 8, image_shas=image_shas),
               "phone": choose(val, 50, image_shas=image_shas)}
    # 체크포인트 출처는 원래 학습 인덱스다. 변환용 제외로 원천 식별자를 바꾸지 않는다.
    identity = data_inputs(index)
    by_key = {r["image_key"]: r for r in rows if not r.get("quarantine")}
    wanted = {}
    private_rows = []
    for it in train + val:
        r = by_key[it.image_key]
        key = (r["tar_shard"], r["tar_member"])
        if r["tar_shard"] not in listed or key in wanted:
            raise ValueError("missing shard or duplicate selected member")
        wanted[key] = r
        private_rows.append({k: r[k] for k in
                             ("image_key", "image_sha256", "split", "bucket", "group_id",
                              "tar_member", "tar_shard")} | {"alias": alias(it)})
    # 새 폴더만. 중단된 부분 폴더를 재사용하지 않는다.
    dst.mkdir(parents=True, exist_ok=False)
    extracted = set()
    for shard in sorted({key[0] for key in wanted}):
        check_deadline(deadline)
        with tarfile.open(src / shard, "r:") as tf:
            seen = set()
            members = tf.getmembers()
            for m in members:
                rel = _check_member(m)
                if rel is not None:
                    if rel in seen:
                        raise ValueError("duplicate tar member")
                    seen.add(rel)
            for m in members:
                key = (shard, m.name)
                if key not in wanted:
                    continue  # test/holdout 이미지 바이트를 추출/해독하지 않는다.
                check_deadline(deadline)
                target = dst / safe_rel(m.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out)
                if sha256_file(target) != wanted[key]["image_sha256"]:
                    raise ValueError("selected image SHA mismatch")
                extracted.add(key)
    if extracted != set(wanted):
        raise ValueError("missing selected image in shards")
    for name in (*META, "COMPLETE", "SHA256SUMS"):
        if (src / name).is_file():
            new_bytes(dst / name, (src / name).read_bytes())
    for it in train + val:
        flat = dst / it.split / "images" / alias(it)
        flat.parent.mkdir(parents=True, exist_ok=True)
        os.link(dst / it.rel_path, flat)
    private = dst / "selection_private.json"
    private_sha = new_json(private, {
        "schema": "nova508.e01.selection/v1", "seed": 0,
        "identity": identity, "rows": sorted(private_rows, key=lambda r: r["alias"]),
        "selected": {k: [alias(it) for it in v] for k, v in choices.items()},
    })
    matched = isolation.summary["val_exclusion"]["matches_by_split"]
    match_names = "/".join(s for s, n in matched.items() if n)
    summary = {"source": kind, "seed": 0, "train": len(train), "val": len(val),
               "val_before_exclusion": len(original_val), "val_by_silo": val_by_silo,
               "val_note": f"val {len(original_val)}장 중 {match_names} 와 바이트가 같은 1장 제외",
               "selection_counts": {k: len(v) for k, v in choices.items()},
               "selection_sha256": private_sha, **isolation.summary,
               "test_holdout_images_decoded": 0,
               "subset_complete_sha256": identity["subset_complete_sha256"]}
    new_json(dst / "preparation.json", summary)
    converted_index = replace(index, root=dst, items=tuple(
        it for it in index.items if it.image_key not in isolation.excluded_val_keys))
    return Prepared(converted_index, train, val, choices, identity, summary, private)


def verify_source_identity(identity: dict, checkpoint_inputs: dict) -> None:
    if any(checkpoint_inputs.get(k) != v for k, v in identity.items()):
        raise ValueError("subset/config split identity differs from training checkpoint")

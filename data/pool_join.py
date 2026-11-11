"""pool v1 ↔ 수집 메타데이터의 합성 연결과 E01 준비 진단.

수집 JSON의 rows 및 synthetic_labels는 A의 시험용 입력 제안이다. 공통 계약을
확정하지 않으며 실제 이미지·라벨 경로는 열지 않는다. 실사용 내보내기는 미결
계약 때문에 항상 거부한다. 합성 계획의 배분은 시험값이며 승인값이 아니다.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from data.class_map import load_class_map
from data.fixtures import SYNTHETIC_DESCRIPTION
from data.manifest import CONTRACT_FILES
from data.paths import (
    DataPaths,
    RealDataAccessDenied,
    check_new_output_dir,
    check_read_path,
    require_real_access,
)
from data.scratch_pool import POOL_FILES
from data.split import Exposure, resolve_exposure

VERSION = "a-pool-join-synthetic-v1"
TARGETS = {302: 500, 101: 250}
UNRESOLVED_CONTRACTS = (
    "casefold_policy", "normal_train_val_allocation", "flat_groups_r2_silos_evaluation",
    "collection_mapping_receipt_and_manifest_hash_scope",
)


class PoolJoinError(ValueError):
    def __init__(self, code: str, details=None):
        self.code, self.details = code, details
        super().__init__(f"{code}: {details}")


@dataclass(frozen=True)
class Allocation:
    bucket: str
    split: str
    scratch: int
    normal: int


@dataclass(frozen=True)
class SyntheticPlan:
    allocations: tuple[Allocation, ...]
    calib_n: int = 100


@dataclass
class JoinResult:
    rows: list[dict]
    report: dict


def _json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value or not value.strip():
        raise PoolJoinError("missing_field", field)
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise PoolJoinError("unsafe_text", field)
    return unicodedata.normalize("NFC", value)


def _relative(value, field: str) -> str:
    _text(value, field)
    if "\\" in value or ":" in value or any(part in ("", ".", "..")
                                               for part in value.split("/")):
        raise PoolJoinError("unsafe_relative_path", field)
    return value


def _digest(value, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise PoolJoinError("invalid_sha256", field)
    return value


def _dimension(value, field: str) -> int:
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise PoolJoinError("invalid_resolution", field)
    return value


def _categories(value) -> list[int]:
    if isinstance(value, str):
        value = [int(item) for item in value.split("|") if item]
    if not isinstance(value, (list, tuple)) or not value or any(type(item) is not int
                                                                            for item in value):
        raise PoolJoinError("invalid_categories")
    if len(set(value)) != len(value):
        raise PoolJoinError("duplicate_categories")
    return sorted(value)


def _index(rows, path_field: str, sha_field: str) -> dict:
    indexed = {}
    for row in rows:
        row = dict(row)
        path = _relative(row.get(path_field), path_field)
        if path_field == "image_key":
            path = unicodedata.normalize("NFC", path)
        basename = unicodedata.normalize("NFC", path.rsplit("/", 1)[-1])
        row[path_field] = path
        row[sha_field] = _digest(row.get(sha_field), sha_field)
        row["width"] = _dimension(row.get("width"), "width")
        row["height"] = _dimension(row.get("height"), "height")
        if basename in indexed:
            code = ("duplicate_join_key" if indexed[basename][sha_field] == row[sha_field]
                    else "ambiguous_basename")
            raise PoolJoinError(code, basename)
        indexed[basename] = row
    return indexed


def _validate_boxes(row: dict, category: int) -> list:
    boxes = row.get("scratch_boxes", [])
    if not isinstance(boxes, list) or (category == 101 and boxes) or (category == 302 and not boxes):
        raise PoolJoinError("invalid_scratch_boxes", row["image_key"])
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in box
        ):
            raise PoolJoinError("invalid_scratch_boxes", row["image_key"])
        left, top, width, height = box
        if min(left, top) < 0 or min(width, height) <= 0 or left + width > row["width"] \
                or top + height > row["height"]:
            raise PoolJoinError("invalid_scratch_boxes", row["image_key"])
    if "n_scratch_boxes" in row and row["n_scratch_boxes"] != len(boxes):
        raise PoolJoinError("box_count_mismatch", row["image_key"])
    return [list(box) for box in boxes]


def join_pool_metadata(scratch, normal, collection, population, assignments, *, pool_summary,
                       split_meta, exposure: Exposure, input_sha256: dict, scheme: str) -> JoinResult:
    """메모리의 합성 메타데이터를 연결한다. 전체 모집단 묶음·배정을 그대로 상속한다."""
    scheme = _text(scheme, "scheme")
    for name in ("pool", "collection", "split_manifest", "exposure"):
        _digest(input_sha256.get(name), name)
    if exposure.source.get("sha256") != input_sha256["exposure"]:
        raise PoolJoinError("exposure_sha_mismatch")
    cmap = load_class_map()
    for source in (pool_summary, split_meta):
        if (source.get("class_map_version"), source.get("class_map_digest")) != (
            cmap.version, cmap.digest()
        ):
            raise PoolJoinError("class_map_mismatch")
    if pool_summary.get("pool_version") != "scratch-pool-v1":
        raise PoolJoinError("pool_version_mismatch")
    pools = _index([dict(row, category_id=category) for category, rows in
                    ((302, scratch), (101, normal)) for row in rows],
                   "image_key", "label_member_sha256")
    collected = _index(collection, "raw_path", "label_sha256")
    members = _index(population, "image_key", "label_member_sha256")
    aliases = defaultdict(set)
    for basename in set(pools) | set(collected) | set(members):
        aliases[basename.casefold()].add(basename)
    collisions = [sorted(names) for names in aliases.values() if len(names) > 1]
    if collisions:
        raise PoolJoinError("casefold_collision", sorted(collisions))
    by_key = {row["image_key"]: row for row in members.values()}
    for row in by_key.values():
        row["group_id"] = _text(row.get("group_id"), "group_id")
        if row.get("official_split") not in ("Training", "Validation"):
            raise PoolJoinError("invalid_official_split")
        row["category_ids"] = _categories(row.get("category_ids"))
        if row.get("image_sha256"):
            _digest(row["image_sha256"], "image_sha256")
    cells, group_cells = {}, {}
    for assignment in assignments:
        key = unicodedata.normalize("NFC", _relative(assignment.get("image_key"),
                                                    "assignment.image_key"))
        selected_scheme = _text(assignment.get("scheme"), "assignment.scheme")
        cell = (_text(assignment.get("bucket"), "bucket"),
                _text(assignment.get("split"), "split"))
        if key not in by_key or (key, selected_scheme) in cells:
            raise PoolJoinError("invalid_assignment", key)
        if cell[1] not in ("train", "val", "test", "holdout") \
                or (cell[0] == "holdout") != (cell[1] == "holdout"):
            raise PoolJoinError("invalid_assignment", cell)
        cells[key, selected_scheme] = cell
        group_key = (by_key[key]["group_id"], selected_scheme)
        if group_key in group_cells and group_cells[group_key] != cell:
            raise PoolJoinError("group_split_conflict", group_key)
        group_cells[group_key] = cell
    if scheme not in {selected_scheme for _, selected_scheme in cells}:
        raise PoolJoinError("missing_scheme", scheme)
    for key, member in by_key.items():
        if not member.get("quarantine") and (key, scheme) not in cells:
            raise PoolJoinError("missing_population_assignment", key)
    missing = set(exposure.keys) - set(by_key)
    if missing:
        raise PoolJoinError("exposure_unresolved", sorted(missing))
    exposed_groups = {by_key[key]["group_id"] for key in exposure.keys}
    for (group_id, selected_scheme), cell in group_cells.items():
        if group_id in exposed_groups and (cell[0] == "holdout" or cell[1] == "test"):
            raise PoolJoinError("exposure_in_evaluation", [group_id, selected_scheme])
    image_relations = defaultdict(set)
    for row in by_key.values():
        if row.get("image_sha256"):
            image_relations[row["image_sha256"]].add(row["image_key"])
    for basename, row in collected.items():
        row["label_path"] = _relative(row.get("label_path"), "label_path")
        row["image_sha256"] = _digest(row.get("image_sha256"), "image_sha256")
        if type(row.get("category_id")) is not int or row["category_id"] not in TARGETS:
            raise PoolJoinError("invalid_category_id")
        if basename in members:
            member = members[basename]
            if member["label_member_sha256"] != row["label_sha256"]:
                raise PoolJoinError("label_sha_mismatch", basename)
            if (member["width"], member["height"]) != (row["width"], row["height"]):
                raise PoolJoinError("resolution_mismatch", basename)
            if member.get("image_sha256") and member["image_sha256"] != row["image_sha256"]:
                raise PoolJoinError("image_sha_mismatch", basename)
            image_relations[row["image_sha256"]].add(member["image_key"])
    for image_sha, keys in image_relations.items():
        if len({by_key[key]["group_id"] for key in keys}) > 1:
            raise PoolJoinError("duplicate_image_group_conflict", image_sha)
        if len({(by_key[key]["width"], by_key[key]["height"],
                 tuple(by_key[key]["category_ids"])) for key in keys}) > 1:
            raise PoolJoinError("duplicate_image_metadata_conflict", image_sha)
    rows, uncollected = [], Counter()
    for basename, pool in sorted(pools.items()):
        key, category = pool["image_key"], pool["category_id"]
        member = by_key.get(key)
        if member is None or (key, scheme) not in cells:
            raise PoolJoinError("missing_population_assignment", key)
        for field in ("label_member_sha256", "width", "height", "group_id", "official_split"):
            if pool.get(field) != member.get(field):
                raise PoolJoinError("pool_manifest_mismatch", [key, field])
        boxes = _validate_boxes(pool, category)
        other = pool.get("other_class_ids", [])
        if not isinstance(other, list) or any(type(item) is not int or item not in cmap.ids
                                              or item == category for item in other):
            raise PoolJoinError("invalid_other_class_ids", key)
        if sorted([category, *other]) != member["category_ids"] or (category == 101 and other):
            raise PoolJoinError("category_mismatch", key)
        if basename not in collected:
            uncollected[str(category)] += 1
            continue
        source = collected[basename]
        if source["label_sha256"] != pool["label_member_sha256"]:
            raise PoolJoinError("label_sha_mismatch", key)
        if source["category_id"] != category:
            raise PoolJoinError("category_mismatch", key)
        if (source["width"], source["height"]) != (pool["width"], pool["height"]):
            raise PoolJoinError("resolution_mismatch", key)
        bucket, split = cells[key, scheme]
        reasons = []
        if other:
            reasons.append("mixed_classes")
        if bucket == "holdout" or split not in ("train", "val"):
            reasons.append("evaluation_asset")
        if split_meta.get("stage") != "provisional":
            reasons.append("split_not_provisional")
        if member.get("quarantine") or str(member.get("task_det")) != "1":
            reasons.append("not_detection_eligible")
        rows.append({**pool, "scratch_boxes": boxes, "other_class_ids": sorted(other),
                     "scheme": scheme, "bucket": bucket, "split": split,
                     **{field: source[field] for field in
                        ("image_sha256", "raw_path", "label_path", "label_sha256")},
                     "class_map_version": cmap.version, "class_map_digest": cmap.digest(),
                     "input_sha256": dict(input_sha256), "held_reasons": reasons,
                     "image_bytes_verified": False})
    duplicate_of = {}
    for row in rows:
        digest = row["image_sha256"]
        if not row["held_reasons"]:
            if digest in duplicate_of:
                row["held_reasons"].append("duplicate_image")
                row["duplicate_of"] = duplicate_of[digest]
            else:
                duplicate_of[digest] = row["image_key"]
    available = Counter(str(row["category_id"]) for row in rows if not row["held_reasons"])
    report = {
        "version": VERSION, "scheme": scheme, "stage": split_meta.get("stage"),
        "real_export_allowed": False, "e01_ready": False,
        "unresolved_contracts": list(UNRESOLVED_CONTRACTS),
        "input_sha256": dict(input_sha256), "pool_images": len(pools),
        "joined_images": len(rows), "uncollected_by_category": dict(sorted(uncollected.items())),
        "collection_outside_pool": len(set(collected) - set(pools)),
        "held_by_reason": dict(sorted(Counter(reason for row in rows
                                              for reason in row["held_reasons"]).items())),
        "available_by_category": {str(category): available[str(category)] for category in TARGETS},
        "shortfall": {str(category): max(0, target - available[str(category)])
                      for category, target in TARGETS.items()},
        "duplicate_image_relations": [sorted(keys) for _, keys in sorted(image_relations.items())
                                      if len(keys) > 1],
        "limitations": ["provisional_split", "image_sha_is_input_record_only",
                        "near_duplicates_not_audited", "test_candidate_is_not_final_test",
                        "metadata_join_does_not_establish_generalization"],
    }
    return JoinResult(rows, report)


def select_synthetic_e01(result: JoinResult, plan: SyntheticPlan, *, purpose="e01") -> dict:
    """500+250 배분 시험. 실사용 승인이나 E01 완료를 생성하지 않는다."""
    if purpose not in ("e01", "calib"):
        raise PoolJoinError("forbidden_purpose", purpose)
    requested, cells = Counter(), set()
    for allocation in plan.allocations:
        cell = (allocation.bucket, allocation.split)
        if cell in cells or allocation.bucket == "holdout" or allocation.split not in ("train", "val"):
            raise PoolJoinError("invalid_plan_cell", cell)
        _text(allocation.bucket, "bucket")
        cells.add(cell)
        if any(type(count) is not int or count < 0 for count in
               (allocation.scratch, allocation.normal)):
            raise PoolJoinError("invalid_plan_count")
        requested[302] += allocation.scratch
        requested[101] += allocation.normal
        if allocation.split == "train" and 10 * allocation.normal > 3 * (
            allocation.scratch + allocation.normal
        ):
            raise PoolJoinError("normal_train_fraction_exceeds_0.30", cell)
    if dict(requested) != TARGETS:
        raise PoolJoinError("target_mismatch", dict(requested))
    if type(plan.calib_n) is not int or plan.calib_n < 0:
        raise PoolJoinError("invalid_calib_count")
    selected, shortfall = [], []
    for allocation in sorted(plan.allocations, key=lambda item: (item.bucket, item.split)):
        for category, target in ((302, allocation.scratch), (101, allocation.normal)):
            candidates = [row for row in result.rows if not row["held_reasons"]
                          and (row["bucket"], row["split"], row["category_id"])
                          == (allocation.bucket, allocation.split, category)]
            candidates.sort(key=lambda row: (row["group_id"], row["image_key"]))
            selected.extend(candidates[:target])
            if len(candidates) < target:
                shortfall.append({"bucket": allocation.bucket, "split": allocation.split,
                                  "category_id": category, "missing": target - len(candidates)})
    if shortfall:
        raise PoolJoinError("e01_shortfall", shortfall)
    selected.sort(key=lambda row: row["image_key"])
    train = sorted(row["image_key"] for row in selected if row["split"] == "train")
    if len(train) < plan.calib_n:
        raise PoolJoinError("calib_shortfall")
    calib = train[:plan.calib_n]
    return {"rows": selected if purpose == "e01" else [row for row in selected
                                                       if row["image_key"] in set(calib)],
            "calib": calib, "plan": asdict(plan), "synthetic_selection_complete": True,
            "e01_ready": False, "real_export_allowed": False}


def _read_csv(payload: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))


def _synthetic_sources(collection: dict, population: list[dict]) -> None:
    labels = collection.get("synthetic_labels")
    if not isinstance(labels, dict) or not labels:
        raise PoolJoinError("synthetic_source_missing")
    required = {row.get("label_member_sha256") for row in population}
    required.update(row.get("label_sha256") for row in collection["rows"])
    for digest in required:
        raw = labels.get(digest)
        if not isinstance(raw, str) or _sha(raw.encode("utf-8")) != digest:
            raise PoolJoinError("synthetic_source_sha_mismatch")
        document = json.loads(raw)
        if document.get("info", {}).get("description") != SYNTHETIC_DESCRIPTION:
            raise PoolJoinError("synthetic_source_unverified")


def prepare_pool_join(pool_dir, collection_path, manifest_dir, exposure_path, out_dir, *,
                      scheme: str, synthetic: bool = False, plan: SyntheticPlan | None = None,
                      data_paths: DataPaths | None = None, env=None, content_dir=None) -> Path:
    """가드와 합성 출처를 확인하고 새 진단 sidecar를 쓴다. 원본 경로는 열지 않는다."""
    if not synthetic:
        if data_paths is None:
            raise RealDataAccessDenied("실데이터는 승인된 data_paths가 필요하다")
        require_real_access(data_paths, env=env, content_dir=content_dir)
        check_new_output_dir(out_dir, data_paths.work_root)
        raise PoolJoinError("unresolved_contracts", list(UNRESOLVED_CONTRACTS))
    if Path(out_dir).is_symlink():
        raise FileExistsError("출력 심볼릭 링크는 사용할 수 없다")
    paths = [check_read_path(path, env=env, content_dir=content_dir) for path in
             (pool_dir, collection_path, manifest_dir, exposure_path, out_dir)]
    pool_dir, collection_path, manifest_dir, exposure_path, out = paths
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} exists — outputs are never overwritten")
    source_paths = {f"pool/{name}": pool_dir / name for name in POOL_FILES}
    source_paths.update({f"split/{name}": manifest_dir / name
                         for name in (*CONTRACT_FILES, "SHA256SUMS")})
    source_paths.update(collection=collection_path, exposure=exposure_path)
    guarded = {name: check_read_path(path, env=env, content_dir=content_dir)
               for name, path in source_paths.items()}
    files = {name: path.read_bytes() for name, path in guarded.items()}
    listed = {}
    for line in files["split/SHA256SUMS"].decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name not in CONTRACT_FILES or name in listed:
            raise PoolJoinError("invalid_manifest_seal")
        listed[name] = _digest(digest, name)
    if set(listed) != set(CONTRACT_FILES) or any(
        _sha(files[f"split/{name}"]) != digest for name, digest in listed.items()
    ):
        raise PoolJoinError("manifest_sha_mismatch")
    split_report = json.loads(files["split/split_report.json"])
    independence = json.loads(files["split/holdout_independence.json"])
    if split_report.get("status") != "OK" or independence.get("violations") != 0 \
            or independence.get("exposed_in_eval", 0) != 0:
        raise PoolJoinError("manifest_not_approved")
    collection = json.loads(files["collection"])
    population = _read_csv(files["split/images.csv"])
    _synthetic_sources(collection, population)
    sha_to_key = {}
    population_names = {unicodedata.normalize("NFC", row["image_key"]).rsplit("/", 1)[-1]:
                        unicodedata.normalize("NFC", row["image_key"]) for row in population}
    for row in sorted(collection["rows"], key=lambda item: item["raw_path"]):
        basename = unicodedata.normalize("NFC", row["raw_path"]).rsplit("/", 1)[-1]
        if basename in population_names:
            sha_to_key.setdefault(row["image_sha256"], population_names[basename])
    for row in population:
        if row.get("image_sha256"):
            sha_to_key.setdefault(row["image_sha256"], unicodedata.normalize("NFC", row["image_key"]))
    exposure_reader = csv.DictReader(io.StringIO(files["exposure"].decode("utf-8")))
    if not set(exposure_reader.fieldnames or ()) & {"image_key", "image_sha256"}:
        raise PoolJoinError("invalid_exposure_columns")
    for row in exposure_reader:
        key, digest = row.get("image_key", ""), row.get("image_sha256", "")
        if key and key != key.strip():
            raise PoolJoinError("exposure_whitespace_alias")
        if digest:
            _digest(digest, "exposure.image_sha256")
        if key and digest:
            resolved = sha_to_key.get(digest)
            if resolved != unicodedata.normalize("NFC", key):
                raise PoolJoinError("exposure_key_sha_mismatch")
    exposure = resolve_exposure(exposure_path, sha_to_key=sha_to_key)
    if exposure.source["sha256"] != _sha(files["exposure"]):
        raise PoolJoinError("exposure_changed_during_read")
    input_files = {name: _sha(payload) for name, payload in sorted(files.items())}
    digests = {"pool": _sha(_json({name: digest for name, digest in input_files.items()
                                   if name.startswith("pool/")})),
               "collection": input_files["collection"],
               "split_manifest": _sha(_json({name: digest for name, digest in input_files.items()
                                             if name.startswith("split/")})),
               "exposure": input_files["exposure"]}
    result = join_pool_metadata(
        *[[json.loads(line) for line in files[f"pool/{name}"].decode("utf-8").splitlines()]
          for name in POOL_FILES[:2]], collection["rows"], population,
        _read_csv(files["split/assignments.csv"]),
        pool_summary=json.loads(files["pool/pool_summary.json"]),
        split_meta=json.loads(files["split/meta.json"]), exposure=exposure,
        input_sha256=digests, scheme=scheme,
    )
    selected = select_synthetic_e01(result, plan) if plan is not None else None
    result.report["input_files_sha256"] = input_files
    result.report["selection_status"] = ("synthetic_complete" if selected else
                                          "blocked_pending_allocation")
    artifacts = {"pool_join.jsonl": b"".join(_json(row) for row in result.rows),
                 "join_report.json": _json(result.report), "input_sha256.json": _json(input_files)}
    if selected is not None:
        artifacts["synthetic_e01.json"] = _json(selected)
    artifacts["SHA256SUMS"] = "".join(f"{_sha(payload)}  {name}\n" for name, payload in
                                         sorted(artifacts.items())).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    try:
        for name, payload in sorted(artifacts.items()):
            with (out / name).open("xb") as handle:
                handle.write(payload)
    except BaseException:
        shutil.rmtree(out)
        raise
    return out

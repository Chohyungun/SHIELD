"""Build the candidate lists for the image review while keeping evaluation images separate.

``evaluate_scope`` works on records supplied by the caller, with no API calls or
image reads. Its defaults come from the fixed selection and holdout manifests.
Priority rows that share a protected key or group invalidate the manifests. Known
content duplicates are excluded from both suitability review and diagnostic labelling.
``build_scope_dry`` checks the collection in Colab using Drive metadata, manifests
and the engine ZIP central directory. It opens no image members, so the preview
cannot compute SHA-256 for the 647 engine images in the candidate list.
"""
from __future__ import annotations

import io
import unicodedata
import zipfile
from collections import Counter
from pathlib import PurePosixPath

from vlm.ledger import check

# Counts from the fixed selection and holdout manifests.
V11C = {
    "selection_rows": 4071,
    "splits": {"scratch:train": 1478, "scratch:val": 372, "scratch:test": 362,
               "scratch:holdout": 235, "normal:train": 950, "normal:val": 230,
               "normal:test": 232, "normal:holdout": 212},
    "protected": 1041, "protected_scratch": 597, "priority": 1850,
}
API = "https://www.googleapis.com/drive/v3/files"


def norm(value) -> str:
    return unicodedata.normalize("NFC", PurePosixPath(str(value)).name).casefold()


def evaluate_scope(selection, holdout, population, collected, engine, expect=V11C):
    check(len(selection) == expect["selection_rows"]
          and len({norm(r["image_key"]) for r in selection}) == expect["selection_rows"],
          "Selection size/identity differs")
    check(Counter(r["role"] + ":" + r["split"] for r in selection) == Counter(expect["splits"]),
          "Split counts differ")
    check(set(holdout["image_keys"]) == {r["image_key"] for r in selection if r["split"] == "holdout"},
          "Holdout keys differ")
    check(set(holdout["groups"]) == {r["group_id"] for r in selection if r["split"] == "holdout"},
          "Holdout groups differ")
    blocked = [r for r in selection if r["split"] in ("test", "holdout")]
    bkeys = {norm(r["image_key"]) for r in blocked}
    bgroups = {r["group_id"] for r in blocked}
    bsha = {r["image_sha256"] for r in blocked if r.get("image_sha256")}
    bcrc = {r["image_crc32"].lower() for r in blocked if r.get("image_crc32")}
    sha_owner = {r["image_sha256"]: r for r in blocked if r.get("image_sha256")}
    crc_owner = {}
    for r in blocked:
        if r.get("image_crc32"):
            crc_owner.setdefault(r["image_crc32"].lower(), []).append(r)
    check(len(blocked) == expect["protected"]
          and sum(r["role"] == "scratch" for r in blocked) == expect["protected_scratch"],
          "Protected image counts differ")
    pmap = {norm(r["image_key"]): r for r in population}
    check(len(pmap) == len(population), "Population aliases collide")
    source = {}
    for row in list(collected) + list(engine):
        key = norm(row["image_key"])
        meta = pmap.get(key)
        check(meta is not None, "Source candidate missing from population metadata")
        if row.get("source_kind") == "collected":
            check(row["label_sha256"] == meta["label_sha256"], "Collection label differs from population metadata")
        row = dict(row, group_id=meta["group_id"], label_meta=meta)
        if key in source:
            check(source[key].get("image_sha256") == row.get("image_sha256"), "Conflicting duplicate source")
            continue
        source[key] = row
    priority = []
    for item in selection:
        if item["role"] != "scratch" or item["split"] not in ("train", "val"):
            continue
        row = source.get(norm(item["image_key"]))
        check(row is not None, "Priority source is missing")
        check(row["group_id"] == item["group_id"], "Priority group changed")
        check(not item.get("image_sha256") or item["image_sha256"] == row.get("image_sha256"),
              "Priority SHA differs from collection")
        priority.append(dict(row, split=item["split"], bucket=item.get("bucket", ""), stage="priority"))
    pkeys = {norm(r["image_key"]) for r in priority}

    def reason(row):
        if norm(row["image_key"]) in bkeys:
            return "protected_key"
        if row["group_id"] in bgroups:
            return "protected_group"
        if row.get("image_sha256") and row["image_sha256"] in bsha:
            return "protected_sha"
        if row.get("crc32") and row["crc32"].lower() in bcrc:
            return "protected_crc"
        return None

    # Protected data is never relaxed. A priority row that shares an image key or a group with
    # protected data means the fixed manifest itself is inconsistent: stop (fail-closed).
    # A priority row whose *content* (SHA, or CRC32 when the protected SHA is unknown) matches a
    # protected image is a cross-split duplicate photo: it is removed from the paid scope (both
    # suitability and diagnostic labels), recorded, and never loaded or sent.
    kept, content_excluded = [], []
    for row in priority:
        why = reason(row)
        check(why not in ("protected_key", "protected_group"), f"Priority overlaps protected data ({why})")
        if why is None:
            kept.append(row)
            continue
        owners = ([sha_owner[row["image_sha256"]]] if why == "protected_sha"
                  else crc_owner.get(row.get("crc32", "").lower(), []))
        content_excluded.append({
            "image_key": row["image_key"], "split": row["split"], "group_id": row["group_id"],
            "source_kind": row.get("source_kind"), "reason": why, "crc32": row.get("crc32", ""),
            "image_sha256": row.get("image_sha256", ""), "source_bytes": row.get("source_bytes"),
            "date_captured": row.get("label_meta", {}).get("date_captured") or row.get("date_captured"),
            "protected": [{"image_key": o["image_key"], "split": o["split"], "role": o["role"],
                           "group_id": o["group_id"], "image_source": o.get("image_source", ""),
                           "date_captured": o.get("date_captured", "")} for o in owners]})
    check(len(kept) + len(content_excluded) == len(priority), "Priority partition lost rows")
    priority_total = len(priority)
    priority = kept
    secondary, excluded = [], Counter()
    for key, row in sorted(source.items()):
        if key in pkeys:
            continue
        why = reason(row)
        if why:
            excluded[why] += 1
        else:
            secondary.append(dict(row, split="unselected", bucket="", stage="secondary"))
    check(priority_total == expect["priority"], "Priority size differs")
    summary = {"protected_keys": len(blocked), "protected_groups": len(bgroups),
               "priority_total": priority_total, "priority_after_protection": len(priority),
               "priority_content_duplicates_excluded": content_excluded,
               "priority_before_ledger_dedup": len(priority),
               "secondary_before_ledger_dedup": len(secondary), "excluded": dict(excluded),
               "priority_by_split": dict(Counter(r["split"] for r in priority)),
               "priority_by_source": dict(Counter(r["source_kind"] for r in priority)),
               "secondary_by_class": dict(Counter(r.get("defect_class", "") for r in secondary))}
    return priority, secondary, summary, bsha


class ExactRange(io.RawIOBase):
    """Range reader without prefetch. Pass a read-only session."""

    def __init__(self, session, metadata, max_read=33 * 1024**2):
        self.session, self.meta, self.max_read = session, metadata, max_read
        self.size, self.pos = int(metadata["size"]), 0
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        target = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        check(0 <= target <= self.size, "ZIP seek outside source")
        self.pos = target
        return target

    def read(self, count=-1):
        count = self.size - self.pos if count is None or count < 0 else min(count, self.size - self.pos)
        check(0 <= count <= self.max_read, "Unbounded source ZIP read")
        if not count:
            return b""
        start, end = self.pos, self.pos + count - 1
        with self.session.get(API + "/" + self.meta["id"], params={"alt": "media"},
                              headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                              timeout=(20, 60), stream=True, allow_redirects=False) as response:
            check(response.status_code == 206
                  and response.headers.get("Content-Range") == f"bytes {start}-{end}/{self.size}",
                  "Source ZIP range identity differs")
            body = response.raw.read(count + 1)
        check(len(body) == count, "Source ZIP range size differs")
        self.pos += count
        self.bytes_read += count
        return body


def build_scope_dry(*, read_session, runtime, modules, selection, holdout, population, params,
                    return_context=False):
    """Combine the archived scratch pool, later collections and engine ZIP metadata."""
    # The pinned old607_launcher restores the archived 607-image scratch pool:
    # 156 initial images and two indexed collections of 235 and 216 images.
    old, inv, cfi = modules["old607_launcher"], modules["prepare_visual_inventory"], runtime["cfi"]
    drive = cfi.HttpDrive(read_session)
    oldplan = __import__("json").loads(old._control(read_session, drive, old.OLD_PLAN))
    v1 = old._checkpoint(old._control(read_session, drive, old.V1), "scratch-indexed-collection-v1", 18, 156, 235)
    v2 = old._checkpoint(old._control(read_session, drive, old.V2), "scratch-indexed-collection-v2", 14, 391, 216)
    check(v2["fork_predecessor_sha256"] == old.V1[2], "Old pool predecessor differs")
    canonical = {r["image_sha256"]: r for r in oldplan["legacy"]["selected"] + oldplan["selected"]}
    check(len(canonical) == 156, "Initial source identity count differs")
    oldrows = []
    for part in old.INITIAL:
        before = drive.metadata(part["file_id"])
        check(int(before["size"]) == part["bytes"], "Initial source size differs")
        manifest, _status = cfi.read_part_meta(drive, before)
        old._canonical_initial(manifest, canonical, part)
        check(drive.metadata(part["file_id"]) == before, "Initial source changed during manifest read")
        oldrows.extend(inv._row(row, part) for row in manifest)
    for part in v1["new_parts"] + v2["new_parts"]:
        check(part["status"] == "created_and_readback_sha256_verified", "Old receipt incomplete")
        oldrows.extend(inv._row(row, part) for row in part["records"])
    check(len(oldrows) == 607, "Old pool size differs")
    # The fixed provenance label identifies the earlier checkpoint for 20 candidate ZIP parts.
    # The loader checks the checkpoint's size and SHA-256 before reading the receipts.
    a = inv.build_visual_inventory(
        drive, backend=cfi, folder_id=old.FOLDER,
        verified_receipt_loader=inv.a_checkpoint_receipt_loader(
            params["a_checkpoint_id"], expected_sha256=params["a_checkpoint_sha256"],
            expected_bytes=params["a_checkpoint_bytes"], pin_provenance="072d-pinned-prior-checkpoint",
            expected_parts=20),
        expected_parts=20, part_name_prefix="raw-candidates-a-", review_only_deduplicate=True)
    fl = runtime["visual_flaking_inventory"]
    check(a["duplicate_audit"]["original_row_count"] + 607 + fl["checkpoint_saved"] == 7184,
          "Collected 7184-pair pool differs")
    collected = [dict(r, image_key=PurePosixPath(r["member"]).name,
                      defect_class="flaking" if str(r.get("class_id", "302")) == "303" else "scratch",
                      source_kind="collected") for r in oldrows + a["rows"] + fl["rows"]]
    engine_meta = [r for r in population if r["label_archive"] == "VL_도막 손상_스크래치.zip"]
    check(len(engine_meta) == 2047, "Engine pool count differs")
    info = _meta(read_session, params["engine_zip_id"])
    check(int(info["size"]) == params["engine_zip_bytes"], "Engine ZIP size differs")
    reader = ExactRange(read_session, info)
    entries = zipfile.ZipFile(reader).infolist()
    check(len(entries) == 2047 and len({norm(e.filename) for e in entries}) == 2047,
          "Engine ZIP member list differs")
    members = {norm(e.filename): e for e in entries}
    engine = []
    for r in engine_meta:
        e = members.get(norm(r["image_key"]))
        check(e is not None and not e.is_dir() and not e.flag_bits & 1
              and ".." not in PurePosixPath(e.filename).parts and e.filename.count("/") <= 1,
              "Unsafe or missing engine member")
        engine.append(dict(r, source_kind="engine", defect_class="scratch", image_sha256="",
                           member=e.filename, crc32=f"{e.CRC:08x}", source_bytes=e.file_size))
    priority, secondary, summary, bsha = evaluate_scope(selection, holdout, population, collected, engine)
    for item in summary["priority_content_duplicates_excluded"]:
        for owner in item["protected"]:
            member = members.get(norm(owner["image_key"]))  # central directory only, never opened
            owner["source_bytes"] = member.file_size if member is not None else None
            owner["crc32"] = f"{member.CRC:08x}" if member is not None else None
    summary["engine_central_directory_bytes_read"] = reader.bytes_read
    summary["image_members_opened"] = 0
    if return_context:
        return priority, secondary, summary, {"blocked_sha": bsha, "engine_info": info, "engine_reader": reader,
                                              "engine_members": members}
    return priority, secondary, summary


def _meta(session, identifier):
    import json
    with session.get(API + "/" + identifier, params={
            "fields": "id,name,size,version,md5Checksum", "supportsAllDrives": "true"},
            timeout=(20, 60), stream=True, allow_redirects=False) as response:
        check(response.status_code == 200, "Engine metadata read failed")
        return json.loads(response.content)


def ledger_dedup_summary(priority, secondary, prior_reserved: set) -> dict:
    """How many rows are already reserved historically (rows without SHA are unknown until hashed)."""
    def count(rows):
        known = [r for r in rows if r.get("image_sha256")]
        return {"rows": len(rows), "sha_known": len(known),
                "already_reserved": sum(r["image_sha256"] in prior_reserved for r in known),
                "sha_unknown": len(rows) - len(known)}
    return {"priority": count(priority), "secondary": count(secondary)}

"""E01 서브셋 조립(Colab, 또는 승인된 Mac — 입력 접근 승인) — data.e01_subset 의 선택 목록 → 데이터 서브셋 형식 → 학습 어댑터 형식 ZIP.

흐름: 선택 폴더 SHA256SUMS 검증 → (v1) Collector 초기 part manifest 로 c156 후보 풀기(같은 묶음 상한 · 순위)
→ 이미지 멤버 읽기(스크래치 = 선별본 part ZIP, sha256 대조 / 정상 · 원천 스크래치 = 원천 ZIP, CRC 대조)
→ 프레임(D19, 1103a-5): 라벨 프레임 = EXIF 적용 프레임(결함 · 정상 모두). EXIF 적용 뒤 크기 ≠ 라벨 크기만 A10 으로
제외하고, 바이트 · 상자는 바꾸지 않는다(로더가 EXIF 를 적용해 읽는다). frame_note = ok | exif_applied:<태그>
→ (선택) 칸별 정상 비율 상한 트림: 보호 목록(v1) 밖 정상을 시드 순위 뒤에서 뺀다 → 라벨 멤버 sha256 대조 → 데이터 서브셋
(tar shard · 표 · COMPLETE) → data.b_adapter.adapt_for_b → 한 개의 ZIP(STORED) + .sha256 을 새 파일로.

이미지 바이트는 VM(staging)에만 있다. Mac(runtime=mac, 사용자 결정 D16)에서는 Drive 마운트의 image_root
아래만 읽고, staging · 학습 폴더 · ZIP 은 모두 ~/nova508_data/subsets/ 아래에 두며 용량 상한(nova_data_cap)을
먼저 확인한다. 디스크 정점을 줄이려고 중간 서브셋은 학습 폴더를 만든 뒤 지우고(같은 디스크면 하드링크),
ZIP 은 staging 에서 출력 이름으로 링크한다. 출력 ZIP 은 기존 파일이면 거부한다. 골든 프레임 = EXIF 회전 표지가 있는
상자 이미지 가운데 train split 의 첫 image_key(모바일 전달용, 평가 자산이 아닌 것 — D19 뒤에는 포함된 이미지).
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
import shutil
import tarfile
import tempfile
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from data.b_adapter import adapt_for_b
from data.build_subset import SUBSET_COLUMNS, _tar_size, _tarinfo, _write_csv, task_view
from data.class_map import CLASS_MAP_PATH, load_class_map
from data.e01_subset import nkey, rank
from data.paths import (
    NOVA_DATA_ROOT,
    DataPaths,
    RealDataAccessDenied,
    check_mac_read_path,
    dir_size,
    nova_data_cap,
    require_real_access,
)
from data.zipio import list_members, read_member

ASSEMBLER_VERSION = "a-assemble-e01-v4"  # v4: D19 EXIF 적용 프레임 = 라벨 프레임 · 정상 비율 트림
# (이전) v3  # v2: A10 은 상자 있는 이미지에만(1102e) · frame_note 열
# v3: collect_source "source:" 스크래치 행은 원천 폴더에서 crc32 대조로 읽는다(1103a-3, 구현 규약)
SOURCE_PREFIX = "source:"
EXIF_SWAP = {5, 6, 7, 8}  # 90° 계열 — 적용 뒤 가로세로가 바뀐다
SHARD_MAX_BYTES = 512 * 1024**2
E01_COLUMNS = [*SUBSET_COLUMNS, "frame_note"]


class AssembleError(RuntimeError):
    pass


def _under(path, root) -> bool:
    return Path(root).expanduser().resolve() in Path(path).expanduser().resolve().parents


def _drive_subsets(path) -> bool:
    """Drive 의 nova508_work/subsets/ 아래(데이터셋 폴더 밖) — Mac 조립 ZIP 을 Colab E01 용으로 바로 쓰는 곳."""
    parts = Path(path).expanduser().resolve().parts
    return (any(a == "nova508_work" and b == "subsets" for a, b in itertools.pairwise(parts))
            and not any("194.선박 도장" in unicodedata.normalize("NFC", x) for x in parts))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_selection(sel: Path) -> dict:
    sums = (sel / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in sums:
        digest, name = line.split("  ", 1)
        if _sha((sel / name).read_bytes()) != digest:
            raise AssembleError(f"selection file {name} sha256 differs")
    meta = json.loads((sel / "meta.json").read_text(encoding="utf-8"))
    if meta["checks"]:
        raise AssembleError(f"selection has failed checks: {meta['checks'][:3]}")
    return meta


def _boxes(sel: Path) -> dict:
    out = defaultdict(list)
    for line in (sel / "annotations.jsonl").read_text(encoding="utf-8").splitlines():
        a = json.loads(line)
        out[a["image_key"]].append(a["bbox_xywh"])
    return out


TRIM_SPLITS = ("train", "val")  # 1103a-6: ρ 는 학습 균형 규칙 — 공통 보류 · 사일로 test 는 정상을 빼지 않는다


def trim_normals(kept: dict, ratio: float, protect: set, seed: int,
                 splits: tuple = TRIM_SPLITS) -> dict:
    """splits 칸의 정상 비율 > ratio 이면 보호 목록(v1 행) 밖 정상을 sha256(seed|image_key) 순위 뒤에서부터 뺀다."""
    cells = defaultdict(lambda: {"scratch": [], "normal": []})
    for k, (r, _) in kept.items():
        cells[(r["bucket"], r["split"])][r["role"]].append(k)
    removed, short = [], {}
    for c, v in sorted(cells.items()):
        if c[1] not in splits:
            continue
        n_s, n_n = len(v["scratch"]), len(v["normal"])
        allowed = int(ratio * n_s / (1 - ratio) + 1e-9)
        if n_n <= allowed:
            continue
        cand = sorted((k for k in v["normal"] if nkey(k) not in protect),
                      key=lambda k: rank(seed, k), reverse=True)
        drop = cand[: n_n - allowed]
        if len(drop) < n_n - allowed:
            short[f"{c[0]}/{c[1]}"] = n_n - allowed - len(drop)
        for k in drop:
            r, _ = kept.pop(k)
            removed.append({"image_key": k, "image_sha256": r["image_sha256"],
                            "cell": f"{c[0]}/{c[1]}", "part": r["part"]})
    removed.sort(key=lambda x: x["image_key"])
    return {"ratio": ratio, "splits": list(splits), "removed": removed, "removed_count": len(removed),
            "removed_sha256": _sha(json.dumps(removed, ensure_ascii=False, sort_keys=True).encode()),
            "shortfall": short}


def resolve_c156(sel: Path, rows: list[dict], parts_dir: Path, *, seed: int, cap: int) -> tuple:
    """원장에 없는 Collector part(raw-candidates-<32hex>.zip)의 manifest 로 후보를 풀어 묶음 상한 안에서 더한다."""
    cands = {nkey(r["image_key"]): r for r in _read_rows(sel / "c156_candidates.csv")}
    boxes = {}
    for line in (sel / "c156_candidates_boxes.jsonl").read_text(encoding="utf-8").splitlines():
        b = json.loads(line)
        boxes[b["image_key"]] = b["boxes"]
    used_parts = {r["image_source"] for r in rows}
    shas = {r["image_sha256"] for r in rows if r["image_sha256"]}
    per_group = Counter(r["group_id"] for r in rows if r["role"] == "scratch")
    found, reasons = [], Counter()
    for part in sorted(parts_dir.glob("raw-candidates-*.zip")):
        stem = part.stem.removeprefix("raw-candidates-")
        if part.name in used_parts or len(stem) != 32 or not all(c in "0123456789abcdef" for c in stem):
            continue
        with zipfile.ZipFile(part) as zf:
            manifest = [json.loads(x) for x in zf.read("manifest.jsonl").decode().splitlines()]
        for m in manifest:
            c = cands.get(nkey(m["image_name_candidate"]))
            if c is None:
                reasons["not_e01_candidate"] += 1
                continue
            found.append((c, m, part.name))
    added = []
    for c, m, part in sorted(found, key=lambda x: rank(seed, x[0]["image_key"])):
        if not c["bucket"]:
            reasons["group_unassigned"] += 1
        elif m["image_sha256"] in shas:
            reasons["same_bytes"] += 1
        elif per_group[c["group_id"]] >= cap:
            reasons["group_cap"] += 1
        else:
            per_group[c["group_id"]] += 1
            shas.add(m["image_sha256"])
            added.append({**c, "image_source": part, "image_member": m["raw_path"],
                          "image_sha256": m["image_sha256"], "collect_source": "collector-initial",
                          "group_rank": f"c156-{per_group[c['group_id']] - 1}"})
    return added, {r["image_key"]: boxes[r["image_key"]] for r in added}, dict(reasons)


def assemble(selection_dir, *, parts_dir, label_dirs, normal_dir, out_zip, data_paths=None,
             synthetic=False, resolve_collector_initial=False, seed=20261024, group_cap=60,
             staging_root=None, code_commit="unknown", env=None, content_dir=None, b_out=None,
             data_root=None, source_dir=None, normal_ratio_cap=None, protect_keys=None) -> dict:
    """b_out: 학습 형식 폴더(실데이터 기본 = work_root/subsets/<ZIP 이름>). staging 안이면 끝에 함께 지워진다."""
    sel, parts_dir, normal_dir = Path(selection_dir), Path(parts_dir), Path(normal_dir)
    source_dir = Path(source_dir) if source_dir is not None else normal_dir
    out_zip = Path(out_zip)
    if out_zip.exists() or Path(f"{out_zip}.sha256").exists():
        raise FileExistsError(f"{out_zip} exists — subsets are never overwritten")
    mac = isinstance(data_paths, DataPaths) and not synthetic and data_paths.runtime == "mac"
    if mac:
        require_real_access(data_paths, env=env, content_dir=content_dir)
        root = Path(data_root if data_root is not None else NOVA_DATA_ROOT).expanduser().resolve()
        for d in (parts_dir, normal_dir, source_dir, *label_dirs):
            check_mac_read_path(d, data_paths)
        for d in (staging_root, b_out):
            if d is None or (root / "subsets") not in Path(d).expanduser().resolve().parents:
                raise RealDataAccessDenied(f"mac outputs must be under {root}/subsets: {d}")
        if not (_under(out_zip, root / "subsets") or _drive_subsets(out_zip)):
            raise RealDataAccessDenied(f"mac zip must be under {root}/subsets or nova508_work/subsets")
        if dir_size(root) >= nova_data_cap():
            raise RealDataAccessDenied(f"{root} already at or over the {nova_data_cap()} byte cap")
    meta_sel = verify_selection(sel)
    rows = _read_rows(sel / "selection.csv")
    boxes = _boxes(sel)
    c156_report = None
    if resolve_collector_initial:
        added, add_boxes, reasons = resolve_c156(sel, rows, parts_dir, seed=seed, cap=group_cap)
        rows += added
        boxes.update(add_boxes)
        c156_report = {"added": len(added), "skipped": reasons}
    labels = {}
    for d in label_dirs:
        for p in Path(d).glob("*.zip"):
            labels[unicodedata.normalize("NFC", p.name)] = p
    staging = Path(staging_root) if staging_root else Path(tempfile.mkdtemp(prefix="nova508-e01-"))
    try:
        return _assemble(sel, meta_sel, rows, boxes, parts_dir, normal_dir, labels, staging,
                         out_zip, data_paths, synthetic, code_commit, c156_report, env, content_dir,
                         b_out, root if mac else None, source_dir, normal_ratio_cap,
                         {nkey(k) for k in (protect_keys or ())}, seed)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _assemble(sel, meta_sel, rows, boxes, parts_dir, normal_dir, labels, staging, out_zip,
              data_paths, synthetic, code_commit, c156_report, env, content_dir, b_out=None,
              cap_root=None, source_dir=None, normal_ratio_cap=None, protect=None,
              seed=20261024) -> dict:
    cmap = load_class_map()
    det302 = cmap.by_id[302].det_index
    a_dir = staging / "a_subset"
    a_dir.mkdir(parents=True)
    # 라벨
    label_bytes = {}
    by_archive = defaultdict(list)
    for r in rows:
        by_archive[r["label_archive"]].append(r)
    for arc, rs in sorted(by_archive.items()):
        if arc not in labels:
            raise AssembleError(f"label archive missing: {arc}")
        with zipfile.ZipFile(labels[arc]) as zf:
            entries = {e.name: e for e in list_members(zf)}
            for r in rs:
                data, digest = read_member(zf, entries[r["label_member"]])
                if digest != r["label_member_sha256"]:
                    raise AssembleError(f"label {arc}::{r['label_member']} sha256 differs")
                label_bytes[(arc, r["label_member"])] = data
    # 이미지
    kept, excluded, golden = {}, {}, []
    by_source = defaultdict(list)
    for r in rows:
        kind = ("source" if r["role"] == "scratch" and r.get("collect_source", "").startswith(SOURCE_PREFIX)
                else r["role"])
        by_source[(kind, r["image_source"])].append(r)
    for (kind, src), rs in sorted(by_source.items()):
        base = {"scratch": parts_dir, "normal": normal_dir,
                "source": source_dir if source_dir is not None else normal_dir}[kind]
        path = base / src
        with zipfile.ZipFile(path) as zf:
            names = {unicodedata.normalize("NFC", n): n for n in zf.namelist()}
            for r in sorted(rs, key=lambda r: r["image_key"]):
                member = names.get(unicodedata.normalize("NFC", r["image_member"]))
                if member is None:
                    raise AssembleError(f"{src}: member {r['image_member']} missing")
                data = zf.read(member)  # zipfile 이 CRC 를 확인한다
                digest = _sha(data)
                if r["image_sha256"] and digest != r["image_sha256"]:
                    raise AssembleError(f"{src}::{member} sha256 differs from selection")
                if kind != "scratch" and f"{zlib.crc32(data):08x}" != r["image_crc32"]:
                    raise AssembleError(f"{src}::{member} crc32 differs from listing")
                with Image.open(io.BytesIO(data)) as im:
                    size, orient = im.size, im.getexif().get(0x0112)
                # D19(1103a-5): 라벨 프레임 = EXIF 적용 프레임(결함 · 정상 모두). 바이트 · 상자는 그대로 두고
                # EXIF 적용 뒤 크기 ≠ 라벨 크기만 제외한다.
                applied = (size[1], size[0]) if orient in EXIF_SWAP else size
                if applied != (int(r["width"]), int(r["height"])):
                    excluded[r["image_key"]] = "A10.size_mismatch_exif_applied"
                    continue
                note = f"exif_applied:{orient}" if orient not in (None, 1) else "ok"
                if orient not in (None, 1) and boxes.get(r["image_key"]) and r["split"] == "train":
                    golden.append({"image_key": r["image_key"], "image_sha256": digest,
                                   "exif_orientation": orient, "width": size[0],
                                   "height": size[1], "role": r["role"]})
                kept[r["image_key"]] = ({**r, "image_sha256": digest, "exif_orientation": orient or "",
                                         "frame_note": note, "width_actual": size[0],
                                         "height_actual": size[1]}, data)
    normal_trim = None
    if normal_ratio_cap is not None:
        normal_trim = trim_normals(kept, normal_ratio_cap, protect or set(), seed)
    if cap_root is not None:  # Mac: 데이터 서브셋 + 학습 폴더(링크) + ZIP ≈ 이미지 바이트의 2 배가 정점
        need = (2 if _under(out_zip, cap_root) else 1) * sum(len(d) for _, d in kept.values())
        if dir_size(cap_root) + need > nova_data_cap():
            raise RealDataAccessDenied(f"{cap_root} + {need} bytes would exceed the {nova_data_cap()} cap")
    order = sorted(kept.values(), key=lambda x: (x[0]["split"], x[0]["image_key"]))
    shards, tf, shard_bytes, sub_rows = [], None, 0, []
    for r, data in order:
        if tf is None or (shard_bytes and shard_bytes + _tar_size(len(data)) > SHARD_MAX_BYTES):
            if tf is not None:
                tf.close()
            shards.append(f"images-{len(shards):04d}.tar")
            tf = tarfile.open(a_dir / shards[-1], "w", format=tarfile.PAX_FORMAT)  # noqa: SIM115
            shard_bytes = 0
        member = f"images/{r['image_key']}"
        tf.addfile(_tarinfo(member, len(data)), io.BytesIO(data))
        shard_bytes += _tar_size(len(data))
        sub_rows.append({**r, "tar_shard": shards[-1], "tar_member": member})
    if tf is not None:
        tf.close()
    with tarfile.open(a_dir / "labels-0000.tar", "w", format=tarfile.PAX_FORMAT) as ltf:
        for (arc, member), data in sorted(label_bytes.items()):
            if not any(r["label_archive"] == arc and r["label_member"] == member
                       for r, _ in kept.values()):
                continue
            ltf.addfile(_tarinfo(f"labels/{arc}/{member.lstrip('/')}", len(data)), io.BytesIO(data))
    ann = []
    for r in sorted(sub_rows, key=lambda r: r["image_key"]):
        bx = [[det302, *b] for b in boxes.get(r["image_key"], [])] if r["role"] == "scratch" else []
        if (r["role"] == "scratch") != bool(bx):
            raise AssembleError(f"{r['image_key']}: boxes do not match role")
        ann.append(json.dumps({"image_key": r["image_key"], "split": r["split"],
                               "bucket": r["bucket"], "width": int(r["width"]),
                               "height": int(r["height"]),
                               "aihub_ids": [302] if bx else [101], "boxes": bx},
                              ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    (a_dir / "annotations.jsonl").write_text("".join(x + "\n" for x in ann), encoding="utf-8")
    table_rows = []
    for r in sorted(sub_rows, key=lambda r: r["image_key"]):
        v = {c: "" for c in E01_COLUMNS}
        v.update({"image_key": r["image_key"], "official_split": r["official_split"],
                  "label_archive": r["label_archive"], "label_member": r["label_member"],
                  "label_member_sha256": r["label_member_sha256"], "image_archive": r["image_source"],
                  "image_member": r["image_member"], "image_sha256": r["image_sha256"],
                  "width": r["width"], "height": r["height"], "width_actual": r["width_actual"],
                  "height_actual": r["height_actual"], "frame_note": r["frame_note"], "exif_orientation": r["exif_orientation"],
                  "category_ids": r["category_ids"], "part": r["part"],
                  "date_captured": r["date_captured"], "group_id": r["group_id"],
                  "group_rule_version": meta_sel["report"]["rule_version"], "task_det": 1,
                  "task_cls": 1, "quarantine": "", "capture_source": "aihub71447",
                  "scheme": r["scheme"], "bucket": r["bucket"], "split": r["split"],
                  "tar_shard": r["tar_shard"], "tar_member": r["tar_member"]})
        table_rows.append([v[c] for c in E01_COLUMNS])
    _write_csv(a_dir / "subset_images.csv", E01_COLUMNS, table_rows)
    shutil.copyfile(CLASS_MAP_PATH, a_dir / "class_map_v0.yaml")
    (a_dir / "task_classes.yaml").write_text(yaml.safe_dump(task_view(cmap, [302]),
                                                          allow_unicode=True, sort_keys=True),
                                             encoding="utf-8")
    counts = Counter(f"{r['role']}:{r['bucket']}/{r['split']}" for r in sub_rows)
    frame_notes = Counter(f"{r['role']}:{r['frame_note']}" for r in sub_rows)
    golden = sorted(golden, key=lambda g: g["image_key"])[:1]
    meta = {"subset_version": f"{meta_sel['variant']}-{ASSEMBLER_VERSION}",
            "selection_variant": meta_sel["variant"],
            "selection_sha256sums": _sha((sel / "SHA256SUMS").read_bytes()),
            "class_map_version": cmap.version, "class_map_digest": cmap.digest(),
            "task_classes": [302], "counts": dict(sorted(counts.items())),
            "excluded": dict(sorted(excluded.items())),
            "excluded_counts": dict(sorted(Counter(excluded.values()).items())),
            "collector_initial": c156_report, "golden_frame": golden[0] if golden else None,
            "frame_rule": "D19: label frame = EXIF-applied frame; exclude iff EXIF-applied size != label size; bytes and boxes unchanged",
            "normal_trim": normal_trim,
            "frame_notes": dict(sorted(frame_notes.items())),
            "statement": meta_sel["report"]["config"]["statement"]}
    (a_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1)
                                     + "\n", encoding="utf-8")
    sums = "".join(f"{_sha((a_dir / n).read_bytes())}  {n}\n"
                   for n in sorted(p.name for p in a_dir.iterdir()))
    (a_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")
    (a_dir / "COMPLETE").write_text(_sha(sums.encode()) + "\n")
    # 학습 어댑터: 실데이터는 VM work_root/subsets 아래 새 폴더(data_paths), 합성은 staging
    if synthetic:
        b_dir = adapt_for_b(a_dir, staging / "b" / out_zip.stem, synthetic=True, env=env,
                            content_dir=content_dir)
    else:
        if not isinstance(data_paths, DataPaths):
            raise AssembleError("real assembly needs approved data_paths")
        b_dir = adapt_for_b(a_dir, Path(b_out) if b_out is not None
                            else Path(data_paths.work_root) / "subsets" / out_zip.stem,
                            data_paths=data_paths, env=env, content_dir=content_dir)
    shutil.rmtree(a_dir)
    tmp_zip = staging / out_zip.name
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as zf:
        for p in sorted(b_dir.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo(f"{out_zip.stem}/{p.relative_to(b_dir).as_posix()}",
                                       (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                with open(p, "rb") as fh:
                    zf.writestr(info, fh.read())
    digest = hashlib.sha256()
    with open(tmp_zip, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    try:  # 같은 디스크면 링크(새 이름만 — 있으면 FileExistsError), 아니면 복사
        os.link(tmp_zip, out_zip)
    except OSError as exc:
        if isinstance(exc, FileExistsError):
            raise
        with open(tmp_zip, "rb") as src, open(out_zip, "xb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    tmp_zip.unlink()
    check = hashlib.sha256()
    with open(out_zip, "rb") as fh:
        while chunk := fh.read(1 << 20):
            check.update(chunk)
    if check.hexdigest() != digest.hexdigest():
        raise AssembleError("output zip readback sha256 differs")
    with open(f"{out_zip}.sha256", "x", encoding="utf-8") as fh:
        fh.write(f"{digest.hexdigest()}  {out_zip.name}\n")
    return {"zip": str(out_zip), "sha256": digest.hexdigest(), "bytes": out_zip.stat().st_size,
            "b_complete": (b_dir / "COMPLETE").read_text().strip(), "counts": meta["counts"],
            "excluded_counts": meta["excluded_counts"], "frame_notes": meta["frame_notes"],
            "collector_initial": c156_report, "normal_trim": normal_trim,
            "golden_frame": meta["golden_frame"], "code_commit": code_commit}


def main(argv=None) -> int:
    """Mac 조립(입력 접근 승인): 승인은 미추적 configs/local/data.yaml 의 runtime=mac 항목에서만 읽는다."""
    import argparse
    import sys
    import time

    from data.paths import LOCAL_LABEL_APPROVAL, load_data_paths

    ap = argparse.ArgumentParser(description="E01 서브셋 조립(Mac, runtime=mac 승인 필요)")
    ap.add_argument("--selection", required=True, type=Path, help="선택 variant 폴더(SHA256SUMS 포함)")
    ap.add_argument("--selection-sha256sums", required=True, help="그 SHA256SUMS 파일의 sha256(핀)")
    ap.add_argument("--parts-dir", required=True, type=Path)
    ap.add_argument("--normal-dir", required=True, type=Path)
    ap.add_argument("--source-dir", type=Path, help="원천 ZIP 폴더(collect_source 'source:' 스크래치 행, 기본 = --normal-dir)")
    ap.add_argument("--label-dir", required=True, action="append", type=Path)
    ap.add_argument("--out-zip", required=True, type=Path)
    ap.add_argument("--b-out", required=True, type=Path)
    ap.add_argument("--staging", required=True, type=Path)
    ap.add_argument("--resolve-collector-initial", action="store_true")
    ap.add_argument("--normal-ratio-cap", type=float, help="칸별 정상 비율 상한(넘으면 보호 밖 정상을 시드 순위 뒤에서 뺀다)")
    ap.add_argument("--protect-selection", type=Path, help="트림에서 보호할 행의 selection.csv(v1)")
    ap.add_argument("--code-commit", required=True)
    args = ap.parse_args(argv)
    paths = load_data_paths(LOCAL_LABEL_APPROVAL)
    if paths is None or paths.runtime != "mac":
        print("거부: configs/local/data.yaml 에 runtime: mac 승인이 없다", file=sys.stderr)
        return 2
    got = _sha((args.selection / "SHA256SUMS").read_bytes())
    if got != args.selection_sha256sums:
        print(f"거부: 선택 목록 핀 불일치 {got}", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    try:
        res = assemble(args.selection, parts_dir=args.parts_dir, label_dirs=args.label_dir,
                       normal_dir=args.normal_dir, out_zip=args.out_zip, data_paths=paths,
                       source_dir=args.source_dir, normal_ratio_cap=args.normal_ratio_cap,
                       protect_keys=[r["image_key"] for r in _read_rows(args.protect_selection)]
                       if args.protect_selection else None,
                       resolve_collector_initial=args.resolve_collector_initial,
                       staging_root=args.staging, b_out=args.b_out, code_commit=args.code_commit)
    except (RealDataAccessDenied, FileExistsError, AssembleError) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    res["b_dir"] = str(args.b_out)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

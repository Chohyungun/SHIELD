"""Colab 서브셋 생성. 로컬 시험은 합성 ZIP을 쓴다.

흐름: manifest 검증 → 서브셋 선정(data.subset) → 라벨 멤버(sha256 = manifest 값 확인) · 원천 멤버를
ZIP 에서 스트림 읽기(전체 해제 없음) → staging 에 결정적 tar shard + 표 → 검증 → 새 출력 폴더로 복사
→ 복사본 재검증 → COMPLETE. 실패하면 출력 폴더를 만들지 않는다.

읽기 방식: mount(마운트 위 ZipFile 직접) · copy_then_read(ZIP 을 staging 으로 순차 복사 뒤 읽고 지움)
· auto(가장 작은 ZIP 의 처리량을 재고 기준 아래면 copy_then_read). 어느 방식이든 계약 산출물 바이트는
같다. 시각 · 코드 커밋 · 처리량 · 읽기 방식은 provenance.json 에만 둔다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image

from data.audit import AuditConfig, check_polygon_annotation, list_image_keys, load_audit_config
from data.class_map import CLASS_MAP_PATH, load_class_map
from data.manifest import IMAGE_COLUMNS
from data.paths import (
    DataPaths,
    check_linux_work_path,
    check_new_output_dir,
    check_read_path,
    load_data_paths,
    require_real_access,
    source_roots,
)
from data.schema import parse_label_doc
from data.subset import SubsetConfig, select_subset, task_classes
from data.zipio import MemberReadError, iter_member_chunks, list_members, read_member

SUBSET_COLUMNS = IMAGE_COLUMNS + ["scheme", "bucket", "split", "tar_shard", "tar_member"]
TAR_BLOCK = 512


class SubsetBuildError(RuntimeError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = size, 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _tar_size(size: int) -> int:
    return TAR_BLOCK + (size + TAR_BLOCK - 1) // TAR_BLOCK * TAR_BLOCK


def measure_archive_throughput(path: str | Path, max_bytes: int = 64 * 1024**2) -> dict:
    """ZIP 멤버를 순서대로 읽어 바이트/초 · 첫 바이트 지연을 잰다(최대 max_bytes)."""
    t0 = time.perf_counter()
    first = None
    n_bytes = n_members = 0
    with zipfile.ZipFile(path) as zf:
        for entry in list_members(zf):
            if entry.is_dir:
                continue
            for chunk in iter_member_chunks(zf, entry):
                if first is None:
                    first = time.perf_counter() - t0
                n_bytes += len(chunk)
            n_members += 1
            if n_bytes >= max_bytes:
                break
    secs = time.perf_counter() - t0
    return {"bytes": n_bytes, "members": n_members, "seconds": round(secs, 6),
            "first_byte_s": round(first or 0.0, 6),
            "mib_per_s": round(n_bytes / max(secs, 1e-9) / 1024**2, 3)}


class _ArchiveOpener:
    """read_mode 에 따라 ZIP 을 직접 또는 staging 사본으로 연다."""

    def __init__(self, mode: str, staging: Path):
        self.mode, self.staging, self.copies = mode, staging, []

    def open(self, path: Path) -> tuple[zipfile.ZipFile, Path | None]:
        if self.mode == "mount":
            return zipfile.ZipFile(path), None
        copy = self.staging / "_archives" / path.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with open(path, "rb") as src, open(copy, "wb") as dst:
            while chunk := src.read(1 << 20):
                h.update(chunk)
                dst.write(chunk)
        self.copies.append({"archive": path.name, "sha256": h.hexdigest(),
                            "bytes": copy.stat().st_size})
        return zipfile.ZipFile(copy), copy


def _boxes(doc, image_key, cmap, cfg: AuditConfig):
    img = next(i for i in doc.images if i.image_key == image_key)
    boxes, aihub = [], set()
    for a in doc.annotations:
        if a.image_key != image_key or a.category_id is None:
            continue
        info = cmap.by_id.get(a.category_id)
        if info is None:
            continue
        aihub.add(a.category_id)
        if info.role != "detection":
            continue
        _, box, _ = check_polygon_annotation(a, img.width, img.height, cfg)
        if box is not None:
            boxes.append((info.det_index, *(round(v, 4) for v in box)))
    return sorted(boxes), sorted(aihub), img


def build_subset(manifest_dir, label_root, image_root, out_dir, cfg: SubsetConfig, *,
                 data_paths: DataPaths | None = None, env=None, content_dir=None,
                 staging_root=None, read_mode: str = "mount", min_mount_mib_per_s: float = 20.0,
                 audit_config: AuditConfig | None = None, now: datetime | None = None,
                 code_commit: str | None = None, archive_paths=None) -> Path:
    t_start = time.perf_counter()
    if data_paths is not None and data_paths.mode == "real":
        require_real_access(data_paths, env=env, content_dir=content_dir)
        out = check_new_output_dir(out_dir, data_paths.work_root)
    else:
        out = Path(out_dir).expanduser().resolve()
    manifest_dir = check_read_path(manifest_dir, env=env, content_dir=content_dir)
    label_root, image_root = source_roots(label_root, image_root, data_paths,
                                          env=env, content_dir=content_dir)
    local_linux = data_paths is not None and data_paths.mode == "real" and data_paths.runtime == "linux"
    if local_linux:
        check_linux_work_path(manifest_dir, data_paths)
        if staging_root is not None:
            staging_root = check_linux_work_path(staging_root, data_paths)
    if out.exists():
        raise FileExistsError(f"{out} exists — subsets are never overwritten")
    if read_mode not in ("mount", "copy_then_read", "auto"):
        raise ValueError(f"read_mode: {read_mode}")
    explicit_archives = archive_paths is not None
    if not explicit_archives:
        archive_paths = (sorted(label_root.glob("*.zip")), sorted(image_root.glob("*.zip")))
    if local_linux or explicit_archives:
        for paths, root in zip(archive_paths, (label_root, image_root), strict=True):
            if any(not path.resolve().is_relative_to(root) for path in paths):
                raise ValueError("Source archive is outside its configured root")
    stage_parent = data_paths.work_root if local_linux else None
    staging = (Path(staging_root) if staging_root else
               Path(tempfile.mkdtemp(prefix="nova508-", dir=stage_parent)))
    if staging_root:
        staging.mkdir(parents=True)
    try:
        return _build(manifest_dir, *archive_paths, out, cfg, staging, read_mode,
                      min_mount_mib_per_s, audit_config or load_audit_config(), now, code_commit,
                      t_start)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _build(manifest_dir, label_archives, image_archives, out, cfg, staging, read_mode, min_mib,
           audit_cfg, now, code_commit, t_start) -> Path:
    cmap = load_class_map()
    sel = select_subset(manifest_dir, cfg)
    listing = list_image_keys(image_archives)
    label_paths = {unicodedata.normalize("NFC", p.name): p for p in label_archives}
    image_paths = {unicodedata.normalize("NFC", p.name): p for p in image_archives}

    throughput = None
    if read_mode == "auto":
        needed = sorted({label_paths[r["label_archive"]] for r in sel.rows},
                        key=lambda p: p.stat().st_size)
        throughput = measure_archive_throughput(needed[0])
        read_mode = "copy_then_read" if throughput["mib_per_s"] < min_mib else "mount"
    opener = _ArchiveOpener(read_mode, staging)
    build = staging / "build"
    build.mkdir()

    # 라벨: 문서마다 한 번 읽고 sha256 확인 → 정규화 주석 · 원본 바이트
    docs, label_bytes = {}, {}
    by_label = defaultdict(list)
    for r in sel.rows:
        by_label[(r["label_archive"], r["label_member"])].append(r)
    for archive in sorted({a for a, _ in by_label}):
        if archive not in label_paths:
            raise SubsetBuildError(f"label archive missing: {archive}")
        zf, copy = opener.open(label_paths[archive])
        with zf:
            entries = {e.name: e for e in list_members(zf)}
            for (arc, member), rows in sorted(by_label.items()):
                if arc != archive:
                    continue
                try:
                    data, digest = read_member(zf, entries[member])
                except (KeyError, MemberReadError) as exc:
                    raise SubsetBuildError(f"label {arc}::{member}: {exc}") from exc
                if digest != rows[0]["label_member_sha256"]:
                    raise SubsetBuildError(f"label {arc}::{member}: sha256 differs from manifest")
                label_bytes[(arc, member)] = data
                docs[(arc, member)] = parse_label_doc(data, archive=arc, member=member,
                                                      official_split=rows[0]["official_split"])
        if copy is not None:
            copy.unlink()

    # 원천 이미지: ZIP 별로 스트림 읽기 → 크기 · EXIF 확인 → shard
    located = {}
    for r in sel.rows:
        arc, member = ((r["image_archive"], r["image_member"]) if r["image_archive"]
                       else listing.get(r["image_key"], (None, None)))
        if arc is None or arc not in image_paths:
            raise SubsetBuildError(f"image missing for {r['image_key']} (A06)")
        located[r["image_key"]] = (arc, member)
    order = sorted(sel.rows, key=lambda r: (r["split"], r["image_key"]))
    image_data, excluded, image_rows = {}, {}, {}
    staged_images = staging / "images"
    staged_images.mkdir()
    for archive in sorted({a for a, _ in located.values()}):
        zf, copy = opener.open(image_paths[archive])
        with zf:
            entries = {e.name: e for e in list_members(zf)}
            for r in order:
                arc, member = located[r["image_key"]]
                if arc != archive:
                    continue
                try:
                    data, digest = read_member(zf, entries[member])
                except (KeyError, MemberReadError) as exc:
                    raise SubsetBuildError(f"image {arc}::{member}: {exc}") from exc
                with Image.open(io.BytesIO(data)) as im:
                    size, orient = im.size, im.getexif().get(0x0112)
                if size != (int(r["width"]), int(r["height"])):
                    excluded[r["image_key"]] = "A10.size_mismatch"
                    continue
                if orient not in (None, 1):
                    excluded[r["image_key"]] = "A10.exif_orientation"
                    continue
                staged_image = staged_images / str(len(image_data))
                staged_image.write_bytes(data)
                image_data[r["image_key"]] = staged_image
                image_rows[r["image_key"]] = {**r, "image_archive": arc, "image_member": member,
                                              "image_sha256": digest, "width_actual": size[0],
                                              "height_actual": size[1],
                                              "exif_orientation": orient or ""}
        if copy is not None:
            copy.unlink()

    # shard 쓰기(결정적)
    kept = [r for r in order if r["image_key"] in image_data]
    shards, shard_idx, shard_bytes, tf = [], -1, 0, None

    def open_shard():
        nonlocal shard_idx, shard_bytes, tf
        if tf is not None:
            tf.close()
        shard_idx += 1
        shard_bytes = 0
        name = f"images-{shard_idx:04d}.tar"
        shards.append(name)
        # shard 를 돌려 가며 열고 닫는다 — with 블록 대신 open_shard · 끝의 close 가 짝이다.
        tf = tarfile.open(build / name, "w", format=tarfile.PAX_FORMAT)  # noqa: SIM115

    for r in kept:
        staged_image = image_data[r["image_key"]]
        size = staged_image.stat().st_size
        if tf is None or (shard_bytes and shard_bytes + _tar_size(size) > cfg.shard_max_bytes):
            open_shard()
        member = f"images/{r['image_key']}"
        with staged_image.open("rb") as source:
            tf.addfile(_tarinfo(member, size), source)
        staged_image.unlink()
        shard_bytes += _tar_size(size)
        image_rows[r["image_key"]].update(tar_shard=shards[-1], tar_member=member)
    if tf is not None:
        tf.close()
    with tarfile.open(build / "labels-0000.tar", "w", format=tarfile.PAX_FORMAT) as ltf:
        for (arc, member), data in sorted(label_bytes.items()):
            # 실데이터 멤버 이름은 "/" 로 시작한다 — tar 안 경로에서는 떼어 낸다(원 이름은 표에 남음).
            ltf.addfile(_tarinfo(f"labels/{arc}/{member.lstrip('/')}", len(data)),
                        io.BytesIO(data))

    # 표
    kept_keys = [r["image_key"] for r in kept]
    calib = [k for k in sel.calib if k in image_data]
    exposure = sorted(set(kept_keys) | set(calib))
    ann_lines = []
    for r in sorted(kept, key=lambda r: r["image_key"]):
        boxes, aihub, img = _boxes(docs[(r["label_archive"], r["label_member"])], r["image_key"],
                                   cmap, audit_cfg)
        ann_lines.append(json.dumps({"image_key": r["image_key"], "split": r["split"],
                                     "bucket": r["bucket"], "width": img.width,
                                     "height": img.height, "aihub_ids": aihub,
                                     "boxes": [list(b) for b in boxes]},
                                    ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    (build / "annotations.jsonl").write_text("".join(x + "\n" for x in ann_lines),
                                             encoding="utf-8")
    _write_csv(build / "subset_images.csv", SUBSET_COLUMNS,
               [[image_rows[k].get(c, "") for c in SUBSET_COLUMNS] for k in sorted(kept_keys)])
    _write_csv(build / "calib.csv", ["image_key"], [[k] for k in calib])
    _write_csv(build / "exposure.csv", ["image_key"], [[k] for k in exposure])
    shutil.copyfile(CLASS_MAP_PATH, build / "class_map_v0.yaml")
    task = list(task_classes(cfg, cmap))
    (build / "task_classes.yaml").write_text(yaml.safe_dump(task_view(cmap, task),
                                                            allow_unicode=True, sort_keys=True),
                                             encoding="utf-8")
    meta = {
        "subset_version": cfg.subset_version, "config": sel.config,
        "manifest_sha256sums": _sha((manifest_dir / "SHA256SUMS").read_bytes()),
        "class_map_version": cmap.version, "class_map_digest": cmap.digest(),
        "task_classes": task, "audit_config": asdict(audit_cfg), "selection_report": sel.report,
        "excluded": dict(sorted(excluded.items())),
        "counts": {s: sum(1 for r in kept if r["split"] == s) for s in cfg.splits}
        | {"calib": len(calib), "label_docs": len(label_bytes)},
        "shards": [{"name": n, "sha256": _sha_file(build / n),
                    "bytes": (build / n).stat().st_size} for n in shards + ["labels-0000.tar"]],
        "statement": "E01 파일럿 서브셋: 사일로 train · val 만. test · holdout 없음.",
    }
    (build / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True,
                                                indent=1) + "\n", encoding="utf-8")
    sums = "".join(f"{_sha_file(build / n)}  {n}\n"
                   for n in sorted(p.name for p in build.iterdir()))
    (build / "SHA256SUMS").write_text(sums, encoding="utf-8")
    prov = {"generated_at": (now or datetime.now()).isoformat(timespec="seconds"),
            "code_commit": code_commit or "unknown", "python": sys.version.split()[0],
            "read_mode": read_mode, "throughput": throughput, "archive_copies": opener.copies,
            "seconds": round(time.perf_counter() - t_start, 3)}
    prov_bytes = (json.dumps(prov, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode()
    (build / "provenance.json").write_bytes(prov_bytes)
    (build / "SHA256SUMS.provenance").write_text(f"{_sha(prov_bytes)}  provenance.json\n")

    # 새 출력 폴더로 복사 → 재검증 → COMPLETE(마지막)
    out.mkdir(parents=True)
    for p in sorted(build.iterdir()):
        shutil.copyfile(p, out / p.name)
        if _sha_file(out / p.name) != _sha_file(p):
            raise SubsetBuildError(f"copy verification failed: {p.name}")
    (out / "COMPLETE").write_text(_sha((out / "SHA256SUMS").read_bytes()) + "\n")
    return out


def task_view(cmap, task) -> dict:
    """과제 보기 계약: 클래스 맵 v0 위에서 YOLO 번호를 과제 안 순번으로(det_index 순) 다시 매긴다."""
    task = sorted(task, key=lambda c: cmap.by_id[c].det_index)
    return {"class_map_version": cmap.version, "class_map_digest": cmap.digest(),
            "task_classes": task, "index_map": {c: i for i, c in enumerate(task)},
            "nc": len(task), "names": [cmap.by_id[c].name_en for c in task]}


def _write_csv(path: Path, header, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(header)
        for row in rows:
            wr.writerow(["" if v is None else v for v in row])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E01 서브셋 생성(Colab). 실데이터는 승인된 설정에서만")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--read-mode", default="auto", choices=("mount", "copy_then_read", "auto"))
    ap.add_argument("--staging-root", type=Path)
    ap.add_argument("--code-commit")
    ap.add_argument("--config", type=Path, help="SubsetConfig YAML(예: configs/data/subset_scratch_e01.yaml)")
    args = ap.parse_args(argv)
    paths = load_data_paths()
    if paths is None:
        print("거부: configs/local/data_paths.yaml 이 없다(합성은 시험 · fixture CLI 로)",
              file=sys.stderr)
        return 2
    from data.subset import load_subset_config

    cfg = load_subset_config(args.config) if args.config else SubsetConfig()
    build_subset(args.manifest, paths.label_root, paths.image_root, args.out, cfg,
                 data_paths=paths, staging_root=args.staging_root, read_mode=args.read_mode,
                 code_commit=args.code_commit)
    print(f"완료: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

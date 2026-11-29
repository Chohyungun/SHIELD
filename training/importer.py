"""서브셋 importer(구현 규약 §2-1 ①~⑥, 조건 B2).

COMPLETE · SHA256SUMS · 사용 shard 해시를 모두 확인하고, tar entry 를 검사한 뒤에만 새 빈 폴더로
추출한다. 추출한 이미지마다 subset_images.csv 의 image_sha256 과 대조한다.
"""

from __future__ import annotations

import csv
import json
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from training.hashing import CHUNK, sha256_bytes, sha256_file
from training.paths import SYNTHETIC_MARKER, check_data_source

REQUIRED = ("subset_images.csv", "annotations.jsonl", "classes.yaml", "meta.json")
ALLOWED_PREFIXES = ("images/", "labels/")
IMPORT_MARKER = ".import_complete.json"


class SubsetIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class ImportedSubset:
    root: Path
    kind: str
    complete_sha256: str
    n_images: int
    reused: bool


def _safe_rel(rel: str) -> str:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts or "\\" in rel:
        raise SubsetIntegrityError(f"허용하지 않는 경로: {rel!r}")
    return p.as_posix()


def subset_manifest(src: Path) -> dict[str, str]:
    """COMPLETE 가 봉인한 SHA256SUMS 의 상대경로와 해시를 읽는다."""
    sums_path, complete_path = src / "SHA256SUMS", src / "COMPLETE"
    if not complete_path.is_file() or not sums_path.is_file():
        raise SubsetIntegrityError("COMPLETE 또는 SHA256SUMS 가 없다 — 미완성 서브셋")
    sums_bytes = sums_path.read_bytes()
    if complete_path.read_text(encoding="utf-8").strip() != sha256_bytes(sums_bytes):
        raise SubsetIntegrityError("COMPLETE 가 SHA256SUMS 의 sha256 과 다르다")
    listed: dict[str, str] = {}
    for line in sums_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or len(digest) != 64:
            raise SubsetIntegrityError(f"SHA256SUMS 형식 오류: {line!r}")
        rel = _safe_rel(rel)
        if rel in listed:
            raise SubsetIntegrityError(f"SHA256SUMS 중복 항목: {rel}")
        listed[rel] = digest
    for rel in REQUIRED:
        if rel not in listed:
            raise SubsetIntegrityError(f"필수 파일이 SHA256SUMS 에 없다: {rel}")
    return listed


def verify_subset(src: Path) -> dict[str, str]:
    """①②: COMPLETE 와 SHA256SUMS 의 모든 파일을 대조한다."""
    listed = subset_manifest(src)
    for rel, digest in listed.items():
        path = src / rel
        if not path.is_file() or sha256_file(path) != digest:
            raise SubsetIntegrityError(f"해시 불일치 또는 누락: {rel}")
    return listed


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check_member(m: tarfile.TarInfo) -> str | None:
    """④: 디렉터리는 None(건너뜀), 일반 파일은 안전한 상대경로, 그 밖은 거부."""
    if m.isdir():
        return None
    if not m.isreg():
        raise SubsetIntegrityError(f"일반 파일이 아닌 tar entry(링크 · 장치 등): {m.name!r}")
    rel = _safe_rel(m.name)
    if not rel.startswith(ALLOWED_PREFIXES):
        raise SubsetIntegrityError(f"images/ · labels/ 밖 entry: {m.name!r}")
    return rel


def _extract_shard(tar_path: Path, dst: Path) -> list[str]:
    dst_resolved = dst.resolve()
    with tarfile.open(tar_path, "r:") as tf:
        members = tf.getmembers()
        plan = [(m, rel) for m in members if (rel := _check_member(m)) is not None]
        out = []
        for m, rel in plan:
            target = (dst / rel).resolve()
            if dst_resolved not in target.parents:
                raise SubsetIntegrityError(f"대상 폴더 밖으로 나가는 entry: {m.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "xb") as f:
                shutil.copyfileobj(src, f, CHUNK)
            out.append(rel)
    return out


def import_subset(src: Path, dst: Path, approval: Path | None = None) -> ImportedSubset:
    src, dst = Path(src), Path(dst)
    kind = check_data_source(src, approval)
    listed = verify_subset(src)
    complete = (src / "COMPLETE").read_text(encoding="utf-8").strip()
    rows = _read_rows(src / "subset_images.csv")
    image_sha = {}
    for r in rows:
        key = r["tar_member"]
        if image_sha.setdefault(key, r["image_sha256"]) != r["image_sha256"]:
            raise SubsetIntegrityError(f"같은 tar_member 에 다른 image_sha256: {key}")
    shards = sorted({r["tar_shard"] for r in rows})
    for shard in shards:  # ③
        if _safe_rel(shard) not in listed:
            raise SubsetIntegrityError(f"SHA256SUMS 에 없는 shard: {shard}")

    marker = dst / IMPORT_MARKER
    if marker.is_file():
        info = json.loads(marker.read_text())
        if info.get("source_complete") == complete:
            return ImportedSubset(dst, info["kind"], complete, info["n_images"], True)
        raise SubsetIntegrityError("대상 폴더에 다른 서브셋이 이미 들어 있다")
    if dst.exists() and any(dst.iterdir()):
        raise SubsetIntegrityError("대상 폴더가 비어 있지 않다")
    dst.mkdir(parents=True, exist_ok=True)

    for shard in shards:  # ④ 전 shard 의 entry 를 먼저 검사한 뒤 추출
        with tarfile.open(src / shard, "r:") as tf:
            for m in tf.getmembers():
                _check_member(m)
    extracted = set()
    for shard in shards:
        extracted.update(_extract_shard(src / shard, dst))
    for member, digest in sorted(image_sha.items()):  # ⑤
        if member not in extracted or sha256_file(dst / member) != digest:
            raise SubsetIntegrityError(f"이미지 해시 불일치 또는 누락: {member}")

    copy = [rel for rel in listed if not rel.endswith(".tar")] + ["SHA256SUMS", "COMPLETE"]
    for rel in sorted(set(copy)):
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as f:
            f.write((src / rel).read_bytes())
    if kind == "synthetic" and not (dst / SYNTHETIC_MARKER).exists():
        (dst / SYNTHETIC_MARKER).write_bytes((src / SYNTHETIC_MARKER).read_bytes())
    n_images = len(image_sha)
    with open(marker, "x", encoding="utf-8") as f:  # ⑥
        json.dump(
            {"source_complete": complete, "kind": kind, "n_images": n_images}, f, sort_keys=True
        )
        f.write("\n")
    return ImportedSubset(dst, kind, complete, n_images, False)


def main(argv: list[str] | None = None) -> None:
    """Mac(E01-lite) 등 Colab 밖에서 서브셋을 가져온다. Colab 은 colab_entry 가 같은 함수를 부른다."""
    import argparse

    ap = argparse.ArgumentParser(description="서브셋 가져오기(검증 · 추출)")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--approval", type=Path)
    a = ap.parse_args(argv)
    out = import_subset(a.src, a.dst, a.approval)
    print(json.dumps({**out.__dict__, "root": str(out.root)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

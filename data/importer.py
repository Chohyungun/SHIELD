"""서브셋 공통 importer — 학습 모듈은 이 함수만 거쳐 서브셋을 연다.

verify_subset: COMPLETE 존재 · COMPLETE 내용 = SHA256SUMS 의 sha256 · SHA256SUMS 의 모든 파일 재계산
일치 · 목록 밖 파일 없음 · 요청한 shard 가 목록에 있음.
safe_extract: 절대 경로 · `..` · 심볼릭/하드 링크 · 장치 · FIFO entry 를 거부한다. 모든 entry 를 먼저
검사하고, 하나라도 거부되면 아무것도 꺼내지 않는다. 이미 있는 파일은 덮어쓰지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

NON_CONTRACT = ("COMPLETE", "provenance.json", "SHA256SUMS.provenance")


class SubsetVerificationError(Exception):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_subset(subset_dir: str | Path, shards=None) -> dict:
    d = Path(subset_dir)
    complete, sums = d / "COMPLETE", d / "SHA256SUMS"
    if not complete.is_file():
        raise SubsetVerificationError("COMPLETE missing — subset is not finished")
    if not sums.is_file() or complete.read_text().strip() != _sha(sums):
        raise SubsetVerificationError("COMPLETE does not match SHA256SUMS")
    listed = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    for name, digest in listed.items():
        path = d / name
        if not path.is_file():
            raise SubsetVerificationError(f"{name} missing")
        if _sha(path) != digest:
            raise SubsetVerificationError(f"{name} sha256 mismatch")
    extra = {p.name for p in d.iterdir()} - set(listed) - {"SHA256SUMS", *NON_CONTRACT}
    if extra:
        raise SubsetVerificationError(f"unlisted files: {sorted(extra)}")
    for shard in shards or ():
        if shard not in listed:
            raise SubsetVerificationError(f"shard {shard} not in SHA256SUMS")
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def _check_member(m: tarfile.TarInfo, dest: Path) -> None:
    if not (m.isfile() or m.isdir()):
        raise SubsetVerificationError(f"{m.name}: only regular files and directories allowed")
    p = PurePosixPath(m.name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise SubsetVerificationError(f"{m.name}: unsafe path")
    target = (dest / p).resolve()
    if dest.resolve() not in target.parents and target != dest.resolve():
        raise SubsetVerificationError(f"{m.name}: escapes destination")


def safe_extract(shard: str | Path, dest: str | Path) -> list[str]:
    """일반 파일만 dest 아래로 꺼내고 꺼낸 파일 이름(정렬)을 돌려준다."""
    dest = Path(dest)
    with tarfile.open(shard) as tf:
        members = tf.getmembers()
        for m in members:
            _check_member(m, dest)
        for m in members:
            target = dest / m.name
            if m.isfile() and target.exists():
                raise SubsetVerificationError(f"{m.name}: already exists — not overwriting")
        names = []
        for m in members:
            target = dest / m.name
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "xb") as dst:
                shutil.copyfileobj(src, dst)
            names.append(m.name)
    return sorted(names)

"""E01 변환의 엄격한 JSON · 새 파일 · 시간 예산 경계(표준 라이브러리만)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path, PurePosixPath


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def strict_json(data: str | bytes):
    def bad(value):
        raise ValueError(f"non-finite JSON: {value}")

    return json.loads(data, object_pairs_hook=_pairs, parse_constant=bad)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def new_bytes(path: Path, data: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return digest(data)


def new_json(path: Path, obj) -> str:
    return new_bytes(path, json_bytes(obj))


def safe_rel(value: str) -> str:
    p = PurePosixPath(value)
    if (not value or p.is_absolute() or ".." in p.parts or "\\" in value
            or p.as_posix() != value or value == "."):
        raise ValueError(f"unsafe relative path: {value!r}")
    return value


def token(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError("invalid job/run token")
    return value


def check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("E01 job exceeded its 4-hour budget")


def verified_published(path: Path, expected_sha: str | None = None) -> bytes:
    """원파일과 두 게시 sidecar를 읽기만 한다. 적재에 쓸 바로 그 바이트를 반환."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("published source must be a regular file")
    data = path.read_bytes()
    actual = digest(data)
    parts = path.with_name(path.name + ".sha256").read_text().strip().split()
    marker = strict_json(path.with_name(path.name + ".complete.json").read_bytes())
    if (parts != [actual, path.name]
            or marker != {"name": path.name, "sha256": actual, "size": len(data)}
            or (expected_sha is not None and actual != expected_sha)):
        raise ValueError(f"published file/sidecar hash mismatch: {path.name}")
    return data

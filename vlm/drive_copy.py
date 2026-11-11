"""Create-only copy into the Google Drive desktop mount (gate D5).

Equivalent to ``cp -n`` that *fails* instead of silently skipping: the destination is
opened with O_CREAT|O_EXCL, so an existing file is never touched. After the write the
file is re-read and its SHA256 compared. No Drive API, no rclone.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


class DestinationExists(FileExistsError):
    pass


def copy_new(source: Path, dest_dir: Path, name: str | None = None, *, create_dir: bool = False) -> dict:
    source, dest_dir = Path(source), Path(dest_dir)
    body = source.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if create_dir:
        dest_dir.mkdir(parents=False, exist_ok=True)
    if not dest_dir.is_dir():
        raise FileNotFoundError("Destination folder does not exist")
    target = dest_dir / (name or source.name)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise DestinationExists(str(target.name)) from error
    with os.fdopen(fd, "wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    readback = hashlib.sha256(target.read_bytes()).hexdigest()
    if readback != digest:
        raise RuntimeError("Readback SHA256 differs after create-only copy")
    return {"name": target.name, "sha256": digest, "bytes": len(body)}

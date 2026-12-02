"""이미지와 ROI 파일을 본문의 SHA-256으로 찾을 수 있게 저장한다.

검증한 64자리 소문자 해시에서 앞 두 자리를 골라 state_dir/blobs 아래의
디렉터리로 쓴다. 임시 파일에 저장을 마친 뒤 os.replace로 최종 경로에 놓는다.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from server import db

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_CONTENT_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


class BlobError(Exception):
    def __init__(self, http_status: int, code: str, message: str):
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message


class BlobStore:
    def __init__(self, root: Path, engine: Engine):
        self.root = root
        self.engine = engine
        root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def check_sha(sha: str) -> None:
        if not SHA_RE.match(sha):
            raise BlobError(422, "bad_sha256", "sha256 은 64자 소문자 hex 여야 한다")

    def rel_path(self, sha: str) -> str:
        self.check_sha(sha)
        return f"{sha[:2]}/{sha}"

    def path(self, sha: str) -> Path:
        return self.root / self.rel_path(sha)

    def lookup(self, sha: str):
        self.check_sha(sha)
        with self.engine.connect() as conn:
            return conn.execute(select(db.blobs).where(db.blobs.c.sha256 == sha)).first()

    def put(self, sha: str, data: bytes, content_type: str, data_origin: str) -> str:
        """'created' 또는 'exists'. 본문 해시가 경로와 다르면 BlobError(422)."""
        self.check_sha(sha)
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise BlobError(415, "unsupported_media_type",
                            f"허용하지 않는 content-type {content_type!r}")
        if hashlib.sha256(data).hexdigest() != sha:
            raise BlobError(422, "hash_mismatch", "본문 sha256 이 경로의 값과 다르다")
        if self.lookup(sha) is not None:
            return "exists"
        target = self.path(sha)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        now = db.utcnow_iso()
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(db.blobs).values(
                    sha256=sha, bytes=len(data), content_type=content_type,
                    data_origin=data_origin, rel_path=self.rel_path(sha), received_at=now,
                ))
                self._refresh_event_status(conn, sha)
        except IntegrityError:
            return "exists"
        return "created"

    @staticmethod
    def _refresh_event_status(conn, sha: str) -> None:
        eids = conn.execute(
            select(db.event_blobs.c.event_id).where(db.event_blobs.c.sha256 == sha).distinct()
        ).scalars().all()
        for eid in eids:
            missing = conn.execute(
                select(func.count()).select_from(db.event_blobs)
                .where(db.event_blobs.c.event_id == eid)
                .where(db.event_blobs.c.sha256.not_in(select(db.blobs.c.sha256)))
            ).scalar_one()
            conn.execute(update(db.events).where(db.events.c.event_id == eid).values(
                blob_status="complete" if missing == 0 else "pending"))

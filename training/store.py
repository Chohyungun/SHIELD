"""파일을 새 이름으로 게시하고 같은 내용의 재시도를 처리한다.

같은 이름 · 같은 해시는 재사용, 다른 해시 · 부분본은 그대로 두고 `.attemptN` 이름으로 완료한다.
덮어쓰기 · 이름 변경 · 삭제는 하지 않는다.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from training.hashing import sha256_bytes, sha256_file

SHA_SUFFIX = ".sha256"
COMPLETE_SUFFIX = ".complete.json"


@dataclass(frozen=True)
class Published:
    path: Path
    sha256: str
    size: int
    reused: bool
    attempt: int


class PublishError(OSError):
    pass


def attempt_name(name: str, k: int) -> str:
    if k == 1:
        return name
    p = Path(name)
    return f"{p.stem}.attempt{k}{p.suffix}"


def _write_exclusive(path: Path, data: bytes) -> None:
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _sidecars(sha: str, size: int, name: str) -> dict[str, bytes]:
    marker = json.dumps({"name": name, "sha256": sha, "size": size}, sort_keys=True)
    return {
        name + SHA_SUFFIX: f"{sha}  {name}\n".encode(),
        name + COMPLETE_SUFFIX: (marker + "\n").encode(),
    }


def _ensure_sidecars(dst_dir: Path, sha: str, size: int, name: str) -> bool:
    """빠진 sidecar 를 새로 만든다. 내용이 다른 sidecar 가 있으면 False(충돌)."""
    wanted = _sidecars(sha, size, name)
    for side, data in wanted.items():
        if (dst_dir / side).exists() and (dst_dir / side).read_bytes() != data:
            return False
    for side, data in wanted.items():
        if not (dst_dir / side).exists():
            _write_exclusive(dst_dir / side, data)
    return True


def _publish_once(data: bytes, dst_dir: Path, name: str, exclusive: bool) -> Published:
    sha, size = sha256_bytes(data), len(data)
    k = 1
    while True:
        cand = attempt_name(name, k)
        path = dst_dir / cand
        if not path.exists():
            _write_exclusive(path, data)
            if sha256_file(path) != sha:
                raise PublishError(f"쓰기 뒤 해시 불일치: {path}")
            if not _ensure_sidecars(dst_dir, sha, size, cand):
                raise PublishError(f"새 파일의 sidecar 충돌: {path}")
            return Published(path, sha, size, False, k)
        if sha256_file(path) == sha and _ensure_sidecars(dst_dir, sha, size, cand):
            return Published(path, sha, size, True, k)
        if exclusive:
            raise FileExistsError(f"이미 다른 내용이 있다: {path}")
        k += 1


def publish_bytes(
    data: bytes,
    dst_dir: Path,
    name: str,
    *,
    exclusive: bool = False,
    retries: int = 0,
    backoff_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Published:
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for i in range(retries + 1):
        try:
            return _publish_once(data, dst_dir, name, exclusive)
        except (FileExistsError, PublishError):
            raise
        except OSError:
            if i == retries:
                raise
            sleep(backoff_s * (2**i) * (1 + 0.25 * random.random()))
    raise AssertionError("unreachable")


def publish_file(src: Path, dst_dir: Path, name: str, **kw) -> Published:
    return publish_bytes(Path(src).read_bytes(), dst_dir, name, **kw)


def _attempt_index(name: str, cand: str) -> int | None:
    if cand == name:
        return 1
    p = Path(name)
    prefix, suffix = f"{p.stem}.attempt", p.suffix
    if cand.startswith(prefix) and cand.endswith(suffix):
        mid = cand[len(prefix) : len(cand) - len(suffix)]
        if mid.isdigit() and int(mid) >= 2:
            return int(mid)
    return None


def complete_attempts(dst_dir: Path, name: str) -> list[Published]:
    """표지 해시가 실제 파일 해시와 같은 attempt 전부(번호 오름차순)."""
    dst_dir = Path(dst_dir)
    if not dst_dir.is_dir():
        return []
    found = []
    for path in dst_dir.iterdir():
        k = _attempt_index(name, path.name)
        if k is None or not path.is_file():
            continue
        marker = dst_dir / (path.name + COMPLETE_SUFFIX)
        if not marker.is_file():
            continue
        try:
            info = json.loads(marker.read_text())
        except ValueError:
            continue
        sha = sha256_file(path)
        if info.get("sha256") == sha and info.get("name") == path.name:
            found.append(Published(path, sha, path.stat().st_size, True, k))
    return sorted(found, key=lambda p: p.attempt)


def find_complete(dst_dir: Path, name: str) -> Published | None:
    """표지 해시가 실제 파일 해시와 같은 attempt 중 번호가 가장 큰 것."""
    found = complete_attempts(dst_dir, name)
    return found[-1] if found else None


def find_by_sha(dst_dir: Path, name: str, sha256: str) -> Published | None:
    """내용 해시로 attempt 를 찾는다(로컬 · 미러의 attempt 번호가 달라도 같은 파일을 가리킨다)."""
    return next((p for p in complete_attempts(dst_dir, name) if p.sha256 == sha256), None)

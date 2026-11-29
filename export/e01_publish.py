"""고정한 디렉터리 경계 안의 새 job에 게시하고 완료표지를 마지막에 쓴다."""

from __future__ import annotations

import hashlib
import os
import stat
import time
from contextlib import ExitStack
from pathlib import Path

from export.e01_common import (
    check_deadline,
    digest,
    json_bytes,
    safe_rel,
    sha256_file,
    strict_json,
    token,
)

SCHEMAS = {"e01": "nova508.e01.complete/v1", "e01_phone": "nova508.e01.complete/v1",
           "e01_fsprobe": "nova508.e01.fsprobe/v1"}


def _io(operation, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except OSError as exc:
        raise OSError(exc.errno, f"publication operation={operation} errno={exc.errno}: "
                      f"{exc.strerror}", exc.filename) from exc


def publication_path(drive_work: Path, job_id: str, *, scope="e01") -> Path:
    """쓰기 없는 사전 검사. 루트 아래 링크는 안쪽을 가리켜도 허용하지 않는다."""
    token(job_id)
    if scope not in SCHEMAS:
        raise ValueError("unknown publication scope")
    if _io("lstat_symlink", Path(drive_work).is_symlink):
        raise ValueError("publication root symlink")
    root = _io("resolve", Path(drive_work).resolve)
    path = root
    for part in (None, "exports", scope, job_id):
        if part is not None:
            path /= part
        if _io("lstat_symlink", path.is_symlink):
            raise ValueError("publication ancestor symlink crosses boundary")
        if _io("stat_exists", path.exists) and not _io("stat_directory", path.is_dir):
            raise ValueError("publication boundary is not a directory")
    return path


def _destination(destination: Path, job_id: str, drive_work: Path | None, *, scope="e01") -> Path:
    destination = Path(destination).absolute()
    if destination.parts[-3:] != ("exports", scope, token(job_id)):
        raise ValueError(f"publication destination must be exports/{scope}/job_id")
    drive = Path(drive_work).absolute() if drive_work is not None else destination.parents[2]
    if destination != drive / "exports" / scope / job_id:
        raise ValueError("publication destination outside configured boundary")
    return publication_path(drive, job_id, scope=scope)


class _PublicationTree:
    """각 경로 성분을 O_NOFOLLOW로 열고 dir_fd로만 접근한다."""

    def __init__(self, destination: Path, *, new: bool, deadline: float | None = None,
                 log=print):
        self.destination, self.new, self.deadline = destination, new, deadline
        self.log = log
        self.stack, self.edges, self.dirs = ExitStack(), [], {}

    def __enter__(self):
        try:
            fd = _io("open_directory", os.open, "/", os.O_RDONLY | os.O_DIRECTORY)
            self.stack.callback(_io, "close_directory", os.close, fd)
            parts = self.destination.parts[1:]
            for i, part in enumerate(parts):
                fd = self._directory(fd, part, create=self.new and i >= len(parts) - 3,
                                     exclusive=self.new and i == len(parts) - 1)
            self.dirs[()] = fd
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        self.stack.close()

    def check(self):
        if self.deadline is not None:
            check_deadline(self.deadline)
        for parent, name, fd in self.edges:
            current = _io("stat_directory", os.stat, name, dir_fd=parent, follow_symlinks=False)
            pinned = _io("fstat_directory", os.fstat, fd)
            if (not stat.S_ISDIR(current.st_mode)
                    or (current.st_dev, current.st_ino) != (pinned.st_dev, pinned.st_ino)):
                raise ValueError("publication directory boundary changed")

    def _directory(self, parent, name, *, create=False, exclusive=False):
        self.check()
        if create:
            try:
                _io("mkdir", os.mkdir, name, dir_fd=parent)
            except FileExistsError:
                if exclusive:
                    raise
        fd = _io("open_directory", os.open, name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                 dir_fd=parent)
        self.stack.callback(_io, "close_directory", os.close, fd)
        self.edges.append((parent, name, fd))
        self.check()
        return fd

    def _parent(self, name, *, create=False):
        parts = tuple(safe_rel(name).split("/"))
        for i in range(1, len(parts)):
            prefix = parts[:i]
            if prefix not in self.dirs:
                self.dirs[prefix] = self._directory(self.dirs[prefix[:-1]], prefix[-1],
                                                    create=create)
        self.check()
        return self.dirs[parts[:-1]], parts[-1]

    def open(self, name, *, new=False):
        parent, leaf = self._parent(name, create=new)
        flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL) if new else os.O_RDONLY
        fd = _io("open_new_file" if new else "open_read_file", os.open, leaf,
                 flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent)
        try:
            if not stat.S_ISREG(_io("fstat_file", os.fstat, fd).st_mode):
                raise ValueError("publication file is not regular")
            self.check()
        except BaseException:
            _io("close_file", os.close, fd)
            raise
        return _io("fdopen_file", os.fdopen, fd, "wb" if new else "rb")

    def write(self, name, chunks):
        with self.open(name, new=True) as out:
            for chunk in chunks:
                self.check()
                _io("write", out.write, chunk)
            _io("flush", out.flush)
            _io("fsync", os.fsync, out.fileno())
        self.check()

    def sha256(self, name):
        h = hashlib.sha256()
        with self.open(name) as inp:
            for chunk in iter(lambda: _io("read_hash", inp.read, 1 << 20), b""):
                self.check()
                h.update(chunk)
        self.check()
        return h.hexdigest()

    def read(self, name):
        with self.open(name) as inp:
            data = _io("read", inp.read)
        self.check()
        return data

    def _list_directory(self, pinned):
        self.check()
        fresh = _io("open_inventory_directory", os.open, ".",
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pinned)
        try:
            old = _io("fstat_inventory_pinned", os.fstat, pinned)
            new = _io("fstat_inventory_fresh", os.fstat, fresh)
            if (not stat.S_ISDIR(new.st_mode)
                    or (old.st_dev, old.st_ino) != (new.st_dev, new.st_ino)):
                raise ValueError("publication inventory directory identity changed")
            names = _io("list_directory", os.listdir, fresh)
            self.check()
            return names
        finally:
            _io("close_inventory_directory", os.close, fresh)

    def inventory(self):
        found = set()

        def visit(fd, prefix):
            self.check()
            for name in self._list_directory(fd):
                rel = f"{prefix}/{name}" if prefix else name
                mode = _io("stat_inventory", os.stat, name, dir_fd=fd,
                           follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    found.add(rel + "/")
                    parent, _ = self._parent(rel + "/placeholder")
                    visit(parent, rel)
                elif stat.S_ISREG(mode):
                    found.add(rel)
                else:
                    raise ValueError("publication inventory contains symlink or special file")
            self.check()

        visit(self.dirs[()], "")
        return found

    def _inventory_diagnostic(self):
        # 판정과 분리한 일회성 진단. 고정된 게시 트리의 파일·폴더 이름 개수를 센다.
        pinned_count = fresh_count = 0
        for fd in self.dirs.values():
            self.check()
            pinned_count += len(_io("list_inventory_pinned_diagnostic", os.listdir, fd))
            fresh_count += len(self._list_directory(fd))
        return f"pinned_entries={pinned_count} fresh_entries={fresh_count}"

    def check_inventory(self, files):
        expected = set(files)
        for name in files:
            parts = safe_rel(name).split("/")
            expected.update("/".join(parts[:i]) + "/" for i in range(1, len(parts)))
        started, retries = time.monotonic(), 0
        while True:
            found = self.inventory()
            missing, extra = expected - found, found - expected
            elapsed = time.monotonic() - started
            if not missing and not extra:
                if retries:
                    self.log(f"publication inventory matched retries={retries} "
                             f"elapsed_s={elapsed:.3f}")
                return
            if extra or elapsed >= 20 or retries >= 20:
                message = (f"publication inventory changed: missing_count={len(missing)} "
                           f"extra_count={len(extra)} missing={sorted(missing)[:5]!r} "
                           f"extra={sorted(extra)[:5]!r} retries={retries} "
                           f"elapsed_s={elapsed:.3f}")
                try:
                    diagnostic = self._inventory_diagnostic()
                except (OSError, ValueError, TimeoutError) as exc:
                    self.log(f"{message} diagnostic_failed={type(exc).__name__}: {exc}")
                    raise  # 진단 중 새 경계/OS/예산 오류도 무시하지 않는다.
                message += " " + diagnostic
                self.log(message)
                raise ValueError(message)
            delay = min(1.0, 20 - elapsed)
            if self.deadline is not None:
                check_deadline(self.deadline)
                delay = min(delay, max(0, self.deadline - time.monotonic()))
            time.sleep(delay)
            retries += 1
            self.log(f"publication inventory retry retries={retries} "
                     f"elapsed_s={time.monotonic() - started:.3f} "
                     f"missing_count={len(missing)} extra_count=0")
            self.check()


def _publish(sources: dict[str, Path], destination: Path, job_id: str, *, deadline: float,
             drive_work: Path | None, scope: str, log=print) -> dict:
    check_deadline(deadline)
    destination = _destination(destination, job_id, drive_work, scope=scope)
    if not sources or set(sources) & {"COMPLETE.json", "SHA256SUMS"}:
        raise ValueError("invalid publication sources")
    paths = [safe_rel(n) for n in sources]
    for name in paths:
        p = sources[name]
        if p.is_symlink() or not p.is_file():
            raise ValueError("publication source must be a regular file")
    with _PublicationTree(destination, new=True, deadline=deadline, log=log) as tree:
        hashes = {}
        for name in sorted(paths):
            tree.check()
            src = sources[name]
            expected = sha256_file(src)
            with src.open("rb") as inp:
                tree.write(name, iter(lambda: inp.read(1 << 20), b""))
            if tree.sha256(name) != expected:
                raise ValueError("publication readback SHA mismatch")
            hashes[name] = expected
        sums = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode()
        tree.write("SHA256SUMS", [sums])
        if tree.sha256("SHA256SUMS") != digest(sums):
            raise ValueError("SHA256SUMS readback failed")
        tree.check_inventory(set(hashes) | {"SHA256SUMS"})
        marker = {"schema": SCHEMAS[scope], "job_id": job_id,
                  "sha256sums_sha256": digest(sums), "files": len(hashes)}
        tree.write("COMPLETE.json", [json_bytes(marker)])  # 마지막 쓰기.
        if strict_json(tree.read("COMPLETE.json")) != marker:
            raise ValueError("completion marker readback failed")
    return marker


def _verify(destination: Path, job_id: str, *, scope: str, deadline=None,
            expected_identity=None, log=print) -> tuple[dict, dict]:
    destination = _destination(destination, job_id, None, scope=scope)
    with _PublicationTree(destination, new=False, deadline=deadline, log=log) as tree:
        identity_stat = _io("fstat_probe_identity", os.fstat, tree.dirs[()])
        identity = {"device": identity_stat.st_dev, "inode": identity_stat.st_ino}
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("launch 이후 Drive 디렉터리 식별이 바뀜")
        marker = strict_json(tree.read("COMPLETE.json"))
        sums = tree.read("SHA256SUMS")
        if (marker.get("schema") != SCHEMAS[scope] or marker.get("job_id") != job_id
                or marker.get("sha256sums_sha256") != digest(sums)):
            raise ValueError("publication completion marker mismatch")
        listed = {}
        for line in sums.decode().splitlines():
            sha, name = line.split("  ", 1)
            safe_rel(name)
            if name in listed or tree.sha256(name) != sha:
                raise ValueError("publication content SHA mismatch")
            listed[name] = sha
        tree.check_inventory(set(listed) | {"COMPLETE.json", "SHA256SUMS"})
        if len(listed) != marker["files"]:
            raise ValueError("publication file list mismatch")
        if scope == "e01_fsprobe" and (set(listed) != {"synthetic/payload.json"}
                or tree.read("synthetic/payload.json") != json_bytes(probe_payload(job_id))):
            raise ValueError("filesystem probe must contain only its fixed synthetic payload")
    return marker, identity


def publish(sources: dict[str, Path], destination: Path, job_id: str, *, deadline: float,
            drive_work: Path | None = None, scope="e01") -> dict:
    if scope not in {"e01", "e01_phone"}:
        raise ValueError("unknown artifact publication scope")
    return _publish(sources, destination, job_id, deadline=deadline, drive_work=drive_work,
                    scope=scope)


def verify(destination: Path, job_id: str, *, scope="e01") -> dict:
    if scope not in {"e01", "e01_phone"}:
        raise ValueError("unknown artifact publication scope")
    return _verify(destination, job_id, scope=scope)[0]


def probe_payload(job_id: str) -> dict:
    return {"message": "NOVA508 E01 filesystem publication probe", "job_id": token(job_id)}


def publish_probe(source: Path, drive_work: Path, job_id: str, *, deadline: float,
                  log=print) -> dict:
    check_deadline(deadline)
    if source.read_bytes() != json_bytes(probe_payload(job_id)):
        raise ValueError("invalid filesystem probe source")
    destination = Path(drive_work) / "exports/e01_fsprobe" / job_id
    marker = _publish({"synthetic/payload.json": source}, destination, job_id,
                      deadline=deadline, drive_work=drive_work, scope="e01_fsprobe", log=log)
    verified = verify_probe(destination, job_id, deadline=deadline, log=log)
    if verified["marker"] != marker:
        raise ValueError("filesystem probe marker changed")
    return verified


def verify_probe(destination: Path, job_id: str, *, deadline: float,
                 expected_identity=None, log=print) -> dict:
    marker, identity = _verify(destination, job_id, scope="e01_fsprobe", deadline=deadline,
                               expected_identity=expected_identity, log=log)
    return {"marker": marker, "directory_identity": identity}

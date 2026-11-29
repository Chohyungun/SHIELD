"""Strict bytes, references and independently pinned, immutable seals."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path, PurePosixPath

MAX_INT = 2**53 - 1


class RQ3Error(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def require(condition, detail, code="RQ3_SCHEMA"):
    if not condition:
        raise RQ3Error(code, detail)


def keys(value, names):
    require(type(value) is dict and set(value) == set(names.split()), f"fields: {names}")


def ident(value):
    require(type(value) is str and re.fullmatch(r"[!-~]+", value), "ASCII identifier")
    return value


def syn(value):
    ident(value)
    require(value.startswith("SYN"), "synthetic identifier required")
    return value


def integer(value, minimum=-MAX_INT, maximum=MAX_INT):
    require(type(value) is int and minimum <= value <= maximum, "integer range/type")
    return value


def boolean(value):
    require(type(value) is bool, "boolean required")
    return value


def string(value):
    require(type(value) is str and bool(value.strip()), "nonempty string required")
    return value


def sha(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "sha256 required")
    return value


def utc(value):
    string(value)
    require(value.endswith("Z"), "UTC Z timestamp required")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise RQ3Error("RQ3_SCHEMA", "invalid UTC timestamp") from exc


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def runtime_identity(repository):
    """Identity of the code actually read by this checkout, including its pinned D loader."""
    import subprocess

    repository = Path(repository)
    sources = [*sorted((repository / "rq3_eval").glob("*.py")), repository / "scripts/rq3_eval.py"]
    # Later sibling loaders are separate implementations, not part of this adopted pin.
    loader = [
        repository / "server/report" / name
        for name in (
            "knowledge_v1.py",
            "knowledge_v1_adapter.py",
            "knowledge_v1_excerpt.py",
            "knowledge_v1_schema.py",
            "knowledge_v1_validation.py",
        )
    ]
    for path in loader:
        relative = str(path.relative_to(repository))
        expected = subprocess.check_output(
            ["git", "show", "adea206aef9808386cfee07f853d50ceb816d057:" + relative], cwd=repository
        )
        require(
            path.is_file() and path.read_bytes() == expected,
            "D loader differs from adopted commit",
            "RQ3_PIN_MISMATCH",
        )
    return [
        {
            "path": str(p.relative_to(repository)),
            "sha256": digest(p.read_bytes()),
            "size_bytes": p.stat().st_size,
        }
        for p in sources + loader
    ]


def committed_identity(repository, commit, paths):
    """Resolve source bytes from an existing local commit, without fetching objects."""
    import os
    import subprocess

    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit), "implementation commit")
    environment = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repository, env=environment, capture_output=True, check=False
        )

    result = git("cat-file", "-t", commit)
    require(
        result.returncode == 0 and result.stdout.strip() == b"commit",
        "implementation commit missing or not a commit",
        "RQ3_PIN_MISMATCH",
    )
    require(type(paths) is list and paths and len(paths) == len(set(paths)), "source paths")
    entries = []
    for relative in paths:
        safe_path(repository, relative)
        result = git("cat-file", "blob", commit + ":" + relative)
        require(
            result.returncode == 0, "source absent from implementation commit", "RQ3_PIN_MISMATCH"
        )
        entries.append(
            {"path": relative, "sha256": digest(result.stdout), "size_bytes": len(result.stdout)}
        )
    return entries


def walk(value, allow_float=False):
    if type(value) is int:
        integer(value)
    elif type(value) is float:
        require(allow_float and math.isfinite(value), "configuration float/nonfinite")
    elif type(value) is dict:
        for k, v in value.items():
            require(type(k) is str, "string key")
            walk(v, allow_float)
    elif type(value) in (list, tuple):
        for v in value:
            walk(v, allow_float)
    else:
        require(value is None or type(value) in (bool, str), "JSON type")


def canonical(value, *, statistics=False):
    walk(value, statistics)
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def parse(raw, *, statistics=False):
    def pairs(rows):
        result = {}
        for k, v in rows:
            require(k not in result, f"duplicate key {k}")
            result[k] = v
        return result

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda x: require(False, f"invalid {x}"),
        )
        walk(value, statistics)
        return value
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, RQ3Error):
            raise
        raise RQ3Error("RQ3_SCHEMA", "invalid JSON/UTF-8") from exc


def safe_path(root, relative):
    string(relative)
    p = PurePosixPath(relative)
    require(
        not p.is_absolute()
        and ".." not in p.parts
        and ":" not in relative
        and "\\" not in relative
        and str(p) == relative,
        "unsafe relative path",
    )
    root = Path(root)
    require(not root.is_symlink(), "symlink root")
    current = root
    for part in p.parts:
        current = current / part
        require(not current.is_symlink(), "symlink component")
    require(current.resolve().is_relative_to(root.resolve()), "path escaped root")
    return current


def ref_schema(ref):
    keys(ref, "artifact_id relative_path sha256 size_bytes media_type")
    ident(ref["artifact_id"])
    sha(ref["sha256"])
    integer(ref["size_bytes"], 0)
    string(ref["media_type"])
    relative = ref["relative_path"]
    string(relative)
    p = PurePosixPath(relative)
    require(
        not p.is_absolute()
        and ".." not in p.parts
        and ":" not in relative
        and "\\" not in relative
        and str(p) == relative,
        "unsafe relative path",
    )


def reference(root, relative, artifact_id=None, media_type="application/json"):
    raw = safe_path(root, relative).read_bytes()
    return {
        "artifact_id": artifact_id or relative,
        "relative_path": relative,
        "sha256": digest(raw),
        "size_bytes": len(raw),
        "media_type": media_type,
    }


def read_ref(root, ref):
    ref_schema(ref)
    p = safe_path(root, ref["relative_path"])
    require(p.is_file(), ref["relative_path"], "RQ3_PIN_MISMATCH")
    raw = p.read_bytes()
    require(
        len(raw) == ref["size_bytes"] and digest(raw) == ref["sha256"],
        ref["relative_path"],
        "RQ3_PIN_MISMATCH",
    )
    return raw


def put(root, relative, value, *, raw=False, statistics=False):
    path = safe_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(value if raw else canonical(value, statistics=statistics))
    return reference(
        root, relative, media_type="application/octet-stream" if raw else "application/json"
    )


def pending(value=None, reason="not_created", detail="SYN artifact not yet created"):
    return {
        "value": value,
        "reason": None if value is not None else reason,
        "detail": None if value is not None else detail,
    }


def check_pending(p, validator, freeze=False, na=False):
    keys(p, "value reason detail")
    if p["value"] is not None:
        require(p["reason"] is None and p["detail"] is None, "resolved pending reason")
        validator(p["value"])
    else:
        require(
            p["reason"]
            in {
                "not_selected",
                "not_created",
                "awaiting_human_decision",
                "unapproved_knowledge",
                "not_applicable",
            },
            "pending reason",
        )
        string(p["detail"])
        require(p["reason"] != "not_applicable" or na, "not_applicable not allowed")
        require(
            not freeze or (na and p["reason"] == "not_applicable"),
            p["detail"],
            "RQ3_FREEZE_INCOMPLETE",
        )
    return p["value"]


def refs_in(value):
    if type(value) is dict:
        if set(value) == {"artifact_id", "relative_path", "sha256", "size_bytes", "media_type"}:
            yield value
        else:
            for v in value.values():
                yield from refs_in(v)
    elif type(value) is list:
        for v in value:
            yield from refs_in(v)


def seal(root, relative, kind, refs, parents=(), metadata=None):
    for ref in [*refs, *parents]:
        read_ref(root, ref)
    return put(
        root,
        relative,
        {
            "schema_version": "nova508.rq3.seal/v0.1",
            "mode": "synthetic_dry_run",
            "kind": kind,
            "refs": list(refs),
            "parents": list(parents),
            "metadata": metadata or {},
        },
    )


def verify_seal(root, relative, trusted_sha, _seen=None):
    sha(trusted_sha)
    p = safe_path(root, relative)
    require(p.is_file(), relative, "RQ3_PIN_MISMATCH")
    raw = p.read_bytes()
    require(digest(raw) == trusted_sha, relative, "RQ3_PIN_MISMATCH")
    data = parse(raw)
    keys(data, "schema_version mode kind refs parents metadata")
    require(
        data["schema_version"] == "nova508.rq3.seal/v0.1" and data["mode"] == "synthetic_dry_run",
        "seal mode/version",
    )
    seen = set() if _seen is None else set(_seen)
    require(trusted_sha not in seen, "seal cycle")
    seen.add(trusted_sha)
    for ref in data["refs"]:
        content = read_ref(root, ref)
        if ref["media_type"] == "application/json":
            obj = parse(content, statistics=True)
            for nested in refs_in(obj):
                read_ref(root, nested)
    for parent in data["parents"]:
        read_ref(root, parent)
        verify_seal(root, parent["relative_path"], parent["sha256"], seen)
    return data

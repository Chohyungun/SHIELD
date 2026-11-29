"""커밋의 export 코드만 결정적 tar로 포장. 두 코드 묶음의 안전 추출도 담당한다."""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path

from export.e01_common import digest, json_bytes, new_bytes, new_json, safe_rel, strict_json
from export.e01_training import TRAINING_COMMIT

C_MANIFEST = "EXPORT_SNAPSHOT.json"
EXTENSIONS = {".py", ".json", ".yaml", ".txt", ".ipynb", ".md"}


def make_bundle(repo: Path, commit: str, out: Path) -> str:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    commit = git("rev-parse", f"{commit}^{{commit}}").decode().strip()
    files = {}
    for row in git("ls-tree", "-r", "-z", commit, "export/").split(b"\0"):
        if not row:
            continue
        meta, name = row.decode().split("\t")
        mode, kind, _ = meta.split()
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("non-regular export source")
        safe_rel(name)
        if Path(name).suffix not in EXTENSIONS:
            raise ValueError(f"unexpected export artifact: {name}")
        data = git("show", f"{commit}:{name}")
        if name.endswith(".ipynb"):
            nb = strict_json(data)
            if any(c.get("outputs") or c.get("execution_count") is not None
                   for c in nb["cells"] if c["cell_type"] == "code"):
                raise ValueError("notebook must have no outputs/execution counts")
        files[name] = data
    if "export/e01_job.py" not in files:
        raise ValueError("commit has no E01 job implementation")
    doc = {"schema": "nova508.e01.code/v1", "commit": commit,
           "files": {n: digest(b) for n, b in sorted(files.items())}}
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data in [(C_MANIFEST, json_bytes(doc)), *sorted(files.items())]:
            m = tarfile.TarInfo(name)
            m.size, m.mode, m.mtime = len(data), 0o644, 0
            m.uid = m.gid = 0
            m.uname = m.gname = ""
            tf.addfile(m, io.BytesIO(data))
    sha = new_bytes(out, stream.getvalue())
    new_bytes(out.with_name(out.name + ".sha256"), f"{sha}  {out.name}\n".encode())
    return sha


def extract_bundle(tar: Path, expected_sha: str, dst: Path, *, kind: str,
                   expected_commit: str) -> dict:
    data = Path(tar).read_bytes()
    if digest(data) != expected_sha:
        raise ValueError("code tar SHA mismatch")
    manifest_name = C_MANIFEST if kind == "export" else "SNAPSHOT.json"
    if kind not in ("export", "training"):
        raise ValueError("unknown bundle kind")
    if kind == "training" and expected_commit != TRAINING_COMMIT:
        raise ValueError("training revision is frozen")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for m in tf.getmembers():
            name = safe_rel(m.name)
            if not m.isfile() or name in files:
                raise ValueError("unsafe/duplicate tar entry")
            if kind == "export" and name != C_MANIFEST and not name.startswith("export/"):
                raise ValueError("export bundle outside allowlist")
            if kind == "training" and not (name == "SNAPSHOT.json"
                    or name.startswith(("training/", "fl/", "configs/train/"))
                    or name in ("pyproject.toml", "uv.lock", ".python-version")):
                raise ValueError("training bundle outside allowlist")
            files[name] = tf.extractfile(m).read()
    manifest_bytes = files.pop(manifest_name)
    doc = strict_json(manifest_bytes)
    if (doc.get("commit") != expected_commit
            or doc.get("files") != {n: digest(b) for n, b in files.items()}):
        raise ValueError("code manifest/commit/files mismatch")
    dst.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        new_bytes(dst / name, content)
    new_bytes(dst / manifest_name, manifest_bytes)
    if kind == "training":
        from export.e01_training import verify_training

        verify_training(dst)
    receipt = {"commit": expected_commit, "tar_sha256": expected_sha, "files": len(files)}
    new_json(dst / ".e01_bundle.json", receipt)
    return receipt


def verify_export_dir(root: Path, expected_commit: str) -> dict:
    from export.e01_common import sha256_file

    doc = strict_json((root / C_MANIFEST).read_bytes())
    if doc.get("schema") != "nova508.e01.code/v1" or doc.get("commit") != expected_commit:
        raise ValueError("export snapshot identity mismatch")
    for name, expected in doc["files"].items():
        path = root / safe_rel(name)
        if (not name.startswith("export/") or path.is_symlink()
                or not path.resolve().is_relative_to(root.resolve())
                or sha256_file(path) != expected):
            raise ValueError("export code changed after extraction")
    actual = {p.relative_to(root).as_posix() for p in (root / "export").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    if actual != set(doc["files"]):
        raise ValueError("unexpected export source")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(make_bundle(a.repo, a.commit, a.out))  # 사람이 확인하는 로그; 노트북은 파싱하지 않는다.


if __name__ == "__main__":
    main()

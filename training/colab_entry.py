"""Colab Pro+ 단일 진입점(구현 규약). 이 모듈은 google.colab 을 import 하지 않는다 — 마운트는
노트북 셀(training/colab/runner.ipynb)이 하고, 여기서는 마운트된 Drive 작업 폴더 경로만 받는다.
Drive API · rclone 을 쓰지 않는다(마운트 파일 입출력만).

    # 저장소(Mac)에서 코드 스냅샷 만들기 — 커밋의 blob 에서 바로, 허용 목록만, 옆에 .sha256
    python -m training.colab_entry snapshot --commit <SHA> --out <SHA>.tar
    # Colab VM 에서(노트북 셀이 부른다)
    python -m training.colab_entry extract --tar <Drive>/nova508_work/code/<SHA>.tar --sha256 <hex> --dst <폴더>
    python -m training.colab_entry run --drive-work <Drive>/nova508_work --vm-root /content/nova508_vm \
        --code-dir <추출 폴더> --code-commit <SHA> --code-sha256 <hex> --subset-id <id> \
        --config configs/train/base.yaml --config <실험>.yaml --run-id <id> [--approval <파일>] \
        [--stop-after-round 1]
    python -m training.colab_entry cost --drive-work <…> --run-id <id> --phase before --compute-units <잔량>

run 순서: ① 마운트 smoke(고유 이름 쓰기 · 다시 읽기 · 해시) ② 실행 코드 = 스냅샷 대조 ③ 환경 기록
④ Drive 서브셋 → VM 복사 → importer(B2) ⑤ 학습 하위 프로세스(--mirror = Drive), stdout · stderr 를
주기마다 조각으로 게시.
Drive 의 기존 파일은 덮어쓰거나 지우지 않는다(게시는 training.store 의 append-only 규칙).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from training.config import load_config
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import import_subset
from training.pretrained import PRETRAINED
from training.store import publish_bytes

SNAPSHOT_ALLOW = (
    "training/",
    "fl/",
    "configs/train/",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
)
SNAPSHOT_MANIFEST = "SNAPSHOT.json"
EXTRACT_MARKER = ".code_extract_complete.json"
COPY_MARKER = ".copied_from_drive.json"
SUBPROCESS_ENV = {
    "PYTHONHASHSEED": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "YOLO_OFFLINE": "1",
    "PYTHONUNBUFFERED": "1",  # 주기 게시에 진행 로그가 바로 보이도록
}
LOG_SYNC_S = 300.0
COST_SCHEMA = "nova508.colab.cost/v1"


class CodeIntegrityError(ValueError):
    pass


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(3)


# ---- ① 마운트 smoke ---------------------------------------------------------
def mount_smoke(drive_work: Path) -> dict:
    drive_work = Path(drive_work)
    if not drive_work.is_dir():
        raise FileNotFoundError(f"Drive 작업 폴더가 없다(마운트 확인): {drive_work}")
    listing = sorted(p.name for p in drive_work.iterdir())
    stamp = _stamp()
    data = f"nova508 mount smoke {stamp}\n".encode()
    pub = publish_bytes(data, drive_work / "runs" / "_smoke", f"{stamp}.txt", exclusive=True)
    ok = sha256_file(pub.path) == sha256_bytes(data)
    return {"ok": ok, "path": str(pub.path), "sha256": pub.sha256, "listing": listing}


# ---- ② 코드 스냅샷 -----------------------------------------------------------
def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True).stdout


def _allowed(path: str) -> bool:
    return path.startswith(SNAPSHOT_ALLOW) or path in SNAPSHOT_ALLOW


def make_code_snapshot(repo: Path, commit: str, out: Path) -> str:
    """커밋의 추적 파일 중 허용 목록만 결정적 tar 로(정렬 · mtime 0 · uid 0). 배타 생성, sha256 반환."""
    commit = _git(repo, "rev-parse", f"{commit}^{{commit}}").decode().strip()
    files = []
    for entry in _git(repo, "ls-tree", "-r", "--full-tree", "-z", commit).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.decode().split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob" or not _allowed(path):
            continue
        if mode not in ("100644", "100755"):
            raise CodeIntegrityError(f"허용 목록 안에 일반 파일이 아닌 항목: {path} ({mode})")
        data = _git(repo, "cat-file", "blob", blob)
        files.append((path, data, 0o755 if mode == "100755" else 0o644))
    files.sort()
    manifest = {
        "commit": commit,
        "allow": list(SNAPSHOT_ALLOW),
        "files": {p: sha256_bytes(d) for p, d, _ in files},
    }
    buf = io.BytesIO()
    entries = [(SNAPSHOT_MANIFEST, pretty_json_bytes(manifest), 0o644), *files]
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for path, data, mode in entries:
            ti = tarfile.TarInfo(path)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, "", ""
            tf.addfile(ti, io.BytesIO(data))
    data = buf.getvalue()
    with open(out, "xb") as f:
        f.write(data)
    return sha256_bytes(data)


def _members(tar: Path, expected_sha256: str) -> list[tuple[str, bytes]]:
    if sha256_file(tar) != expected_sha256:
        raise CodeIntegrityError(f"코드 스냅샷 sha256 불일치: {tar.name}")
    out = []
    with tarfile.open(tar, "r:") as tf:
        for m in tf.getmembers():
            p = PurePosixPath(m.name)
            if not m.isreg() or p.is_absolute() or ".." in p.parts or "\\" in m.name:
                raise CodeIntegrityError(f"허용하지 않는 tar entry: {m.name!r}")
            if m.name != SNAPSHOT_MANIFEST and not _allowed(m.name):
                raise CodeIntegrityError(f"허용 목록 밖 entry: {m.name!r}")
            out.append((m.name, tf.extractfile(m).read()))
    names = dict(out)
    if len(names) != len(out):
        raise CodeIntegrityError("tar 안에 같은 이름의 entry 가 둘 이상")
    if SNAPSHOT_MANIFEST not in names:
        raise CodeIntegrityError("SNAPSHOT.json 이 없다")
    manifest = json.loads(names[SNAPSHOT_MANIFEST])
    listed = {n: sha256_bytes(d) for n, d in out if n != SNAPSHOT_MANIFEST}
    if listed != manifest.get("files"):
        raise CodeIntegrityError("SNAPSHOT.json 의 파일 목록 · 해시가 tar 내용과 다르다")
    return out


def extract_code(tar: Path, expected_sha256: str, dst: Path) -> Path:
    """검사를 모두 통과한 뒤에만 새 빈 폴더에 푼다. 같은 스냅샷이 이미 풀려 있으면 재사용."""
    tar, dst = Path(tar), Path(dst)
    marker = dst / EXTRACT_MARKER
    if marker.is_file() and json.loads(marker.read_text()).get("tar_sha256") == expected_sha256:
        return dst
    members = _members(tar, expected_sha256)
    if dst.exists() and any(dst.iterdir()):
        raise CodeIntegrityError(f"추출 대상이 비어 있지 않다: {dst}")
    for name, data in members:
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as f:
            f.write(data)
    with open(marker, "x", encoding="utf-8") as f:
        json.dump({"tar_sha256": expected_sha256, "tar": tar.name}, f)
    return dst


def verify_code_dir(tar: Path, expected_sha256: str, code_dir: Path) -> None:
    """실행할 코드 폴더의 파일이 스냅샷과 바이트 단위로 같은지(캐시 · 표지 외 추가 파일은 무시)."""
    for name, data in _members(Path(tar), expected_sha256):
        path = Path(code_dir) / name
        if not path.is_file() or path.read_bytes() != data:
            raise CodeIntegrityError(f"코드 폴더가 스냅샷과 다르다: {name}")


# ---- ③ 환경 기록 -------------------------------------------------------------
def env_record() -> dict:
    gpu = None
    if shutil.which("nvidia-smi"):
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if q.returncode == 0:
            gpu = [line.strip() for line in q.stdout.splitlines() if line.strip()]
    import torch

    packages = sorted(
        {
            f"{d.metadata['Name'].lower()}=={d.version}"
            for d in importlib.metadata.distributions()
            if d.metadata["Name"]
        }
    )
    return {
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "packages": packages,
    }


# ---- ④ 데이터 -----------------------------------------------------------------
def stage_subset(drive_work: Path, subset_id: str, vm_root: Path, approval: Path | None):
    """Drive 서브셋을 VM 로컬로 한 번에 복사한 뒤 importer 로 검증 · 해제. Drive 로 되돌려 쓰지 않는다."""
    src = Path(drive_work) / "subsets" / subset_id
    complete = (src / "COMPLETE").read_text().strip()
    copies = Path(vm_root) / "subsets_src"

    def reusable(d: Path) -> bool:
        m = d / COPY_MARKER
        return m.is_file() and json.loads(m.read_text())["complete"] == complete

    copy = next((d for d in sorted(copies.glob(f"{subset_id}.*")) if reusable(d)), None)
    if copy is None:  # 복사가 끊긴 폴더는 표지가 없어 재사용하지 않는다
        copy = copies / f"{subset_id}.{_stamp()}"
        shutil.copytree(src, copy, copy_function=shutil.copy2)
        (copy / COPY_MARKER).write_text(json.dumps({"complete": complete, "source": str(src)}))
    dst = Path(vm_root) / "subsets" / f"{subset_id}.{complete[:12]}"
    return import_subset(copy, dst, approval)


# ---- ⑤ 실행 · 기록 -------------------------------------------------------------
class _LogParts:
    """VM 로그를 주기마다 새 이름의 조각으로 Drive 에 게시한다(앞 조각을 고치지 않는다).

    게시가 실패하면 학습은 계속하고 다음 주기에 같은 위치부터 다시 시도한다(§8-2).
    """

    def __init__(self, src: Path, dst_dir: Path, base: str):
        self.src, self.dst_dir, self.base = src, dst_dir, base
        self.offset = self.k = 0
        self.errors: list[str] = []

    def flush(self) -> None:
        with open(self.src, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        if not data:
            return
        name = f"{self.base}.part{self.k:04d}.txt"
        try:
            publish_bytes(data, self.dst_dir, name, retries=5, backoff_s=1.0)
        except OSError as e:
            self.errors.append(f"{name}: {type(e).__name__}: {e}")
            return
        self.offset += len(data)
        self.k += 1


def fetch_weights(arch: str, dst_dir: Path, *, opener=None) -> Path:
    """승인 URL 에서 VM 로컬로 1회 내려받고 sha256 · bytes 를 대조한다(실행 조건).

    이미 같은 해시 파일이 있으면 다시 받지 않는다. Drive(/content/drive) 아래로는 쓰지 않는다 — VM 밖 복사 0.
    대조에 실패한 내려받기는 .part 로 남기고 실패한다(로드 0).
    """
    import urllib.request

    spec = PRETRAINED[arch]
    dst_dir = Path(dst_dir)
    if str(dst_dir.resolve()).startswith("/content/drive"):
        raise ValueError("가중치는 VM 로컬에만 둔다(Drive 금지)")
    dst = dst_dir / f"{arch}.pt"
    if dst.exists():
        if sha256_file(dst) != spec["sha256"] or dst.stat().st_size != spec["bytes"]:
            raise CodeIntegrityError(f"{dst.name} 가 이미 있고 승인 해시와 다르다")
        return dst
    dst_dir.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.name}.{_stamp()}.part")
    with (opener or urllib.request.urlopen)(spec["url"], timeout=120) as resp:
        data = resp.read(spec["bytes"] + 1)
    with open(part, "xb") as f:
        f.write(data)
    if len(data) != spec["bytes"] or sha256_bytes(data) != spec["sha256"]:
        raise CodeIntegrityError(
            f"내려받은 {arch} 가 승인 sha256 · bytes 와 다르다({part.name} 보존)"
        )
    part.rename(dst)
    dst.chmod(0o444)
    return dst


def run_entry(
    *,
    drive_work: Path,
    vm_root: Path,
    code_dir: Path,
    code_commit: str,
    code_sha256: str,
    subset_id: str,
    configs: list[str],
    overrides: list[str],
    run_id: str,
    approval: Path | None,
    stop_after_round: int | None,
    log_sync_s: float = LOG_SYNC_S,
    init_file: Path | None = None,
) -> dict:
    drive_work, vm_root, code_dir = Path(drive_work), Path(vm_root), Path(code_dir)
    smoke = mount_smoke(drive_work)
    if not smoke["ok"]:
        raise OSError("Drive 마운트 smoke 실패(다시 읽은 해시 불일치)")
    verify_code_dir(drive_work / "code" / f"{code_commit}.tar", code_sha256, code_dir)
    colab_dir = drive_work / "runs" / run_id / "colab"
    stamp = _stamp()
    env = env_record()
    record = {**env, "code_commit": code_commit, "code_sha256": code_sha256, "smoke": smoke}
    publish_bytes(pretty_json_bytes(record), colab_dir, f"env_{stamp}.json", exclusive=True)
    imported = stage_subset(drive_work, subset_id, vm_root, approval)

    config_paths = [str(code_dir / c) for c in configs]
    cfg = load_config(config_paths, overrides)
    module = "fl.simulate" if cfg.arm == "fedavg" else "training.run"
    cmd = [sys.executable, "-m", module]
    cmd += [a for c in config_paths for a in ("--config", c)]
    cmd += [a for o in overrides for a in ("--set", o)]
    cmd += ["--data", str(imported.root), "--work", str(vm_root / "work")]
    cmd += ["--mirror", str(drive_work), "--run-id", run_id, "--code-commit", code_commit]
    if approval is not None:
        cmd += ["--approval", str(approval)]
    if stop_after_round:
        cmd += ["--stop-after-round", str(stop_after_round)]
    if (
        init_file is not None
    ):  # model.init=file — 해시 대조는 학습 쪽 로더가 설정의 init_file_sha256 으로 한다
        if not Path(init_file).is_file():
            raise FileNotFoundError(f"init 파일이 없다: {Path(init_file).name}")
        cmd += ["--init-file", str(init_file)]

    log_dir = vm_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"log_{run_id}_{stamp}.txt"
    out_path = log_dir / f"stdout_{run_id}_{stamp}.txt"
    streams = [
        _LogParts(log_path, colab_dir, f"log_{stamp}"),
        _LogParts(out_path, colab_dir, f"stdout_{stamp}"),
    ]
    env_vars = {**os.environ, **SUBPROCESS_ENV, "PYTHONPATH": str(code_dir)}
    with open(log_path, "wb") as log, open(out_path, "wb") as out:
        proc = subprocess.Popen(cmd, cwd=code_dir, env=env_vars, stdout=out, stderr=log)
        while True:
            try:
                code = proc.wait(timeout=log_sync_s)
                break
            except subprocess.TimeoutExpired:
                for s in streams:
                    s.flush()
    for s in streams:
        s.flush()
    if code != 0:
        raise RuntimeError(f"{module} 실패(code {code}) — 로그: {log_path}")
    summary = json.loads(out_path.read_text().strip().splitlines()[-1])
    result = {
        **summary,
        "module": module,
        "code_dir": str(code_dir),
        "data_source": imported.kind,
        "subset_root": str(imported.root),
        "log": str(log_path),
        "stdout": str(out_path),
        "log_parts": {s.base: s.k for s in streams},
        "log_sync_errors": [e for s in streams for e in s.errors],
        "gpu": env["gpu"],
    }
    if stop_after_round:  # 게이트 Important 2: 첫 실행은 round 1 dry-run 뒤 보고
        name = f"metrics_round_{summary['rounds_done']:04d}.json"
        m = json.loads((drive_work / "runs" / run_id / name).read_text())
        keys = ("round", "peak_memory", "segment", "counters", "extra")
        result["dry_run"] = {k: m.get(k) for k in keys}
    return result


def record_cost(
    drive_work: Path, run_id: str, phase: str, compute_units: float, note: str = ""
) -> Path:
    """Colab UI 의 compute unit 잔량을 사람이 옮겨 적은 값(§8-4). 조회 경로 미확인 · 단가는 적지 않는다."""
    if phase not in ("before", "after"):
        raise ValueError("phase 는 before 또는 after")
    rec = {
        "schema": COST_SCHEMA,
        "run_id": run_id,
        "phase": phase,
        "compute_units_remaining": float(compute_units),
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "Colab UI 잔량을 사람이 입력(프로그램 조회 경로 미확인)",
        "note": note,
    }
    colab_dir = Path(drive_work) / "runs" / run_id / "colab"
    name = f"cost_{phase}_{_stamp()}.json"
    return publish_bytes(pretty_json_bytes(rec), colab_dir, name, exclusive=True).path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab 진입점(모듈)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--repo", type=Path, default=Path("."))
    s.add_argument("--commit", default="HEAD")
    s.add_argument("--out", type=Path, required=True)
    x = sub.add_parser("extract")
    x.add_argument("--tar", type=Path, required=True)
    x.add_argument("--sha256", required=True)
    x.add_argument("--dst", type=Path, required=True)
    r = sub.add_parser("run")
    for name in ("--drive-work", "--vm-root", "--code-dir"):
        r.add_argument(name, type=Path, required=True)
    for name in ("--code-commit", "--code-sha256", "--subset-id", "--run-id"):
        r.add_argument(name, required=True)
    r.add_argument("--config", action="append", required=True)
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--approval", type=Path)
    r.add_argument("--stop-after-round", type=int)
    r.add_argument("--init-file", type=Path)
    r.add_argument("--log-sync-s", type=float, default=LOG_SYNC_S)
    w = sub.add_parser("fetch-weights")
    w.add_argument("--arch", choices=sorted(PRETRAINED), required=True)
    w.add_argument("--dst-dir", type=Path, required=True)
    c = sub.add_parser("cost")
    c.add_argument("--drive-work", type=Path, required=True)
    c.add_argument("--run-id", required=True)
    c.add_argument("--phase", choices=("before", "after"), required=True)
    c.add_argument("--compute-units", type=float, required=True)
    c.add_argument("--note", default="")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd == "snapshot":
        sha = make_code_snapshot(a.repo, a.commit, a.out)
        with open(f"{a.out}.sha256", "x", encoding="utf-8") as f:
            f.write(f"{sha}  {a.out.name}\n")
        print(sha)
    elif a.cmd == "extract":
        print(extract_code(a.tar, a.sha256, a.dst))
    elif a.cmd == "fetch-weights":
        print(fetch_weights(a.arch, a.dst_dir))
    elif a.cmd == "cost":
        print(record_cost(a.drive_work, a.run_id, a.phase, a.compute_units, a.note))
    else:
        out = run_entry(
            drive_work=a.drive_work,
            vm_root=a.vm_root,
            code_dir=a.code_dir,
            code_commit=a.code_commit,
            code_sha256=a.code_sha256,
            subset_id=a.subset_id,
            configs=a.config,
            overrides=a.set,
            run_id=a.run_id,
            approval=a.approval,
            stop_after_round=a.stop_after_round,
            log_sync_s=a.log_sync_s,
            init_file=a.init_file,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

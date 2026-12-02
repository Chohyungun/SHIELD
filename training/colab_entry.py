"""Colab Pro+ 학습 진입점. Drive는 `training/colab/runner.ipynb`에서 마운트한다.
이 모듈은 마운트된 작업 폴더 경로를 받아 파일을 읽고 쓴다.
`google.colab`이나 Drive API, rclone은 쓰지 않는다.

    # 저장소에서 커밋의 허용된 파일을 묶고 .sha256을 함께 기록한다.
    python -m training.colab_entry snapshot --commit <SHA> --out <SHA>.tar
    # Colab 노트북에서 호출하는 명령
    python -m training.colab_entry extract --tar <Drive>/nova508_work/code/<SHA>.tar --sha256 <hex> --dst <폴더>
    python -m training.colab_entry run --drive-work <Drive>/nova508_work --vm-root /content/nova508_vm \
        --code-dir <추출 폴더> --code-commit <SHA> --code-sha256 <hex> --subset-id <id> \
        --config configs/train/base.yaml --config <실험>.yaml --run-id <id> [--approval <파일>] \
        [--stop-after-round 1]
    python -m training.colab_entry cost --drive-work <…> --run-id <id> --phase before --compute-units <잔량>

실데이터 서브셋의 승인 파일은 `--approval`로 지정한다.
학습은 서브셋을 복사한 VM에서 실행하고 결과는 Drive에 미러링한다.
표준 출력과 표준 오류는 일정 간격으로 나눠 새 파일로 게시한다.
Drive의 기존 파일은 덮어쓰거나 지우지 않는다.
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
from training.importer import IMPORT_MARKER, SubsetIntegrityError, import_subset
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
COPY_REJECTED = ".copy_rejected.json"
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


# 마운트 확인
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


def ledger_smoke(drive_work: Path) -> dict:
    """마운트의 새 파일에서 최종 평가와 같은 잠금(flock), 추가 쓰기, fsync, 해시 사슬을 시험한다.

    실제 원장(final_eval/access_log.jsonl)은 건드리지 않는다."""
    from training.evaluate import append_access_row, read_ledger

    path = Path(drive_work) / "final_eval" / "_smoke" / f"ledger_{_stamp()}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    shas = [append_access_row(path, {"event": "smoke", "k": k}) for k in range(2)]
    rows = read_ledger(path)
    ok = [h for _, h in rows] == shas and rows[1][0]["prev_sha256"] == shas[0]
    return {"ok": ok, "path": str(path), "line_sha256": shas}


# 코드 스냅샷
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


def snapshot_manifest(tar: Path, expected_sha256: str) -> dict:
    """검사를 통과한 스냅샷의 SNAPSHOT.json(커밋 · 파일별 sha256)."""
    return json.loads(dict(_members(Path(tar), expected_sha256))[SNAPSHOT_MANIFEST])


def code_dir_files(code_dir: Path) -> dict[str, str]:
    """코드 폴더에서 스냅샷 허용 목록에 드는 파일의 sha256. 파이썬 캐시 폴더는 뺀다."""
    code_dir = Path(code_dir)
    found = {}
    for entry in SNAPSHOT_ALLOW:
        base = code_dir / entry
        if base.is_symlink():
            raise CodeIntegrityError(f"코드 폴더에 심볼릭 링크가 있다: {entry}")
        for path in sorted(base.rglob("*")) if entry.endswith("/") else [base]:
            relative = path.relative_to(code_dir)
            if "__pycache__" in relative.parts:
                continue
            if path.is_symlink():
                raise CodeIntegrityError(f"코드 폴더에 심볼릭 링크가 있다: {relative}")
            if path.is_file():
                found[relative.as_posix()] = sha256_file(path)
    return found


# 환경 기록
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


# 데이터
def stage_subset(drive_work: Path, subset_id: str, vm_root: Path, approval: Path | None):
    """Drive 서브셋을 VM 로컬로 한 번에 복사한 뒤 importer 로 검증 · 해제. Drive 로 되돌려 쓰지 않는다."""
    from training.e02_subset import BASE_REFS, copy_with_base_shards
    from training.e02_subset import SCHEMA as E02_SUBSET_SCHEMA
    from training.paths import check_data_source

    src = Path(drive_work) / "subsets" / subset_id
    complete = (src / "COMPLETE").read_text().strip()
    copies = Path(vm_root) / "subsets_src"
    meta = src / "meta.json"
    e02 = meta.is_file() and json.loads(meta.read_bytes()).get("schema") == E02_SUBSET_SCHEMA
    if e02:
        check_data_source(src, approval)

    def reusable(d: Path) -> bool:
        m = d / COPY_MARKER
        return (
            m.is_file()
            and (not e02 or not (d / COPY_REJECTED).exists())
            and json.loads(m.read_text())["complete"] == complete
        )

    copy = next((d for d in sorted(copies.glob(f"{subset_id}.*")) if reusable(d)), None)
    if copy is None:  # 복사가 끊긴 폴더는 표지가 없어 재사용하지 않는다
        copy = copies / f"{subset_id}.{_stamp()}"
        if e02 and (src / BASE_REFS).is_file():
            copy_with_base_shards(src, copy, approval)
        else:
            shutil.copytree(src, copy, copy_function=shutil.copy2)
        source = f"subsets/{src.name}" if e02 else str(src)
        (copy / COPY_MARKER).write_text(json.dumps({"complete": complete, "source": source}))
    dst = Path(vm_root) / "subsets" / f"{subset_id}.{complete[:12]}"
    if e02:
        use = next(
            (d for d in sorted(dst.parent.glob(f"{dst.name}.*")) if (d / IMPORT_MARKER).is_file()),
            None,
        )
        if use is not None:
            dst = use
        elif dst.exists() and any(dst.iterdir()) and not (dst / IMPORT_MARKER).is_file():
            dst = dst.with_name(f"{dst.name}.{_stamp()}")
    try:
        return import_subset(copy, dst, approval)
    except SubsetIntegrityError:
        if e02:
            (copy / COPY_REJECTED).touch(exist_ok=True)
        raise


# 실행과 기록
class _LogParts:
    """VM 로그를 주기마다 새 이름의 조각으로 Drive 에 게시한다(앞 조각을 고치지 않는다).

    게시가 실패하면 학습을 계속하고 다음 주기에 같은 위치부터 다시 게시한다.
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
    """승인 URL에서 VM 로컬로 내려받아 SHA-256과 바이트 수를 대조한다.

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


def _wait_child(proc, streams, log_sync_s, stop_marker=None, on_tick=None):
    import signal
    import time

    next_sync = time.monotonic() + log_sync_s
    while True:
        if on_tick is not None:
            on_tick()
        if stop_marker is not None and stop_marker.is_file():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            return proc.returncode, True
        wait = (
            log_sync_s
            if stop_marker is None and on_tick is None
            else min(10, max(0.01, next_sync - time.monotonic()))
        )
        try:
            return proc.wait(timeout=wait), False
        except subprocess.TimeoutExpired:
            if time.monotonic() >= next_sync:
                for stream in streams:
                    stream.flush()
                next_sync = time.monotonic() + log_sync_s


def _copy_redacted(source, target, drive_work):
    from training.e02_colab import redact_mount

    for raw in iter(source.readline, b""):
        target.write(redact_mount(raw.decode(errors="replace"), drive_work).encode())
        target.flush()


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
    cache_images: bool = False,
    e02_campaign: str | None = None,
    on_round_commit=None,
) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from training.e02_colab import (
        epoch20_check,
        publish_parallel_stop,
        redact_mount,
        shared_stop_marker,
        validate_training_session,
    )

    drive_work, vm_root, code_dir = Path(drive_work), Path(vm_root), Path(code_dir)
    verify_code_dir(drive_work / "code" / f"{code_commit}.tar", code_sha256, code_dir)
    config_paths = [str(code_dir / c) for c in configs]
    cfg = load_config(config_paths, overrides)
    e02 = cfg.experiment == "E02"
    env = env_record()
    stop_marker = (
        shared_stop_marker(drive_work, e02_campaign, run_id) if e02 and e02_campaign else None
    )
    halted = {"status": "stopped_epoch20", "run_id": run_id, "gpu": env["gpu"]}
    if stop_marker is not None and stop_marker.is_file():
        return halted
    check = (
        validate_training_session(cfg, env, drive_work, run_id, stop_after_round) if e02 else None
    )
    smoke = mount_smoke(drive_work)
    if not smoke["ok"]:
        raise OSError("Drive 마운트 smoke 실패(다시 읽은 해시 불일치)")
    if e02:
        smoke["path"] = Path(smoke["path"]).relative_to(drive_work).as_posix()
    colab_dir = drive_work / "runs" / run_id / "colab"
    stamp = _stamp()
    record = {**env, "code_commit": code_commit, "code_sha256": code_sha256, "smoke": smoke}
    if check:
        record["epoch20_validation"] = check
    publish_bytes(pretty_json_bytes(record), colab_dir, f"env_{stamp}.json", exclusive=True)
    imported = stage_subset(drive_work, subset_id, vm_root, approval)
    if stop_marker is not None and stop_marker.is_file():
        return halted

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
    if cache_images:
        cmd += ["--cache-images"]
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
        if e02:
            with (
                subprocess.Popen(
                    cmd,
                    cwd=code_dir,
                    env=env_vars,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=stop_marker is not None,
                ) as proc,
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                readers = [
                    pool.submit(_copy_redacted, source, target, drive_work)
                    for source, target in ((proc.stdout, out), (proc.stderr, log))
                ]
                code, stopped = _wait_child(proc, streams, log_sync_s, stop_marker, on_round_commit)
                for reader in readers:
                    reader.result()
        else:
            with subprocess.Popen(cmd, cwd=code_dir, env=env_vars, stdout=out, stderr=log) as proc:
                code, stopped = _wait_child(proc, streams, log_sync_s)
    for s in streams:
        s.flush()
    if on_round_commit is not None:
        on_round_commit()
    if stopped:
        publish_bytes(pretty_json_bytes(halted), colab_dir, f"stopped_{stamp}.json", exclusive=True)
        return halted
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
    if e02:
        result["log_sync_errors"] = [redact_mount(e, drive_work) for e in result["log_sync_errors"]]
    if stop_after_round:  # 지정한 라운드에서 중단하면 마지막 라운드 지표를 보고한다.
        name = f"metrics_round_{summary['rounds_done']:04d}.json"
        m = json.loads((drive_work / "runs" / run_id / name).read_text())
        keys = ("round", "peak_memory", "segment", "counters", "extra")
        if e02:
            keys += ("epochs_done", "val")
        result["dry_run"] = {k: m.get(k) for k in keys}
        if e02 and cfg.arm == "pooled" and cfg.seed == 0 and m["epochs_done"] == 20:
            validation = epoch20_check(drive_work, run_id)
            result["epoch20_validation"] = validation
            if stop_marker is not None and not validation["passed"]:
                pub = publish_parallel_stop(stop_marker, run_id, validation)
                result["status"] = "stopped_epoch20"
                result["parallel_stop_sha256"] = pub.sha256
    return result


def record_cost(
    drive_work: Path, run_id: str, phase: str, compute_units: float, note: str = ""
) -> Path:
    """Colab 화면에서 확인한 compute unit 잔량을 사람이 기록한다. 자동 조회와 단가는 다루지 않는다."""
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
    ap = argparse.ArgumentParser(description="Colab 진입점")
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
    r.add_argument("--cache-images", action="store_true")
    r.add_argument("--e02-campaign")
    r.add_argument("--log-sync-s", type=float, default=LOG_SYNC_S)
    w = sub.add_parser("fetch-weights")
    w.add_argument("--arch", choices=sorted(PRETRAINED), required=True)
    w.add_argument("--dst-dir", type=Path, required=True)
    g = sub.add_parser("stage")  # 최종 평가 노트북: 서브셋만 VM 로 준비(학습 하위 프로세스 없음)
    g.add_argument("--drive-work", type=Path, required=True)
    g.add_argument("--vm-root", type=Path, required=True)
    g.add_argument("--subset-id", required=True)
    g.add_argument("--approval", type=Path)
    k = sub.add_parser("smoke")  # 마운트 smoke + 원장 smoke
    k.add_argument("--drive-work", type=Path, required=True)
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
    elif a.cmd == "stage":
        print(stage_subset(a.drive_work, a.subset_id, a.vm_root, a.approval).root)
    elif a.cmd == "smoke":
        out = {"mount": mount_smoke(a.drive_work), "ledger": ledger_smoke(a.drive_work)}
        print(json.dumps(out, ensure_ascii=False))
        if not (out["mount"]["ok"] and out["ledger"]["ok"]):
            sys.exit(1)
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
            cache_images=a.cache_images,
            e02_campaign=a.e02_campaign,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

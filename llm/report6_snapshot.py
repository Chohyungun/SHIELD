"""Select or receive the Report 6 model in the authorized Colab runtime."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

from llm.approval import GateError, _receive_file, _verify_file, load_approval, write_new_json
from llm.report6 import MODEL_ID, MODEL_REVISION

MODEL_HOME = Path("/content/hf")
WORK_BYTES = 20 * 1024**3


def approved_files(root: Path, approval: dict) -> dict:
    files = {}
    for item in approval["files"]:
        path = root / item["path"]
        if path.resolve() != path:
            raise GateError(f"스냅샷 심볼릭 링크: {item['path']}")
        sha = _verify_file(path, item)
        files[item["path"]] = {"bytes": item["bytes"], "sha256": sha,
                               "git_blob_sha1": item["git_blob_sha1"]}
    return files


def select_snapshot(preferred: Path, approval: dict, approval_sha256: str, *,
                    deadline: float, reuse_only: bool = False) -> tuple[Path, dict]:
    if sys.platform != "linux" or not os.environ.get("COLAB_RELEASE_TAG"):
        raise GateError("SFT 스냅샷은 Colab에서만 선택할 수 있습니다")
    if ((approval["model_id"], approval["revision"]) != (MODEL_ID, MODEL_REVISION)
            or preferred.parent != MODEL_HOME or MODEL_HOME.resolve() != MODEL_HOME):
        raise GateError("고정 Qwen3.5 승인과 /content/hf 직속 경로 필요")

    def check_time():
        if monotonic() >= deadline:
            raise GateError("스냅샷 선택 중 배정 시간 종료")

    def receipt(root: Path, files: dict, selection: str) -> dict:
        return {"model_id": MODEL_ID, "revision": MODEL_REVISION, "approval_sha256": approval_sha256,
                "snapshot": str(root), "selection": selection, "files": files,
                "verified_at": datetime.now(UTC).isoformat()}

    MODEL_HOME.mkdir(exist_ok=True)
    stem = f"qwen3.5-2b-{MODEL_REVISION}"
    lock = MODEL_HOME / f".{stem}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_NOFOLLOW | os.O_RDONLY, 0o600)
    try:
        while True:
            check_time()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sleep(0.5)
            else:
                break
        check_time()
        candidates = list(dict.fromkeys([preferred, MODEL_HOME / stem, *sorted(MODEL_HOME.glob(f"{stem}[-_.]*"))]))
        for candidate in candidates:
            if candidate.is_symlink() or not candidate.is_dir():
                continue
            try:
                verified = approved_files(candidate, approval)
            except (GateError, OSError, RuntimeError) as exc:
                print(f"L1_SNAPSHOT_REJECTED {candidate.name} {exc}", flush=True)
                continue
            check_time()
            return candidate, receipt(candidate, verified, "reused")

        if reuse_only:
            raise GateError("크기·SHA-256·blob SHA-1이 일치하는 기존 Qwen 스냅샷이 없습니다")
        if shutil.disk_usage(MODEL_HOME).free < WORK_BYTES + approval["total_bytes"]:
            raise GateError("원본 수신 후 Colab 변환에 필요한 20 GiB를 확보할 수 없음")
        root = Path(tempfile.mkdtemp(prefix=f"{stem}-fresh-", dir=MODEL_HOME))
        files = {}
        for item in approval["files"]:
            check_time()
            sha = _receive_file(root, approval, item, check_time=check_time)
            files[item["path"]] = {"bytes": item["bytes"], "sha256": sha,
                                   "git_blob_sha1": item["git_blob_sha1"]}
        result = receipt(root, files, "downloaded")
        write_new_json(root / "RECEIPT.json", result)
        return root, result
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--reuse-only", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists() or not args.receipt.parent.resolve().is_relative_to(Path("/content")):
        raise GateError("새 Colab 실행 폴더의 receipt 경로 필요")
    approval = load_approval(args.approval, args.sha256)
    preferred = MODEL_HOME / f"qwen3.5-2b-{MODEL_REVISION}"
    root, receipt = select_snapshot(preferred, approval, args.sha256, deadline=monotonic() + 1800,
                                    reuse_only=args.reuse_only)
    write_new_json(args.receipt, receipt)
    print(f"L1_SNAPSHOT {receipt['selection']} {root}", flush=True)


if __name__ == "__main__":
    main()

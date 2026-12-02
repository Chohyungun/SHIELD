"""Explicit Colab-only download and approval pins for public s/m COCO assets."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from training.e02_augment import local_cache_dir
from training.hashing import pretty_json_bytes, sha256_file
from training.store import find_complete, publish_bytes

ASSETS = ("yolo11s", "yolo11m")
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
PIN_FILE = "e02v2_pretrained_20261129.json"


def receipt_status(work, arch, sha, size):
    status = work / "e02v2" / "status"
    name = f"pretrained_{arch}.json"
    current = find_complete(status, name)
    if current is not None:
        doc = json.loads(current.path.read_bytes())
        if (doc["sha256"], doc["bytes"]) != (sha, size):
            raise ValueError("Downloaded public asset differs from its first receipt")
        return current
    return publish_bytes(
        pretty_json_bytes(
            {
                "arch": arch,
                "sha256": sha,
                "bytes": size,
                "source": f"{RELEASE}/{arch}.pt",
                "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        ),
        status,
        name,
        exclusive=True,
    )


def reviewed_pin(work, arch):
    if arch not in ASSETS:
        raise ValueError("Unapproved pretrained architecture")
    path = work / "approvals" / PIN_FILE
    if not path.is_file():
        raise ValueError(f"Missing reviewed public weight pins: {PIN_FILE}")
    row = json.loads(path.read_bytes()).get(arch, {})
    digest, size = row.get("sha256"), row.get("bytes")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid approved weight sha256")
    if type(size) is not int or size <= 0:
        raise ValueError("Invalid approved weight length")
    receipt = find_complete(work / "e02v2" / "status", f"pretrained_{arch}.json")
    if receipt is None:
        raise ValueError("Missing first-download receipt")
    original = json.loads(receipt.path.read_bytes())
    if (original.get("sha256"), original.get("bytes")) != (digest, size):
        raise ValueError("Approved pin differs from the first-download receipt")
    return digest, size


def require_pin(work, local_file, arch):
    digest, size = reviewed_pin(work, arch)
    if local_file.stat().st_size != size or sha256_file(local_file) != digest:
        raise ValueError("VM weight file differs from the reviewed pin")
    return digest, size


def fetch(arch, vm_root, work, *, opener=urllib.request.urlopen):
    if arch not in ASSETS:
        raise ValueError("Unapproved pretrained architecture")
    # Reuse the mount-aware Colab path guard without changing legacy cache naming.
    directory = local_cache_dir(vm_root, True).parent / "weights"
    local_cache_dir(directory, True)
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / f"{arch}.pt"
    if not dst.exists():
        receipt = find_complete(work / "e02v2" / "status", f"pretrained_{arch}.json")
        if receipt is not None and not (work / "approvals" / PIN_FILE).is_file():
            raise ValueError(f"Missing reviewed public weight pins: {PIN_FILE}")
        url = f"{RELEASE}/{arch}.pt"
        from tempfile import NamedTemporaryFile

        with (
            opener(url, timeout=120) as response,
            NamedTemporaryFile(dir=directory, delete=False) as file,
        ):
            shutil.copyfileobj(response, file, length=1 << 20)
        Path(file.name).rename(dst)
    size, digest = dst.stat().st_size, sha256_file(dst)
    if size <= 0:
        raise ValueError("Empty public weight download")
    if (work / "approvals" / PIN_FILE).is_file():
        require_pin(work, dst, arch)
    pub = receipt_status(work, arch, digest, size)
    return {"arch": arch, "sha256": digest, "bytes": size, "receipt_sha256": pub.sha256}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch",))
    parser.add_argument("--arch", required=True, choices=ASSETS)
    parser.add_argument("--vm-root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    a = parser.parse_args(argv)
    from training.e02_colab import redact_mount

    try:
        print(json.dumps(fetch(a.arch, a.vm_root, a.work)))
    except (OSError, ValueError) as exc:
        parser.exit(
            1, redact_mount(str(exc), a.work).replace(str(a.work.parent), "<drive-project>") + "\n"
        )


if __name__ == "__main__":
    main()

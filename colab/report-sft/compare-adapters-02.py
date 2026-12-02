"""Compare adapter methods in a Colab L4 runtime."""

import hashlib
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

SOURCE_NAME = "L1g_SOURCE_b05b60b.zip"
SOURCE_SHA = "17b58edbd41804c907ab79f74adffaff628e4451f01411981d3c826eca6561b3"
SOURCE_COMMIT = "b05b60b70f7ec2c787936ec0fc0a842ff9e3c898"
MANIFEST_SHA = "16b5aae07b060641d3abc8fca4579758ce0dd9de30416c824388ff65b6923b90"
DATA_NAME = "L1f_FORMAL_DATA_20261130.zip"
DATA_SHA = "da38b340e1ab1843a3563f670cc36ee7389be31900de27b669f8f38aa3c009ca"
CONTENT = Path("/content")
DRIVE = CONTENT / "drive"
INPUTS = DRIVE / "<DRIVE_WORK_RELATIVE>/llm/l1/inputs"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wait_for_inputs(root, pins, *, limit=25 * 60):
    deadline = time.monotonic() + limit
    while True:
        pending = []
        for name, expected in pins.items():
            file = root / name
            try:
                if not file.is_file() or file.is_symlink() or fingerprint(file) != expected:
                    pending.append(name)
            except OSError:
                pending.append(name)
        if not pending:
            for name, expected in pins.items():
                print(f"INPUT_SHA {name} {expected}", flush=True)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("25분 내 Drive 입력 SHA 확인 실패: " + ", ".join(pending))
        print(f"L1G_WAIT_INPUTS remaining={int(remaining)}s files=" + ", ".join(pending), flush=True)
        time.sleep(min(15, remaining))


def extract_source(archive, target):
    with zipfile.ZipFile(archive) as package:
        files = package.infolist()
        names = set()
        for item in files:
            path = PurePosixPath(item.filename)
            if (not path.parts or path.is_absolute() or ".." in path.parts or str(path) != item.filename
                    or item.is_dir() or item.filename in names or stat.S_ISLNK(item.external_attr >> 16)
                    or "sealed" in item.filename.casefold() or "\\" in item.filename):
                raise RuntimeError(f"허용하지 않는 소스 ZIP 항목: {item.filename}")
            names.add(item.filename)
        target.mkdir()
        for item in files:
            destination = target / item.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    if (target / "SOURCE_COMMIT").read_text().strip() != SOURCE_COMMIT:
        raise RuntimeError("고정 학습 소스 커밋과 다름")
    if fingerprint(target / "configs/llm/report6_cell_inputs.sha256") != MANIFEST_SHA:
        raise RuntimeError("고정 학습 소스 지문 목록과 다름")


def main():
    if not (CONTENT.is_dir() and sys.platform == "linux" and os.environ.get("COLAB_RELEASE_TAG")):
        raise RuntimeError("aa Colab 런타임이 필요함")
    if not (DRIVE / "MyDrive").is_dir():
        from google.colab import drive

        drive.mount(str(DRIVE), force_remount=False)
    os.umask(0o077)
    wait_for_inputs(INPUTS, {SOURCE_NAME: SOURCE_SHA, DATA_NAME: DATA_SHA})
    root = Path(tempfile.mkdtemp(dir=CONTENT, prefix="nova508-l1g-cell-"))
    source = root / "source"
    # Workers use verified local copies in case Drive sync changes the originals.
    for name, expected in ((SOURCE_NAME, SOURCE_SHA), (DATA_NAME, DATA_SHA)):
        target = root / name
        with (INPUTS / name).open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if fingerprint(target) != expected:
            raise RuntimeError(f"스테이징 중 Drive 자산 변경: {name}")
    extract_source(root / SOURCE_NAME, source)
    # For the separate adapter, targets.log records how many LoRA targets match the Q4 base.
    command = [sys.executable, "-u", "-m", "llm.report6_ablation_colab",
               "--data-archive", str(root / DATA_NAME), "--project", str(INPUTS.parent),
               "--source-manifest-sha", MANIFEST_SHA, "--source-commit", SOURCE_COMMIT]
    with subprocess.Popen(command, cwd=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as child:
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
        except KeyboardInterrupt:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.terminate()
            raise
        status = child.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


if __name__ == "__main__":
    main()

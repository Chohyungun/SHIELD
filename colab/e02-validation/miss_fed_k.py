# Use an idle runtime after running the fourth code cell in ../e02-training/fedavg-11s-640.ipynb.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

CODE_COMMIT = "8562f931c515e65dc70cee00ea7b7d564952e4c2"
CODE_SHA256 = "1ac5c51a198fbe7c6b691eb08d32e8ee5d065584d5e7fae391b234645ffd6086"
FAMILY = "demo_interim_fedavg"
RUN_TAG = "k"


def _inspect_missed_boxes():
    used = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).split()[0])
    if used >= 2000:
        raise RuntimeError(f"GPU memory still in use (MiB): {used}")
    archive_path = work / "code" / f"{CODE_COMMIT}.tar"
    code = vm / "code" / CODE_COMMIT
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != CODE_SHA256:
        raise ValueError("snapshot SHA-256 differs")
    with TemporaryDirectory(dir=vm) as boot:
        with tarfile.open(archive_path) as archive:
            archive.extractall(boot, filter="data")
        sys.path.insert(0, boot)
        try:
            from training.colab_entry import extract_code, verify_code_dir

            extract_code(archive_path, CODE_SHA256, code)
            verify_code_dir(archive_path, CODE_SHA256, code)
        finally:
            sys.path.remove(boot)
    result = subprocess.run(
        [sys.executable, "-m", "training.e02v2_demo_misses",
         "--work", str(work), "--vm", str(vm), "--code", str(code),
         "--family", FAMILY, "--run-tag", RUN_TAG],
        cwd=code,
        env=environment,
        capture_output=True,
        text=True,
        timeout=2400,
    )
    if result.returncode:
        tail = " / ".join(result.stderr.strip().splitlines()[-4:])
        raise RuntimeError(f"exit {result.returncode}: {tail[-450:]}")
    lines = [line for line in result.stdout.splitlines() if line.startswith("MISS")]
    if not lines or lines[-1] != f"MISS_DONE {FAMILY} {RUN_TAG}":
        raise RuntimeError("Missing successful MISS_DONE marker")
    print("\n".join(lines), flush=True)


try:
    _inspect_missed_boxes()
except Exception as exc:
    base = str(globals().get("work", "/content/drive/MyDrive"))
    text = " ".join(str(exc).splitlines()).replace(base, "<work>")
    print(f"MISS_ERR {FAMILY} {RUN_TAG} {type(exc).__name__}: {text[-450:]}", flush=True)

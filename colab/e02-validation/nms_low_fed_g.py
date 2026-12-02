# Use an idle runtime after running the fourth code cell in ../e02-training/fedavg-11s-640.ipynb.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib
import json
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

CODE_COMMIT = "1f4d5ffc92ac909b8019fef69a1511820c050baa"
CODE_SHA256 = "29ab9479a798771f98266941ce1654527510c466bb3a22517829ca7c34b505e6"
FAMILY = "demo_interim_fedavg"
RUN_TAG = "g"


def _run_validation_diagnostic():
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
        raise ValueError("N24a snapshot SHA-256 differs")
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
        [sys.executable, "-m", "training.e02v2_demo_core_misses", "nms-low-grid",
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
    lines = [line for line in result.stdout.splitlines() if line.startswith("NMS_LOW_GRID")]
    if not lines or lines[-1] != f"NMS_LOW_GRID_DONE {FAMILY} {RUN_TAG}":
        raise RuntimeError("Missing successful NMS_LOW_GRID_DONE marker")
    reference_line = next(line for line in lines if line.startswith("NMS_LOW_GRID_REFERENCE "))
    reference = json.loads(reference_line.split(" ", 1)[1])
    if tuple(reference[key] for key in ("tp", "fp", "fn")) != (535, 212, 98):
        raise ValueError(f"FedAvg g baseline differs from 535/212/98: {reference}")
    print("\n".join(lines), flush=True)


try:
    _run_validation_diagnostic()
except Exception as exc:
    base = str(globals().get("work", "/content/drive/MyDrive"))
    text = " ".join(str(exc).splitlines()).replace(base, "<work>")
    print(f"NMS_LOW_GRID_ERR {FAMILY} {RUN_TAG} {type(exc).__name__}: {text[-450:]}", flush=True)

# Use an idle runtime after running the fourth code cell in pooled-11s-640.ipynb.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

CODE_COMMIT = "8562f931c515e65dc70cee00ea7b7d564952e4c2"
CODE_SHA256 = "1ac5c51a198fbe7c6b691eb08d32e8ee5d065584d5e7fae391b234645ffd6086"
RUN_TAG = "n"
ARCH = "yolo11s"
INPUT_SIZE = 640
PRECISION = "amp_bf16"
MOSAIC = 1.0
OFF_EPOCHS = 40
LOSS_BOX = 10.0
TIME_LIMIT_HOURS = 3.0
NUM_WORKERS = 8

used = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    text=True, timeout=15,
).split()[0])
if used >= 2000:
    raise RuntimeError(f"GPU memory still in use (MiB): {used}")

archive_path = work / "code" / f"{CODE_COMMIT}.tar"
code = vm / "code" / CODE_COMMIT
if hashlib.sha256(archive_path.read_bytes()).hexdigest() != CODE_SHA256:
    raise ValueError("실행 설정 snapshot SHA-256 differs")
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


def _run_n(module, *args):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        cwd=code,
        env=environment,
        check=True,
    )


args_n = [
    "--work", work, "--vm", vm, "--code", code, "--commit", CODE_COMMIT,
    "--run-tag", RUN_TAG, "--arch", ARCH, "--imgsz", INPUT_SIZE,
    "--precision", PRECISION, "--mosaic", MOSAIC, "--mosaic-off-epochs", OFF_EPOCHS,
    "--loss-box", LOSS_BOX, "--time-limit-hours", TIME_LIMIT_HOURS, "--num-workers", NUM_WORKERS,
]
_run_n("training.e02v2_demo", "plan", *args_n)
_run_n("training.e02v2_weights", "fetch", "--arch", ARCH, "--vm-root", vm, "--work", work)
print("DEMO_START", RUN_TAG, ARCH, INPUT_SIZE, PRECISION, "mosaic", MOSAIC,
      "off", OFF_EPOCHS, "loss_box", LOSS_BOX, flush=True)
_run_n("training.e02v2_demo", "run", *args_n)
_run_n("training.e02v2_demo_diagnosis", "--work", work, "--vm", vm, "--code", code,
       "--family", "demo_interim", "--run-tag", RUN_TAG)
print("DEMO_DONE", RUN_TAG, flush=True)

# Run after the fourth code cell in pooled-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

used = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    text=True, timeout=15,
).split()[0])
if used >= 2000:
    raise RuntimeError(f"GPU memory still in use (MiB): {used}")

C = {"code_commit": "7efad2b67cefe96087b3a205d844acfeaee51f7e",
     "code_sha256": "1546646d271512fbddeecf469716cb8f778743ffc94d957d6e747a4df62c998f",
     "run_tag": "scale075", "time_limit_hours": 3.0, "num_workers": 8,
     "arch": "yolo11s", "imgsz": 640, "precision": "amp_bf16", "mosaic": 1.0, "mosaic_off_epochs": 40, "scale_min": 0.75}
tar_c = work / "code" / (C["code_commit"] + ".tar")
code_c = vm / "code" / C["code_commit"]
if hashlib.sha256(tar_c.read_bytes()).hexdigest() != C["code_sha256"]:
    raise ValueError("Snapshot SHA-256 differs")
with TemporaryDirectory(dir=vm) as boot:
    with tarfile.open(tar_c) as archive:
        archive.extractall(boot, filter="data")
    sys.path.insert(0, boot)
    try:
        from training.colab_entry import extract_code, verify_code_dir
        if not code_c.exists():
            extract_code(tar_c, C["code_sha256"], code_c)
        verify_code_dir(tar_c, C["code_sha256"], code_c)
    finally:
        sys.path.remove(boot)

def run_c(module, *args, timeout=None, capture_output=False):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        cwd=code_c, env=environment, check=True, timeout=timeout,
        capture_output=capture_output, text=True,
    )

A = ["--work", work, "--vm", vm, "--code", code_c, "--commit", C["code_commit"], "--run-tag", C["run_tag"],
     "--time-limit-hours", C["time_limit_hours"], "--num-workers", C["num_workers"],
     "--arch", C["arch"], "--imgsz", C["imgsz"], "--precision", C["precision"],
     "--mosaic", C["mosaic"], "--mosaic-off-epochs", C["mosaic_off_epochs"],
     "--scale-min", C["scale_min"]]
run_c("training.e02v2_demo", "plan", *A)
run_c("training.e02v2_weights", "fetch", "--arch", C["arch"], "--vm-root", vm, "--work", work)
print("DEMO_START", C["run_tag"], C["arch"], C["imgsz"], C["precision"], "mosaic", C["mosaic"], "off", C["mosaic_off_epochs"], "scale_min", C["scale_min"], flush=True)
run_c("training.e02v2_demo", "run", *A)
try:
    run_c("training.e02v2_demo_diagnosis", "--work", work, "--vm", vm, "--code", code_c,
          "--family", "demo_interim", "--run-tag", C["run_tag"], timeout=2400, capture_output=True)
except Exception as exc:
    detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
    message = " ".join((detail or str(exc)).replace(str(work), "<work>").splitlines())
    print(f"DIAG_ERR demo_interim {C['run_tag']} {type(exc).__name__}: {message[-300:]}", flush=True)
print("DEMO_DONE", C["run_tag"], flush=True)

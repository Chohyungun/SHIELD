# Run after the fourth code cell in pooled-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.split()[0])
assert used < 2000, ("GPU memory still in use (MiB)", used)

C = {"code_commit": "b62de00c148f7fbb17e46587382a51200e08aa34",
     "code_sha256": "f2dcd2aedf70201c9e8165078ed98b85b7617c642f3b9a21462fe1968fa25eaf",
     "run_tag": "m", "time_limit_hours": 3.0, "num_workers": 8,
     "arch": "yolo11s", "imgsz": 640, "precision": "amp_bf16", "mosaic": 0.0, "mosaic_off_epochs": 10}
tar_c = work / "code" / (C["code_commit"] + ".tar")
code_c = vm / "code" / C["code_commit"]
assert hashlib.sha256(tar_c.read_bytes()).hexdigest() == C["code_sha256"], "snapshot sha"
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

def run_c(module, *args):
    r = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=code_c, env=environment, text=True)
    assert r.returncode == 0, (module, r.returncode)

A = ["--work", work, "--vm", vm, "--code", code_c, "--commit", C["code_commit"], "--run-tag", C["run_tag"],
     "--time-limit-hours", C["time_limit_hours"], "--num-workers", C["num_workers"],
     "--arch", C["arch"], "--imgsz", C["imgsz"], "--precision", C["precision"],
     "--mosaic", C["mosaic"], "--mosaic-off-epochs", C["mosaic_off_epochs"]]
run_c("training.e02v2_demo", "plan", *A)
run_c("training.e02v2_weights", "fetch", "--arch", C["arch"], "--vm-root", vm, "--work", work)
print("DEMO_START", C["run_tag"], C["arch"], C["imgsz"], C["precision"], "mosaic", C["mosaic"], "off", C["mosaic_off_epochs"])
run_c("training.e02v2_demo", "run", *A)
run_c("training.e02v2_demo_diagnosis", "--work", work, "--vm", vm, "--code", code_c,
      "--family", "demo_interim", "--run-tag", C["run_tag"])
print("DEMO_DONE", C["run_tag"])

# Run after the fourth code cell in fedavg-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.split()[0])
assert used < 2000, ("GPU memory still in use (MiB)", used)

C = {"code_commit": "e935789f62fbf837848fb5133e31be2bb6fa8185",
     "code_sha256": "13c7f2c979aa3918fdc45c4648e3b3efe037a11695036c0622015bf8c5d55592",
     "run_tag": "g", "time_limit_hours": 4.0, "num_workers": 8,
     "arch": "yolo11s", "imgsz": 640, "precision": "amp_bf16", "mosaic": 1.0, "mosaic_off_epochs": 40}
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
run_c("training.e02v2_demo_fedavg", "plan", *A)
run_c("training.e02v2_weights", "fetch", "--arch", C["arch"], "--vm-root", vm, "--work", work)
print("DEMO_START fedavg", C["run_tag"], C["arch"], C["imgsz"], C["precision"], "mosaic", C["mosaic"], "off", C["mosaic_off_epochs"])
run_c("training.e02v2_demo_fedavg", "run", *A)
run_c("training.e02v2_demo_diagnosis", "--work", work, "--vm", vm, "--code", code_c,
      "--family", "demo_interim_fedavg", "--run-tag", C["run_tag"])
print("DEMO_DONE fedavg", C["run_tag"])

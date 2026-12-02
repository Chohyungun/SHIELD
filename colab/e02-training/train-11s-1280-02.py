# Run after the fourth code cell in pooled-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

C = {"code_commit": "184a770262bed210538f5cc212dbd97f78aabd46",
     "code_sha256": "1771cdf8c3dd423949b15fa48326f786b6d409623157bad8f00a1392c0b8c01b",
     "run_tag": "e", "time_limit_hours": 6.0, "num_workers": 8,
     "arch": "yolo11s", "imgsz": 1280, "precision": "amp_bf16"}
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
     "--arch", C["arch"], "--imgsz", C["imgsz"], "--precision", C["precision"]]
run_c("training.e02v2_demo", "plan", *A)
run_c("training.e02v2_weights", "fetch", "--arch", C["arch"], "--vm-root", vm, "--work", work)
print("DEMO_START", C["run_tag"], C["arch"], C["imgsz"], C["precision"])
run_c("training.e02v2_demo", "run", *A)
run_c("training.e02v2_demo_diagnosis", "--work", work, "--vm", vm, "--code", code_c,
      "--family", "demo_interim", "--run-tag", C["run_tag"])
print("DEMO_DONE", C["run_tag"])

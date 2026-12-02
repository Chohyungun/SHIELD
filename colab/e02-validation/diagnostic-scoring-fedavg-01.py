# Run after the fourth code cell in ../e02-training/fedavg-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder.
# It sets vm to local scratch storage.
import hashlib, os, subprocess, sys
TOOL = work / "e02v2" / "demo_nb_b" / "demo_diagnosis_val.py"
assert hashlib.sha256(TOOL.read_bytes()).hexdigest() == "b9bc246df2078a4ff493fc25beb39fa921b300ef2e3da42063e73f25e7b1566f", "tool sha"
env = dict(globals().get("environment") or os.environ)
r = subprocess.run(
    [sys.executable, str(TOOL), "--work", str(work), "--vm", str(vm), "--code", str(code),
     "--family", "demo_interim_fedavg", "--run-tag", "b"],
    cwd=str(code), env=env, text=True, capture_output=True,
)
print(r.stdout[-2000:])
print(r.stderr[-3000:])
assert r.returncode == 0, r.returncode
print("DIAG_DONE demo_interim_fedavg")

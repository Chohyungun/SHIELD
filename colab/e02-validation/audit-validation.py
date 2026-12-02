# Run after the fourth code cell in ../e02-training/pooled-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
# This audit uses the CPU.
import hashlib
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

CODE_COMMIT = "8bc8dad4bcbde228b34db48e9c8967c682e9736c"
CODE_SHA256 = "2490b35266d66de552cc45d3e82ba820661033c0d6e096074b40ec8cefbb914b"


def _audit_gt_overlap():
    tar_path = work / "code" / f"{CODE_COMMIT}.tar"
    code = vm / "code" / CODE_COMMIT
    if hashlib.sha256(tar_path.read_bytes()).hexdigest() != CODE_SHA256:
        raise ValueError("실행 설정 snapshot SHA-256 differs")
    with TemporaryDirectory(dir=vm) as boot:
        with tarfile.open(tar_path) as archive:
            archive.extractall(boot, filter="data")
        sys.path.insert(0, boot)
        try:
            from training.colab_entry import extract_code, verify_code_dir

            extract_code(tar_path, CODE_SHA256, code)
            verify_code_dir(tar_path, CODE_SHA256, code)
        finally:
            sys.path.remove(boot)
    result = subprocess.run(
        [sys.executable, "-m", "training.e02v2_gt_overlap", "--work", str(work)],
        cwd=code,
        env={**environment, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = " / ".join(result.stderr.replace(str(work), "<work>").strip().splitlines()[-3:])
        raise RuntimeError(f"exit {result.returncode}: {detail[-450:]}")
    print(result.stdout.strip(), flush=True)


try:
    _audit_gt_overlap()
except Exception as exc:
    detail = " ".join(str(exc).splitlines()).replace("/content/drive/MyDrive", "<drive>")
    print(f"AUDIT_ERR {type(exc).__name__}: {detail[-450:]}", flush=True)

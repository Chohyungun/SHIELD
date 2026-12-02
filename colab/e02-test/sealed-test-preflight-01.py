# Keep the E02 training notebook runtime with Drive mounted. Its fourth code
# cell sets work to the mounted work folder, vm to local scratch, and
# environment to the worker process environment.
import hashlib
import io
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

TEST_RUN = None
TEST_RUN_COMMIT = "96c0d1835086495c0d4c73e1007ee3f08b83e24e"
TEST_RUN_ZIP_SHA256 = "a17681998eeecdc03effb1c8d31ff0248d4da49897ad96d10d845143c3d7f859"
TEST_RUN_TAR_SHA256 = "a363565116f43185db59f78f678c6a2099300561c714da9bf536a0f23f9bad54"
TEST_RUN_APPROVAL = "e02v2_demo_test_once_20261130"


def test_run_sha(data):
    return hashlib.sha256(data).hexdigest()


def test_run_wait(path, expected, *, now=time.monotonic, sleep=time.sleep):
    deadline = now() + 25 * 60
    print(f"TEST_RUN_WAIT {path.name} up to 25 minutes", flush=True)
    while True:
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            detail = "file not visible"
        else:
            if test_run_sha(payload) == expected:
                return payload
            detail = "SHA-256 differs"
        remaining = deadline - now()
        if remaining <= 0:
            raise TimeoutError(f"{path.name}: {detail}")
        sleep(min(10, remaining))


def test_run_setup(work_root, vm_root, env):
    gpu_row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()[0]
    gpu, used = gpu_row.rsplit(",", 1)
    if "L4" not in gpu.split():
        raise RuntimeError(f"TEST_RUN requires L4: {gpu}")
    if int(used) >= 2000:
        raise RuntimeError(f"GPU memory still in use (MiB): {used}")

    tar_name = f"{TEST_RUN_COMMIT}.tar"
    archive_path = work_root / "code" / "<TEST_INPUT_BUNDLE>"
    payload = test_run_wait(archive_path, TEST_RUN_ZIP_SHA256)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.namelist() != [tar_name]:
            raise ValueError("TEST_RUN ZIP inventory differs")
        archive_tar = archive.read(tar_name)
    if test_run_sha(archive_tar) != TEST_RUN_TAR_SHA256:
        raise ValueError("TEST_RUN tar SHA-256 differs")

    vm_root.mkdir(parents=True, exist_ok=True)
    code_dir = vm_root / "code" / TEST_RUN_COMMIT
    code_dir.parent.mkdir(parents=True, exist_ok=True)
    clean_env = dict(env)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONINSPECT"):
        clean_env.pop(key, None)
    with TemporaryDirectory(dir=vm_root) as temporary:
        boot = Path(temporary)
        tar_path = boot / tar_name
        tar_path.write_bytes(archive_tar)
        with tarfile.open(tar_path) as archive:
            archive.extractall(boot / "bootstrap", filter="data")
        script = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from training.colab_entry import extract_code, snapshot_manifest, verify_code_dir
archive, digest, destination, commit = sys.argv[1:]
if snapshot_manifest(Path(archive), digest)["commit"] != commit:
    raise ValueError("실행 설정 snapshot commit differs")
extract_code(Path(archive), digest, Path(destination))
verify_code_dir(Path(archive), digest, Path(destination))
"""
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                script,
                str(tar_path),
                TEST_RUN_TAR_SHA256,
                str(code_dir),
                TEST_RUN_COMMIT,
            ],
            cwd=boot / "bootstrap",
            env=clean_env,
            check=True,
            timeout=180,
        )
    print(f"TEST_RUN_SETUP_DONE {TEST_RUN_COMMIT} {gpu}", flush=True)
    return work_root, vm_root, code_dir, clean_env


def test_run_call(*args, timeout, capture_output=False):
    if TEST_RUN is None:
        raise RuntimeError("Run the TEST_RUN setup cell successfully first")
    _, _, code_dir, env = TEST_RUN
    result = subprocess.run(
        [sys.executable, "-m", "training.e02v2_demo_test_once", *map(str, args)],
        cwd=code_dir,
        env=env,
        check=True,
        timeout=timeout,
        capture_output=capture_output,
        text=True,
    )
    return result


TEST_RUN = test_run_setup(Path(work), Path(vm), environment)

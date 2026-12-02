# Keep the E02 training notebook runtime with Drive mounted. Its fourth code
# cell sets work to the mounted work folder, vm to local scratch, and
# environment to the worker process environment.
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

LOCAL_RUN = None
LOCAL_RUN_COMMIT = "68e1a8e6d1c5a8629cab995e2bbc803139d1de6f"
LOCAL_RUN_ZIP_SHA256 = "88d2a16ebcfdfd4df2bccc19027842bcb9586e19ae16f54b4eff20c142aaad62"
LOCAL_RUN_TAR_SHA256 = "ab491b3b3dae7ff167bcc8ec92e9a9b6120b0bf1b1aac7c50947dc09cbe9a380"
LOCAL_RUN_FAMILY = "demo_interim_local"
LOCAL_RUN_SILOS = ("s1", "s2", "s3")


def local_run_sha(data):
    return hashlib.sha256(data).hexdigest()


def local_run_wait(path, expected, *, now=time.monotonic, sleep=time.sleep):
    deadline = now() + 25 * 60
    print(f"LOCAL_WAIT {path.name} up to 25 minutes", flush=True)
    while True:
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            detail = "ZIP not visible"
        else:
            if local_run_sha(payload) == expected:
                return payload
            detail = "ZIP SHA-256 differs"
        remaining = deadline - now()
        if remaining <= 0:
            raise TimeoutError(f"{path.name}: {detail}")
        sleep(min(10, remaining))


def local_run_setup(work_root, vm_root, env):
    gpu_row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()[0]
    gpu, used = gpu_row.rsplit(",", 1)
    if "L4" not in gpu.split():
        raise RuntimeError(f"Local g comparison requires L4: {gpu}")
    if int(used) >= 2000:
        raise RuntimeError(f"GPU memory still in use (MiB): {used}")

    tar_name = f"{LOCAL_RUN_COMMIT}.tar"
    archive_path = work_root / "code" / "<LOCAL_INPUT_BUNDLE>"
    payload = local_run_wait(archive_path, LOCAL_RUN_ZIP_SHA256)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.namelist() != [tar_name]:
            raise ValueError("LOCAL_RUN ZIP inventory differs")
        archive_tar = archive.read(tar_name)
    if local_run_sha(archive_tar) != LOCAL_RUN_TAR_SHA256:
        raise ValueError("LOCAL_RUN tar SHA-256 differs")

    vm_root.mkdir(parents=True, exist_ok=True)
    code_dir = vm_root / "code" / LOCAL_RUN_COMMIT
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
    raise ValueError("LOCAL_RUN snapshot commit differs")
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
                LOCAL_RUN_TAR_SHA256,
                str(code_dir),
                LOCAL_RUN_COMMIT,
            ],
            cwd=boot / "bootstrap",
            env=clean_env,
            check=True,
            timeout=180,
        )
    print(f"LOCAL_SETUP_DONE {LOCAL_RUN_COMMIT} {gpu}", flush=True)
    return work_root, vm_root, code_dir, clean_env


def local_run_call(module, *args, timeout):
    if LOCAL_RUN is None:
        raise RuntimeError("Run the LOCAL_RUN setup cell successfully first")
    _, _, code_dir, env = LOCAL_RUN
    result = subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        cwd=code_dir,
        env=env,
        check=True,
        timeout=timeout,
    )
    return result


def local_run_error(exc):
    mounted = str(LOCAL_RUN[0]) if LOCAL_RUN else "/content/drive/MyDrive"
    return " ".join(str(exc).replace(mounted, "<work>").splitlines())[-400:]


def local_run_read_complete(silo):
    work_root, _, _, _ = LOCAL_RUN
    output = work_root / "e02v2" / LOCAL_RUN_FAMILY / f"local_{silo}"
    data = (output / "val_report.json").read_bytes()
    marker = json.loads((output / "val_report.json.complete.json").read_bytes())
    digest = local_run_sha(data)
    if marker != {"name": "val_report.json", "size": len(data), "sha256": digest}:
        raise ValueError("LOCAL_RUN Local completion receipt differs")
    report = json.loads(data)
    expected = {
        "code_commit": LOCAL_RUN_COMMIT,
        "silos": [silo],
        "run_tag": f"local_{silo}",
        "arch": "yolo11s",
        "input_wh": [640, 640],
        "precision_arg": "amp_bf16",
        "mosaic": 1.0,
        "mosaic_off_epochs": 40,
        "seed": 0,
        "rounds_done": 20,
        "local_epochs": 5,
        "val_images": 691,
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("LOCAL_RUN Local completion settings differ")
    return output, report, digest


LOCAL_RUN = local_run_setup(Path(work), Path(vm), environment)

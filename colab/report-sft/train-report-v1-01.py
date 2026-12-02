import hashlib
import subprocess
import sys
from pathlib import Path

drive_root = Path("/content/drive")
inputs = drive_root / "<DRIVE_WORK_RELATIVE>/llm/l1/inputs"
if not inputs.is_dir():
    from google.colab import drive

    drive.mount(str(drive_root), force_remount=False)

pins = {
    "L1f_FORMAL_SOURCE_059fc99.zip": "567914acafd2bd4f51f2159ee0fecf5603564af7f975220d6102caacf645ac59",
    "L1f_FORMAL_DATA_20261130.zip": "da38b340e1ab1843a3563f670cc36ee7389be31900de27b669f8f38aa3c009ca",
    "L1f_FORMAL_BOOTSTRAP.py": "a118fa315c01d7be05f32cd151c552834829399df9cb26533833b69136bebea9",
}
for name, expected in pins.items():
    entry = inputs / name
    if entry.is_symlink() or not entry.is_file():
        raise FileNotFoundError(entry)
    with entry.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 불일치: {name}")
    print(f"INPUT_SHA {name} {actual}", flush=True)

subprocess.run([sys.executable, str(inputs / "L1f_FORMAL_BOOTSTRAP.py")], check=True)

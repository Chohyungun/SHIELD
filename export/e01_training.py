"""9e24178 학습 코드의 바이트를 검증한 뒤 그대로 import한다."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from export.e01_common import sha256_file, strict_json

TRAINING_COMMIT = "9e24178b142c2b6a6658abb7b4797d7d4ab18391"
SCORER_SHA256 = "d20d943b9e767b56fe0bd272d55c19acaa3a4412775039c4557489497703f625"
PINS = Path(__file__).with_name("e01_training_pins.json")


def verify_training(root: Path) -> dict:
    root = Path(root).resolve()
    pins = strict_json(PINS.read_bytes())
    snapshot = strict_json((root / "SNAPSHOT.json").read_bytes())
    if pins["commit"] != TRAINING_COMMIT or snapshot.get("commit") != TRAINING_COMMIT:
        raise ValueError("training commit must be the frozen 9e24178")
    for rel, expected in pins["files"].items():
        p = root / rel
        if (p.is_symlink() or not p.resolve().is_relative_to(root)
                or not p.is_file() or sha256_file(p) != expected
                or snapshot.get("files", {}).get(rel) != expected):
            raise ValueError(f"frozen training code mismatch: {rel}")
    # 추가 Python 모듈이 검증된 패키지 내부 import를 가로채지 못한다.
    actual = {p.relative_to(root).as_posix() for p in (root / "training").rglob("*.py")}
    expected = {p for p in pins["files"] if p.startswith("training/") and p.endswith(".py")}
    if actual != expected:
        raise ValueError("unexpected or missing training Python modules")
    if pins["files"]["training/scoring.py"] != SCORER_SHA256:
        raise ValueError("scorer pin mismatch")
    return pins


def activate(root: Path):
    root = Path(root).resolve()
    verify_training(root)
    os.environ.update(YOLO_OFFLINE="1", YOLO_AUTOINSTALL="0", YOLO_VERBOSE="False")
    for name, mod in list(sys.modules.items()):
        if ((name == "training" or name.startswith("training."))
                and not Path(getattr(mod, "__file__", "")).resolve().is_relative_to(root)):
            raise ValueError("a different training package is already imported")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("training")

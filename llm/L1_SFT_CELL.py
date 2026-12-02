# ruff: noqa: N999
"""지정한 Colab 환경에서 Report6 학습을 시작한다.

L1 접두어는 이 학습 실행의 기존 설정 이름이다. 아래 네 값에는 승인된 소스
묶음과 Python 경로, 실행 설정과 그 SHA-256을 지정한다.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

L1_SOURCE = Path("/content/nova508-l1-source")
L1_PYTHON = Path("/content/nova508-l1-python/bin/python")
L1_CONFIG = Path("/content/nova508-l1-inputs/RUN_CONFIG.json")
L1_CONFIG_SHA256 = ""  # 승인된 RUN_CONFIG.json의 SHA-256

if len(L1_CONFIG_SHA256) != 64:
    raise RuntimeError("승인된 실행 설정 RUN_CONFIG.json의 경로와 파일 SHA-256을 먼저 지정하세요.")
if hashlib.sha256(L1_CONFIG.read_bytes()).hexdigest() != L1_CONFIG_SHA256:
    raise RuntimeError("L1 RUN_CONFIG.json SHA-256 불일치")
l1_config = json.loads(L1_CONFIG.read_bytes())
l1_pins = L1_SOURCE / "configs/llm/report6_cell_inputs.sha256"
if hashlib.sha256(l1_pins.read_bytes()).hexdigest() != l1_config["source_manifest_sha256"]:
    raise RuntimeError("L1 코드 목록 SHA-256 불일치")
for l1_line in l1_pins.read_text(encoding="utf-8").splitlines():
    l1_expected, l1_rel = l1_line.split("  ", 1)
    if hashlib.sha256((L1_SOURCE / l1_rel).read_bytes()).hexdigest() != l1_expected:
        raise RuntimeError(f"L1 입력 SHA-256 불일치: {l1_rel}")
if sys.platform != "linux" or not L1_PYTHON.is_file():
    raise RuntimeError("보고서 학습용으로 준비한 Colab Python 실행 파일을 L1_PYTHON에 지정하세요.")
subprocess.run(
    [str(L1_PYTHON), "-m", "llm.report6_sft", "--config", str(L1_CONFIG), "--sha256", L1_CONFIG_SHA256],
    cwd=L1_SOURCE,
    check=True,
    timeout=l1_config["budget_seconds"] + 600,
)

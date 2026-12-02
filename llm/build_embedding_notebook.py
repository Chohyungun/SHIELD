"""합성 임베딩 비교 노트북을 로컬에 만든다. 외부 연결이나 실행은 하지 않는다."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path

from llm.approval import file_sha256
from llm.embedding_ablation import plan

FILES = ["llm/__init__.py", "llm/approval.py", "llm/embedding_compare.py",
         "llm/embedding_ablation.py", "llm/runtime_io.py"]

PREPARE = '''
import base64, hashlib, json, os, platform, sys, uuid
from pathlib import Path, PurePosixPath
if platform.system() != "Linux" or not os.environ.get("COLAB_RELEASE_TAG"):
    raise RuntimeError("새 독립 Colab CPU VM에서만 실행 가능합니다")
# 별도 실행 승인 파일의 경로와 지문을 지정한다. 미지정 상태에서는 쓰기·설치·다운로드를 하지 않는다.
GATE_PATH = None
GATE_SHA256 = None
ASSETS_SHA256 = None
if not GATE_PATH or not GATE_SHA256 or not ASSETS_SHA256:
    raise RuntimeError("실행 승인 전에는 준비만 할 수 있습니다")
gate_path = Path(GATE_PATH)
if hashlib.sha256(gate_path.read_bytes()).hexdigest() != GATE_SHA256:
    raise RuntimeError("승인 JSON의 SHA-256이 다릅니다. GATE_PATH의 파일과 GATE_SHA256을 대조하세요.")
code = Path("/content/nova508_llm") / ("embedding-1111a-code-" + uuid.uuid4().hex)
code.mkdir(parents=True, exist_ok=False)
for name, encoded in PAYLOAD.items():
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("코드 상대 경로 오류")
    content = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(content).hexdigest() != CODE_SHA256[name]:
        raise RuntimeError("내장 코드 해시 오류")
    target = code / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream: stream.write(content)
sys.path.insert(0, str(code))
from llm.embedding_ablation import validate_gate
validate_gate(json.loads(gate_path.read_text()), code=code, plan_sha256=PLAN_SHA256,
              assets_sha256=ASSETS_SHA256)
plan_path = code / "PLAN.json"
with plan_path.open("x") as stream: json.dump(PLAN, stream, ensure_ascii=False, indent=2, sort_keys=True)
assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == PLAN_SHA256
print("승인 JSON과 내장 코드 검증이 끝났습니다. 설치·반입·실행은 아직 하지 않았습니다.")
'''

EXECUTE = '''
import signal, subprocess
inputs = Path("/content/nova508_llm/embedding-1111a-input")
out = Path("/content/nova508_llm") / ("embedding-1111a-run-" + uuid.uuid4().hex)
command = [sys.executable, "-m", "llm.embedding_ablation", "--inputs", str(inputs),
           "--plan", str(plan_path), "--plan-sha256", PLAN_SHA256,
           "--gate", str(gate_path), "--gate-sha256", GATE_SHA256,
           "--assets-sha256", ASSETS_SHA256, "--out", str(out)]
env = {**os.environ, "PYTHONPATH": str(code), "CUDA_VISIBLE_DEVICES": "",
       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
       "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1"}
log_path = code / "EXECUTION.log"
with log_path.open("xb") as log, subprocess.Popen(command, env=env, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True) as process:
    try:
        rc = process.wait(timeout=3540)
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
if rc:
    raise RuntimeError("실행 실패. VM 내부 로그: " + str(log_path))
print("VM 내부 합성 결과:", out, "Drive 전송·게시 없음")
'''


def create(repo: Path) -> tuple[dict, bytes]:
    fixed = plan()
    plan_bytes = json.dumps(fixed, ensure_ascii=False, indent=2, sort_keys=True).encode()
    payload = {name: base64.b64encode((repo / name).read_bytes()).decode() for name in FILES}
    hashes = {name: file_sha256(repo / name) for name in FILES}
    first = ("# 별도 실행 승인을 확인하기 전에는 이 노트북을 실행하지 않습니다.\nimport json\n" +
             "PLAN = json.loads(" + repr(plan_bytes.decode()) + ")\n" +
             "PLAN_SHA256 = " + repr(hashlib.sha256(plan_bytes).hexdigest()) + "\n" +
             "CODE_SHA256 = " + repr(hashes) + "\nPAYLOAD = " + repr(payload) + "\nprint(PLAN)")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# 임베딩 토큰·pooling·정규화·접두어 비교\n",
        "현재 승인 범위는 로컬 준비입니다. 실행에는 독립 Colab CPU VM을 쓰고 GPU 0초, 전체 60분을 제안합니다.\n",
        "HF 13개 고유 입력 forward + native 24회 고정, 각 한 번. 합성 질의 1개/문서 2개만 씁니다.\n",
        "별도 승인 전 실행은 0회입니다. E01, Qwen3-VL-2B 진단, 기존 Drive 파일을 열지 않습니다. API·설치·다운로드·Drive 마운트 셀이 없습니다.\n",
        "실행 전에 계획, 코드, ASSETS의 지문과 승인 유효기간을 확인합니다. E01과 분리된 새 CPU VM을 사용합니다.\n",
        ("VM 반입물: 승인된 HF snapshot+RECEIPT, 기존 Q4, 승인표+라이선스, 기존 합성 HF reference, "
        "cf659f24 자체 빌드 llama-embedding. ASSETS.json 5열은 runner의 required 목록을 따릅니다. "
        "자료 반입과 환경 준비도 별도 승인을 받아 직접 해야 합니다.\n"),
        ("Python 3.11, torch 2.6.0, transformers 4.57.1 등 기존 requirements-colab 고정 환경 필요. "
        "준비되지 않았으면 설치하지 않고 중단합니다.\n"),
        ("토큰 ID가 다르면 즉시 중단. mean/cls/raw는 원인 대조용이며 채택 설정 변경이 아닙니다. "
        "Q4와 실행 백엔드의 영향은 별도 F16 비교를 하기 전까지 구분하지 않습니다.\n")]}]
    for source in (first, PREPARE, EXECUTE):
        ast.parse(source)
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": source.splitlines(keepends=True)})
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                             "language_info": {"name": "python"}}, "cells": cells}
    return notebook, plan_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="합성 임베딩 비교 노트북을 API 호출 없이 로컬에 생성")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    notebook, plan_bytes = create(Path(__file__).resolve().parent.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "PLAN.json").open("xb") as stream:
        stream.write(plan_bytes)
    with (args.out / "Embedding_1111a_GATE_PENDING.ipynb").open("x") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

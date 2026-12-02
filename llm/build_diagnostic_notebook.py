"""언어모델 진단용 Colab 노트북을 만든다. 실행은 사용자가 시작한다."""

from __future__ import annotations

import argparse
import ast
import base64
import json
import re
import textwrap
import uuid
from datetime import UTC, datetime
from pathlib import Path

from llm.approval import file_sha256
from llm.build_notebook import notebook_inputs
from llm.diagnostic_common import GATE

SETUP = r'''
import os, platform, signal, subprocess, sys, time, uuid
from pathlib import Path, PurePosixPath
owns_run = False
def remaining():
    value = PARAMS["diagnostic_started_unix"] + 3540 - time.time()
    if value <= 0:
        raise TimeoutError("Diagnostic setup and execution time budget exhausted")
    return value
if platform.system() != "Linux" or not os.environ.get("COLAB_RELEASE_TAG"):
    raise RuntimeError("신규 독립 Colab T4 VM에서만 실행하세요")
def preflight(command):
    return subprocess.check_output(command,text=True,timeout=min(30,remaining())).strip()
if preflight(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]):
    raise RuntimeError("GPU 사용 프로세스가 있는 VM입니다. 공유하지 않고 중단합니다")
names = preflight(["nvidia-smi","--query-gpu=name","--format=csv,noheader"]).splitlines()
if len(names)!=1 or "T4" not in names[0]:
    raise RuntimeError("T4 한 대가 필요합니다")
from google.colab import drive
drive.mount("/content/drive", timeout_ms=int(min(120,remaining())*1000))
mirror = Path("/content/drive/MyDrive") / PARAMS["drive_work_relative"] / "llm" / PARAMS["diagnostic_run_id"]
mirror.mkdir(exist_ok=False)
owns_run = True
with (mirror/"CLAIM.json").open("x") as stream:
    json.dump({"run_id":PARAMS["diagnostic_run_id"],"code_commit":PARAMS["code_commit"],
               "started_unix":PARAMS["diagnostic_started_unix"],"gpu_preflight":names,
               "basis":"E01 학습과 분리한 새 T4 VM을 진단에만 사용"},stream,indent=2)
work = Path("/content/nova508_llm") / ("diagnostic-code-"+uuid.uuid4().hex)
work.mkdir(parents=True,exist_ok=False)
for name,encoded in PAYLOAD.items():
    relative=PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("내장 코드 경로 오류")
    content=base64.b64decode(encoded,validate=True)
    if hashlib.sha256(content).hexdigest()!=PARAMS["code_files_sha256"][name]:
        raise RuntimeError("내장 코드 SHA256 불일치")
    target=work/name
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as stream: stream.write(content)
sys.path.insert(0,str(work))
from llm.diagnostic_common import load_inputs, publish_small
from llm.cuda_build import logged_process
load_inputs(work,PARAMS)
def setup_run(name,command,*,env=None,maximum=600):
    log=work/("BOOTSTRAP-"+name+".log")
    try:
        logged_process([str(x) for x in command],log,cwd=work,env=env or dict(os.environ),
                       timeout=min(maximum,remaining()))
    finally:
        if log.exists(): publish_small(log,mirror/log.name)
    print("완료:",name,flush=True)
try:
    with (work/"FIXED_PARAMS.json").open("x") as stream:
        json.dump(PARAMS,stream,ensure_ascii=False,indent=2,sort_keys=True)
    publish_small(work/"FIXED_PARAMS.json",mirror/"BOOTSTRAP_INPUTS.json")
    publish_small(work/"configs/llm/diagnostics/1109a.json",mirror/"BOOTSTRAP_APPROVAL.json")
    publish_small(work/"configs/llm/diagnostic_reference.json",mirror/"BOOTSTRAP_REFERENCE.json")
    bootstrap_tools=work/"bootstrap-tools"
    setup_run("uv",[sys.executable,"-m","pip","install","--disable-pip-version-check",
               "--target",bootstrap_tools,"uv==0.8.22"],maximum=180)
    env={**os.environ,"PYTHONPATH":str(bootstrap_tools),
         "UV_PYTHON_INSTALL_DIR":str(work/"managed-python"),"PYTHONDONTWRITEBYTECODE":"1"}
    uv=[sys.executable,"-m","uv"]
    for kind in ("gpu","cpu"):
        target=work/(kind+"-venv")
        setup_run(kind+"-venv",[*uv,"venv","--python","3.11","--managed-python",target],env=env,maximum=300)
        python=target/"bin/python"
        version="torch==2.6.0" if kind=="gpu" else "torch==2.11.0"
        index="https://download.pytorch.org/whl/"+("cu124" if kind=="gpu" else "cpu")
        setup_run(kind+"-torch",[*uv,"pip","install","--python",python,"--index-url",index,version],env=env,maximum=900)
        requirements="requirements-colab.txt" if kind=="gpu" else "requirements-convert.txt"
        setup_run(kind+"-requirements",[*uv,"pip","install","--python",python,"-r",work/"llm"/requirements],env=env,maximum=600)
    GPU_PYTHON=work/"gpu-venv/bin/python"
    CPU_PYTHON=work/"cpu-venv/bin/python"
    PARAMS_PATH=work/"FIXED_PARAMS.json"
except Exception as exc:
    with (mirror/"BOOTSTRAP_FAILED.json").open("x") as stream:
        json.dump({"status":"budget_stop" if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)) else "infrastructure_failure",
                   "error_type":type(exc).__name__,"message":str(exc),"selected":False},stream,ensure_ascii=False,indent=2)
    raise
print("환경 준비 완료. 남은 벽시계 예산(초):",round(remaining(),1))
'''

EXECUTE = r'''
runtime_env={**os.environ,"PYTHONPATH":str(work),"PYTHONDONTWRITEBYTECODE":"1","HF_HUB_DISABLE_TELEMETRY":"1"}
command=[str(GPU_PYTHON),"-m","llm.diagnostic_run","--params",str(PARAMS_PATH),"--code",str(work),
         "--gpu-python",str(GPU_PYTHON),"--cpu-python",str(CPU_PYTHON)]
with subprocess.Popen(command,env=runtime_env,start_new_session=True) as process:
    try:
        rc=process.wait(timeout=remaining())
    except BaseException:
        # 자식이 별도 process group을 가져도 이 진단 부모의 자손만 종료한다.
        import psutil
        try: children=psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess: children=[]
        for child in reversed(children):
            try: child.kill()
            except psutil.NoSuchProcess: pass
        try: os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        process.wait()
        if not (mirror/"FAILED.json").exists():
            with (mirror/"SUPERVISOR_STOP.json").open("x") as stream:
                json.dump({"status":"budget_or_supervisor_stop","selected":False},stream)
        raise
    if rc: raise subprocess.CalledProcessError(rc,command)
print("Drive 새 run의 SUMMARY.json 또는 FAILED.json을 확인하세요:",mirror)
'''


def create(repo: Path, drive_relative: str, cache_record: dict, cache_manifest: Path, original_run: str) -> dict:
    params, payload = notebook_inputs(repo, drive_relative)
    if not re.fullmatch(r"smoke-\d{8}T\d{6}Z-[0-9a-f]{8}", original_run):
        raise ValueError("원래 실행 식별자 오류")
    if file_sha256(cache_manifest) != cache_record["manifest_sha256"]:
        raise ValueError("사전 확인 캐시 manifest 불일치")
    # vl2b is the approval and artifact tag for Qwen3-VL-2B-Instruct.
    params["approval_sha256"] = {"vl2b": params["approval_sha256"]["vl2b"]}
    params["model_revisions"] = {"vl2b": params["model_revisions"]["vl2b"]}
    params["source_approvals"] = {"vl2b": params["source_approvals"]["vl2b"]}
    params.pop("runtime_build_policy")  # 기존 캐시 지문일 뿐, 진단 시간 예산이 아니다.
    reference = repo / "configs/llm/diagnostic_reference.json"
    for config in (reference, repo / "configs/llm/diagnostics/1109a.json"):
        name = str(config.relative_to(repo))
        payload[name] = base64.b64encode(config.read_bytes()).decode()
        params["code_files_sha256"][name] = file_sha256(config)
    params.update(diagnostic_protocol_revision=1, diagnostic_gate_sha256=GATE,
                  diagnostic_approval_sha256=file_sha256(repo / "configs/llm/diagnostics/1109a.json"),
                  diagnostic_reference_sha256=file_sha256(reference),
                  diagnostic_cache_folder=cache_record["folder"],
                  diagnostic_cache_manifest_sha256=cache_record["manifest_sha256"],
                  diagnostic_original_run=original_run,
                  diagnostic_run_id=datetime.now(UTC).strftime("vl2b-diagnostic-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8],
                  clearance_basis="E01 학습과 분리한 새 T4 VM을 진단에만 사용하도록 사용자 승인",
                  diagnostic_gpu_seconds=900, diagnostic_wall_seconds=3600,
                  diagnostic_generations=16, drive_weights_saved=False, mac_model_download=False)

    def cell(kind, text):
        if kind == "code":
            ast.parse(text)
        return {"cell_type": kind, "source": text.splitlines(keepends=True), "metadata": {},
                **({"execution_count": None, "outputs": []} if kind == "code" else {})}

    fixed = ("# 첫 셀: 고정 승인·revision·해시·16회·예산, 실행 시간 측정 시작\n"
             "import base64,hashlib,json,time\n"
             "DIAGNOSTIC_STARTED_UNIX=time.time()\nPARAMS=json.loads(" + repr(json.dumps(params, ensure_ascii=False, sort_keys=True)) + ")\n"
             "PARAMS['diagnostic_started_unix']=DIAGNOSTIC_STARTED_UNIX\nPAYLOAD=json.loads(" + repr(json.dumps(payload, sort_keys=True)) + ")\n"
             "print('진단 조건: 새 T4 VM 1대, GPU 최대 900초, 전체 최대 3600초, 고정 생성 16회, 재시도 없음, E01 학습과 분리')\n"
             "print('승인 SHA256:',PARAMS['diagnostic_approval_sha256'],'코드:',PARAMS['code_commit'])\n")
    setup = ("try:\n" + textwrap.indent(SETUP.lstrip(), "    ")
             + "\nexcept Exception as exc:\n"
               "    if globals().get('owns_run',False) and not (mirror/'BOOTSTRAP_FAILED.json').exists():\n"
               "        with (mirror/'BOOTSTRAP_FAILED.json').open('x') as stream:\n"
               "            json.dump({'status':'bootstrap_failure','error_type':type(exc).__name__,"
               "'message':str(exc),'selected':False},stream,ensure_ascii=False,indent=2)\n"
               "    raise\n")
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "cells": [cell("markdown", "# Qwen3-VL-2B-Instruct의 중복 JSON 키 진단\n\n"
                      "1. **E01과 별도인 새 T4 런타임**을 선택합니다. 기존 E01 탭/VM을 사용하지 않습니다.\n"
                      "2. **모두 실행**을 한 번 누르고 새 Drive 인증 창을 허용합니다.\n"
                      "3. 새 실행 폴더에서 `COMPLETED.json`과 `SUMMARY.json` 또는 첫 오류를 기록한 `FAILED.json`을 확인합니다.\n\n"
                      "설치·다운로드·변환을 포함해 전체 60분, GPU를 사용할 수 있는 프로세스의 합계 15분이 한도입니다. "
                      "원래 체크포인트를 지문으로 확인합니다. 없으면 기존 합성 학습 자료 train0·1로 2-step 학습을 새 실행에서 한 번 재현합니다. "
                      "검사용 합성 입력 4개는 학습에 쓰지 않습니다. 어댑터, 병합본, F16, Q4에서 입력 4개를 각각 한 번씩 검사해 총 16회 생성합니다. "
                      "기준선 생성이나 재시도는 추가하지 않습니다.\n\n"
                      "호환 캐시가 없으면 재빌드하지 않습니다. 가중치는 VM 안에만, Drive에는 작은 새 로그만 저장합니다. "
                      "Mac 전송·결제·모델 채택·프롬프트/채점 변경은 없습니다. 동일 run 폴더 재사용은 거부합니다. "
                      "native 실제 생성 token ID는 CLI 미지원 항목으로 남깁니다.\n"),
                      cell("code", fixed), cell("code", setup), cell("code", EXECUTE.lstrip())]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--drive-work-relative", required=True)
    ap.add_argument("--cache-record", type=Path, required=True)
    ap.add_argument("--cache-manifest", type=Path, required=True)
    ap.add_argument("--original-run", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    notebook = create(args.repo.resolve(), args.drive_work_relative,
                      json.loads(args.cache_record.read_text()), args.cache_manifest, args.original_run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"bytes": args.out.stat().st_size, "sha256": file_sha256(args.out)}))


if __name__ == "__main__":
    main()

"""고정 코드·승인 기록을 내장한 수동 Colab 노트북을 새 파일로 만든다."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path, PurePosixPath

from llm.approval import GATE_SHA256, file_sha256, load_approval
from llm.cuda_build import NOTEBOOK_TIMEOUT, build_policy
from llm.resume_smoke import run_name

BOOTSTRAP = r'''
import os, platform, subprocess, sys, uuid
from pathlib import Path, PurePosixPath
if platform.system() != "Linux" or not os.environ.get("COLAB_RELEASE_TAG"):
    raise RuntimeError("Colab GPU 런타임에서만 실행할 수 있습니다")
work = Path("/content/nova508_llm") / ("code-" + uuid.uuid4().hex)
work.mkdir(parents=True, exist_ok=False)
for name, encoded in PAYLOAD.items():
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("코드 경로 오류")
    content = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(content).hexdigest() != PARAMS["code_files_sha256"][name]:
        raise RuntimeError("내장 코드 해시 불일치")
    destination = work / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(content)
tools = work / "bootstrap-tools"
subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                "--target",str(tools),"uv==0.8.22"], check=True, timeout=180)
env = {**os.environ, "PYTHONPATH":str(tools),
       "UV_PYTHON_INSTALL_DIR":str(work/"managed-python")}
uv = [sys.executable,"-m","uv"]
for kind in ("gpu", "cpu"):
    target = work / (kind + "-venv")
    subprocess.run([*uv,"venv","--python","3.11","--managed-python",str(target)],
                   check=True,env=env,timeout=300)
    py = target / "bin/python"
    version = "torch==2.6.0" if kind=="gpu" else "torch==2.11.0"
    index = "https://download.pytorch.org/whl/" + ("cu124" if kind=="gpu" else "cpu")
    subprocess.run([*uv,"pip","install","--python",str(py),"--index-url",index,version],
                   check=True,env=env,timeout=900)
    requirements = "requirements-colab.txt" if kind=="gpu" else "requirements-convert.txt"
    subprocess.run([*uv,"pip","install","--python",str(py),"-r",str(work/"llm"/requirements)],
                   check=True,env=env,timeout=600)
GPU_PYTHON = work / "gpu-venv/bin/python"
CPU_PYTHON = work / "cpu-venv/bin/python"
subprocess.run([str(GPU_PYTHON),"-c","import torch,sys; assert sys.version_info[:2]==(3,11); "
                "assert torch.cuda.is_available(),'GPU 런타임을 선택하세요'; "
                "print(torch.__version__,torch.cuda.get_device_name(0))"],check=True,timeout=60)
PARAMS_PATH = work / "FIXED_PARAMS.json"
with PARAMS_PATH.open("x") as stream:
    json.dump(PARAMS,stream,ensure_ascii=False,indent=2,sort_keys=True)
print("Python 3.11 GPU/CPU 독립 환경과 코드 해시 검증 완료")
'''

EXECUTE = r'''
from google.colab import drive
drive.mount("/content/drive")
runtime_env = {**os.environ,"PYTHONPATH":str(work),"HF_HUB_DISABLE_TELEMETRY":"1"}
subprocess.run([str(GPU_PYTHON),"-m","llm.manual_smoke","--params",str(PARAMS_PATH),
                "--code",str(work),"--gpu-python",str(GPU_PYTHON),
                "--cpu-python",str(CPU_PYTHON)],check=True,env=runtime_env,timeout=PARAMS["runtime_build_policy"]["notebook_timeout_seconds"])
print("Drive llm/ 새 실행 폴더에서 SUMMARY.json 또는 FAILED.json을 확인하세요.")
'''

RESUME_BOOTSTRAP = r'''
import os, platform, subprocess, sys, uuid
from pathlib import Path, PurePosixPath
if platform.system() != "Linux" or not os.environ.get("COLAB_RELEASE_TAG"):
    raise RuntimeError("기존 rev3 Colab T4 탭에서 실행하세요")
old = Path("/content/nova508_llm/runs") / PARAMS["resume"]["run_id"]
mirror = Path("/content/drive/MyDrive") / PARAMS["drive_work_relative"] / "llm" / old.name
if not old.is_dir() or not mirror.is_dir():
    raise RuntimeError("기존 VM/Drive 마운트가 없습니다. 인증·설치·다운로드 없이 중단합니다")
work = Path("/content/nova508_llm") / ("code-" + uuid.uuid4().hex)
work.mkdir(parents=True, exist_ok=False)
for name, encoded in PAYLOAD.items():
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("코드 경로 오류")
    content = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(content).hexdigest() != PARAMS["code_files_sha256"][name]:
        raise RuntimeError("내장 코드 해시 불일치")
    destination = work / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(content)
params_path = work / "FIXED_PARAMS.json"
with params_path.open("x") as stream:
    json.dump(PARAMS, stream, ensure_ascii=False, indent=2, sort_keys=True)
runtime_env = {**os.environ, "PYTHONPATH":str(work), "HF_HUB_DISABLE_TELEMETRY":"1",
               "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1"}
lookup = ("import json,sys; from pathlib import Path; "
          "from llm.resume_smoke import existing_environments; "
          "p=json.loads(Path(sys.argv[1]).read_text()); "
          "print(json.dumps([str(x) for x in existing_environments(Path(sys.argv[2]),p['resume'])]))")
gpu, cpu = json.loads(subprocess.check_output([sys.executable,"-c",lookup,str(params_path),str(old)],
                                             env=runtime_env, text=True, timeout=60))
subprocess.run([gpu,"-m","llm.manual_smoke","--params",str(params_path),"--code",str(work),
                "--gpu-python",gpu,"--cpu-python",cpu], check=True,env=runtime_env,
                timeout=PARAMS["runtime_build_policy"]["notebook_timeout_seconds"])
print("재개 완료: Drive llm/ 새 실행 폴더의 SUMMARY.json 또는 FAILED.json을 확인하세요.")
'''


def notebook_inputs(repo: Path, drive_work_relative: str) -> tuple[dict, dict]:
    relative = PurePosixPath(drive_work_relative)
    if (relative.is_absolute() or ".." in relative.parts or not relative.parts
            or relative.name != "nova508_work"):
        raise ValueError("Drive 작업 폴더의 상대경로가 필요함")
    paths = [*sorted((repo / "llm").glob("*.py")),
             *sorted((repo / "llm/android").glob("*.py")),
             *sorted((repo / "llm").glob("requirements-*.txt")),
             *sorted((repo / "configs/llm/approvals").rglob("*.json")),
             *sorted((repo / "configs/llm/approvals/licenses").glob("*.txt"))]
    files = {str(p.relative_to(repo)): p.read_bytes() for p in paths}
    approvals = repo / "configs/llm/approvals"
    hashes = {}
    revisions = {}
    for tag in ("vl2b", "text17b", "embedding06b"):
        path = approvals / (tag + ".json")
        hashes[tag] = file_sha256(path)
        revisions[tag] = load_approval(path, hashes[tag])["revision"]
    runtime = json.loads((approvals / "runtime.json").read_text())
    params = {
        "gate_sha256": GATE_SHA256, "approval_sha256": hashes, "model_revisions": revisions,
        "runtime_revision": runtime["revision"], "runtime_repository": runtime["repository"],
        "runtime_approval_sha256": file_sha256(approvals / "runtime.json"),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                                text=True).strip(),
        "code_files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "drive_work_relative": str(relative), "formal_sft": False,
        "runtime_protocol_revision": 4, "native_cuda_required": True,
        "runtime_cache_required": True,
        "runtime_build_policy": build_policy(),
        "clearance_basis": "사용자가 시작을 승인한 짧은 검증이며, E01 학습·변환과 분리한 런타임에서만 실행",
        "source_approvals": {tag: json.loads((approvals / (tag + ".json")).read_text())
                             for tag in hashes},
    }
    payload = {name: base64.b64encode(data).decode() for name, data in files.items()}
    return params, payload


def create_notebook(repo: Path, drive_work_relative: str, *, resume=None, notebook_name=None) -> dict:
    params, payload = notebook_inputs(repo, drive_work_relative)
    config = ("# 첫 셀: 고정 revision·해시·사전 다운로드 승인 기록\n"
              "import base64, hashlib, json\nPARAMS = json.loads("
              + repr(json.dumps(params, ensure_ascii=False, sort_keys=True)) + ")\n"
              "PAYLOAD = json.loads(" + repr(json.dumps(payload, sort_keys=True)) + ")\n"
              "print(json.dumps({k:PARAMS[k] for k in ('code_commit','model_revisions',"
              "'approval_sha256','runtime_revision','runtime_build_policy')},ensure_ascii=False,indent=2))\n")

    def cell(kind, source):
        result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            ast.parse(source)
            result.update(execution_count=None, outputs=[])
        return result

    if resume:
        run_name(resume)
        if (not notebook_name or Path(notebook_name).name != notebook_name
                or not notebook_name.endswith(".ipynb")):
            raise ValueError("새 재개 노트북 파일명이 필요함")
        params["resume"] = resume
        program = ("PAYLOAD = json.loads(" + repr(json.dumps(payload, sort_keys=True)) + ")\n"
                   + textwrap.dedent(RESUME_BOOTSTRAP).lstrip())
        digest = hashlib.sha256(program.encode()).hexdigest()
        launcher = ("# 첫 셀: 실패한 실행의 T4 런타임에 임시 코드 셀을 열고 전체를 붙여넣습니다.\n"
                    "# 아래 오류의 rev3는 이 런타임에 남아 있는 원래 환경을 가리킵니다.\n"
                    "import base64, hashlib, json, os, platform\nfrom pathlib import Path\n"
                    "RESUME_PARAMS = json.loads(" + repr(json.dumps(params, ensure_ascii=False, sort_keys=True))
                    + ")\n"
                    "if platform.system() != 'Linux' or not os.environ.get('COLAB_RELEASE_TAG'):\n"
                    "    raise RuntimeError('기존 rev3 Colab T4 탭에서 실행하세요')\n"
                    "_resume_file = Path('/content/drive/MyDrive') / RESUME_PARAMS['drive_work_relative'] / 'llm' / "
                    + repr(notebook_name) + "\n"
                    "if not _resume_file.is_file():\n"
                    "    raise RuntimeError('기존 Drive 마운트가 없습니다. 인증 없이 중단합니다')\n"
                    "_resume_program = json.loads(_resume_file.read_text())['metadata']['nova508_resume']['program']\n"
                    "if hashlib.sha256(_resume_program.encode()).hexdigest() != " + repr(digest) + ":\n"
                    "    raise RuntimeError('재개 프로그램 해시 불일치')\n"
                    "print('고정 revision·승인·코드 해시:', RESUME_PARAMS['code_commit'], RESUME_PARAMS['runtime_revision'])\n"
                    "exec(compile(_resume_program, '<pinned-resume>', 'exec'), "
                    "{'PARAMS':RESUME_PARAMS,'json':json,'base64':base64,'hashlib':hashlib})\n")
        return {
            "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "nova508_resume": {"program": program, "program_sha256": digest}},
            "cells": [cell("markdown", "# 실패한 T4 실행의 합성 생성 검사 재개\n\n"
                           "실패한 노트북의 T4 런타임이 살아 있고 Drive 마운트와 작업 파일이 남아 있어야 합니다. "
                           "여기서 런타임에 연결하지 말고 아래 코드 셀 전체를 복사합니다. "
                           "원래 탭의 삽입 메뉴에서 스크래치 코드 셀을 열어 붙여넣고 실행하세요. 이 임시 셀은 노트북에 저장하지 않습니다.\n\n"
                           "저장된 파일과 SHA-256을 대조한 뒤 실패한 Qwen3-VL-2B-Instruct의 Q4 생성 검사부터 재개합니다. "
                           "기존 VM 빌드를 우선 사용하고, 빌드가 없으면 검증된 Drive 캐시를 새 VM 폴더에 복원합니다. "
                           "필요한 상태가 없거나 검증이 실패하면 중단합니다. 새 인증·설치·소스와 모델 수신·CUDA 재빌드·SFT 반복은 없습니다.\n\n"
                           "새 실행 폴더에서 `RESUME_INPUTS.json`, `BUILD_CACHE.json`, `SUMMARY.json` 또는 `FAILED.json`을 확인합니다. "
                           "중복 JSON 키는 실패로 기록하고 기존 Drive와 VM 파일은 덮어쓰지 않습니다.\n"), cell("code", launcher)],
        }

    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [cell("markdown", "# 합성 입력으로 언어모델 실행 확인\n\n"
                       "1. 런타임 유형을 **T4 GPU**로 선택합니다.\n"
                       "2. **모두 실행**을 누르고 프로젝트 계정의 Drive 연결을 허용합니다.\n"
                       "3. `nova508_work/llm/`의 새 실행 폴더에서 결과를 확인합니다.\n\n"
                       "생성 후보 두 개를 합성 입력으로 각각 2-step LoRA 학습하고 병합한 뒤 Q4로 변환해 출력을 검사합니다. "
                       "임베딩 모델은 기준 벡터와 양자화 벡터를 비교합니다.\n\n"
                       "libllama가 GPU에 올린 레이어를 INFO 로그에서 확인하도록 verbosity 4를 사용합니다. "
                       "기존 자체 빌드 캐시가 호환되지 않으면 재빌드 없이 중단합니다. "
                       "T4 전용 CUDA 75·FlashAttention 끄기·nproc 병렬 빌드를 유지합니다. "
                       "필수 CLI 3개만 빌드하고 빌드 제한은 2시간, 전체 실행 제한은 "
                       + str(NOTEBOOK_TIMEOUT // 3600) + "시간입니다. "
                       "성공한 자체 빌드를 새 Drive 캐시 폴더에 저장하고 다음 실행에서 "
                       "동일 도구 체인·설정과 파일별 SHA-256을 검증해 재사용합니다. "
                       "사전 빌드 바이너리는 자동 다운로드하지 않습니다.\n\n"
                       "모델 다운로드 전에 CUDA build·CUDA0을 확인하고 실제 GPU layer offload를 기록합니다. "
                       "본학습·실데이터·결제·E01 실행은 하지 않습니다. E01과 동시 사용하지 마세요. "
                       "다운로드는 Colab VM 안에서만 하며 원본 가중치를 Drive에 복사하지 않습니다. "
                       "기존 파일은 변경하지 않고 새 실행 폴더만 만듭니다. "
                       "Python 3.11 GPU/CPU 환경을 따로 만들며 설치·다운로드 시간이 필요합니다. "
                       "Colab 완료는 Android 실측 완료가 아닙니다.\n"),
                  cell("code", config), cell("code", textwrap.dedent(BOOTSTRAP).lstrip()),
                  cell("code", textwrap.dedent(EXECUTE).lstrip())],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="비공개 수동 Colab 노트북 생성")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--drive-work-relative", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume-pins", type=Path)
    args = ap.parse_args()
    notebook = create_notebook(args.repo.resolve(), args.drive_work_relative,
                               resume=json.loads(args.resume_pins.read_text()) if args.resume_pins else None,
                               notebook_name=args.out.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(json.dumps({"bytes": args.out.stat().st_size, "sha256": file_sha256(args.out)}))


if __name__ == "__main__":
    main()

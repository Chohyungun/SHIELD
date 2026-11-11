"""마운트와 VM 산출물이 남은 실패 실행을 읽기 전용으로 검증한다."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from llm.approval import GateError, file_sha256, load_approval, verify_snapshot
from llm.cuda_build import FILES, cache_key, verify_cache
from llm.gate_data import cases
from llm.quantize import verify_merged

# 원격에서 읽은 sha256을 새 노트북 첫 셀에 고정한다. 값/개인 경로는 저장소에 넣지 않는다.
PIN_PATHS = {
    "FIXED_INPUTS.json": "FIXED_INPUTS.json",
    "CUDA_BUILD.json": "CUDA_BUILD.json",
    "BUILD_CACHE.json": "BUILD_CACHE.json",
    "FAILED.json": "FAILED.json",
    "sft/vl2b/SMOKE.json": "sft/vl2b.json",
    "sft/text17b/SMOKE.json": "sft/text17b.json",
    "embedding-reference/EMBEDDING_REFERENCE.json": "EMBEDDING_REFERENCE.json",
    "native-logs/cuda-capability.process.json": "logs/cuda-capability.process.json",
}
UNCHANGED = ["llm/approval.py", "llm/cuda_build.py", "llm/gate_data.py", "llm/colab_smoke.py",
             "llm/embedding_probe.py", "llm/quantize.py", "llm/android/build.py"]


def run_name(pins: dict) -> str:
    name = pins.get("run_id", "")
    if not re.fullmatch(r"smoke-\d{8}T\d{6}Z-[0-9a-f]{8}", name):
        raise GateError("재개할 실행 폴더명 오류")
    if set(pins.get("files", {})) != set(PIN_PATHS):
        raise GateError("재개 증거 파일 목록 오류")
    return name


def pinned_json(root: Path, relative: str, digest: str) -> dict:
    path = root / relative
    if (path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve()) or file_sha256(path) != digest):
        raise GateError("재개 입력 경로/원격 고정 해시 불일치: " + relative)
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict):
        raise GateError("재개 JSON 객체 오류")
    return doc


def existing_environments(old: Path, pins: dict) -> tuple[Path, Path]:
    """기존 실행이 실제 사용한 Python 경로만 사용한다. 설치나 인증은 하지 않는다."""
    if old.name != run_name(pins):
        raise GateError("재개 실행명 불일치")
    original = pinned_json(old, "FIXED_INPUTS.json", pins["files"]["FIXED_INPUTS.json"])
    path = "native-logs/cuda-capability.process.json"
    process = pinned_json(old, path, pins["files"][path])
    gpu = Path(process["command"][0])
    base = old.parent.parent
    if (not gpu.is_absolute() or not gpu.is_relative_to(base)
            or gpu.parts[-3:] != ("gpu-venv", "bin", "python")):
        raise GateError("원래 실행의 Python 경로 오류")
    environment = gpu.parent.parent.parent
    if (environment.parent != base or not environment.name.startswith("code-")
            or json.loads((environment / "FIXED_PARAMS.json").read_text()) != original):
        raise GateError("원래 Python 환경의 고정 입력 불일치")
    cpu = environment / "cpu-venv/bin/python"
    for python in (gpu, cpu):
        if (not python.is_file() or not os.access(python, os.X_OK)
                or not python.resolve().is_relative_to(base.resolve())):
            raise GateError("기존 Python 환경이 없음: 새 설치 없이 중단")
    return gpu, cpu


def validate_inputs(old: Path, mirror: Path, pins: dict, params: dict, code: Path) -> dict:
    if old.name != run_name(pins) or mirror.name != old.name:
        raise GateError("원본 VM/Drive 실행명 불일치")
    docs = {}
    for name, remote in PIN_PATHS.items():
        digest = pins["files"][name]
        docs[name] = pinned_json(old, name, digest)
        pinned_json(mirror, remote, digest)
    original = docs["FIXED_INPUTS.json"]
    for key in ("gate_sha256", "approval_sha256", "model_revisions", "runtime_revision",
                "runtime_repository", "runtime_approval_sha256", "runtime_build_policy",
                "drive_work_relative"):
        if original[key] != params[key]:
            raise GateError("재개 승인/모델/빌드 정책 변경: " + key)
    if (docs["FAILED.json"].get("stage") != "q4-vl2b-SYN-probe-0"
            or docs["FAILED.json"].get("error_type") != "GateError"):
        raise GateError("이 재개 경로가 지원하는 실패 단계가 아님")
    for name in UNCHANGED:
        if file_sha256(code / name) != original["code_files_sha256"][name]:
            raise GateError("완료 단계의 코드 변경은 재개할 수 없음: " + name)
    approvals = code / "configs/llm/approvals"
    for tag in ("vl2b", "text17b", "embedding06b"):
        digest = params["approval_sha256"][tag]
        approval = load_approval(approvals / (tag + ".json"), digest)
        snapshot = old / "models" / tag
        verify_snapshot(snapshot, approval, digest)
        if tag != "embedding06b":
            report = old / "sft" / tag / "SMOKE.json"
            smoke, _ = verify_merged(report, pins["files"][f"sft/{tag}/SMOKE.json"])
            fixture = hashlib.sha256(json.dumps(cases("train") + cases("probe"),
                                                ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if (smoke["model_id"] != approval["model_id"] or smoke["revision"] != approval["revision"]
                    or smoke["approval_sha256"] != digest or smoke["fixture_sha256"] != fixture
                    or smoke["snapshot_receipt_sha256"] != file_sha256(snapshot / "RECEIPT.json")):
                raise GateError("완료된 SFT의 출처/합성 fixture 불일치")
        else:
            ref = docs["embedding-reference/EMBEDDING_REFERENCE.json"]
            if (ref["model_id"] != approval["model_id"] or ref["revision"] != approval["revision"]
                    or ref["approval_sha256"] != digest
                    or ref["receipt_sha256"] != file_sha256(snapshot / "RECEIPT.json")):
                raise GateError("기존 임베딩 기준의 출처 불일치")
    return docs


def validated_cache(cache_root: Path, docs: dict, pins: dict, identity: dict) -> tuple[Path, dict]:
    record = docs["BUILD_CACHE.json"]
    key = cache_key(identity)
    if (record["key"] != key or not re.fullmatch(re.escape(key) + r"-[0-9a-f]{8}", record["folder"])
            or record["manifest_sha256"] != pins["cache_manifest_sha256"]):
        raise GateError("기존 캐시와 현재 도구 체인/고정 해시 불일치")
    folder = cache_root / record["folder"]
    if file_sha256(folder / "MANIFEST.json") != pins["cache_manifest_sha256"]:
        raise GateError("기존 캐시 manifest의 원격 고정 해시 불일치")
    manifest = verify_cache(folder, identity)
    cuda = docs["CUDA_BUILD.json"]
    if (cuda["runtime_revision"] != identity["runtime_revision"]
            or cuda["cmake_cache_sha256"] != manifest["files"]["CMakeCache.txt"]["sha256"]
            or cuda["binaries_sha256"] != {name.removeprefix("bin/"): item["sha256"]
                                           for name, item in manifest["files"].items()
                                           if name.startswith("bin/")}):
        raise GateError("원래 CUDA 빌드와 캐시 산출물 불일치")
    return folder, manifest


def existing_build(build: Path, manifest: dict) -> bool:
    if not build.exists() or any(not (build / name).exists() for name in FILES):
        return False
    for name in FILES:
        path, expected = build / name, manifest["files"][name]
        if (path.is_symlink() or not path.resolve().is_relative_to(build.resolve())
                or path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]):
            raise GateError("보존된 VM 빌드 산출물 변경")
    return True


def existing_q4(folder: Path, report: Path, runtime_revision: str, quantizer_sha256: str) -> dict:
    path = folder / "QUANTIZATION.json"
    if path.is_symlink() or not path.is_file():
        raise GateError("보존된 Q4 변환 기록 없음")
    doc = json.loads(path.read_text())
    if (doc.get("schema_version") != "nova508.llm.quantization.v1"
            or doc.get("quantization") != "Q4_K_M" or doc.get("selected") is not False
            or doc.get("source_smoke_sha256") != file_sha256(report)
            or doc.get("runtime_revision") != runtime_revision
            or doc.get("quantizer_sha256") != quantizer_sha256):
        raise GateError("보존된 Q4의 SFT/runtime/quantizer 연결 불일치")
    model = folder / "model-Q4_K_M.gguf"
    if (model.is_symlink() or not model.is_file()
            or doc["files"][model.name] != {"bytes": model.stat().st_size, "sha256": file_sha256(model)}):
        raise GateError("보존된 Q4 모델 해시 불일치")
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise GateError("보존된 Q4가 GGUF 형식이 아님")
    return doc

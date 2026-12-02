"""승인된 파일만 Colab에서 명시적으로 수신한다. import 시 네트워크 접근 없음."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

GATE_SHA256 = "485d77f43d26a285d8cb2e2275cc1109a41cdb65c6fd5c40c3e7d08affe93377"
REPORT6_QWEN35_GATE = "c542f6f1d3e53070f1a48548e3480482508094aaeb1fc1e4df44623557fb0d4e"
MODEL_IDS = {
    "Qwen/Qwen3-VL-2B-Instruct": "generation_smoke",
    "Qwen/Qwen3-1.7B": "generation_smoke",
    "Qwen/Qwen3.5-2B": "report6_generation",
    "Qwen/Qwen3-Embedding-0.6B": "embedding",
}
VM_ROOT = Path("/content/nova508_llm")


class GateError(ValueError):
    """승인·무결성·실행 장소 조건이 충족되지 않음."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def _relative(value: str) -> PurePosixPath:
    if not isinstance(value, str):
        raise GateError("파일 이름이 문자열이 아님")
    p = PurePosixPath(value)
    if (not value or not p.parts or p.is_absolute() or ".." in p.parts
            or "\\" in value or str(p) != value):
        raise GateError("허용하지 않는 상대경로")
    return p


def load_approval(path: Path, expected_sha256: str) -> dict:
    if file_sha256(path) != expected_sha256:
        raise GateError("승인 기록 sha256 불일치")
    doc = json.loads(path.read_text())
    report6 = doc.get("model_id") == "Qwen/Qwen3.5-2B"
    gate = REPORT6_QWEN35_GATE if report6 else GATE_SHA256
    if (doc.get("schema_version") != "nova508.llm.download-approval.v1"
            or doc.get("approved") is not True or doc.get("gate_sha256") != gate
            or doc.get("destination") != "colab_only"):
        raise GateError("승인된 다운로드 기록이 아님")
    if doc.get("model_id") not in MODEL_IDS:
        raise GateError("허용 모델 목록 밖")
    if doc.get("purpose") != MODEL_IDS[doc["model_id"]]:
        raise GateError("모델 용도 불일치")
    if not re.fullmatch(r"[0-9a-f]{40}", doc.get("revision", "")):
        raise GateError("정확한 revision이 필요함")
    license_info = doc.get("license", {})
    license_path = path.parent / _relative(license_info.get("text_file", ""))
    if license_info.get("spdx") != "Apache-2.0" or not license_path.is_file():
        raise GateError("라이선스 원문이 없음")
    if file_sha256(license_path) != license_info.get("sha256"):
        raise GateError("라이선스 원문 해시 불일치")
    names = set()
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise GateError("승인된 파일 목록이 없음")
    for item in files:
        name = str(_relative(item["path"]))
        if name in names or name.endswith((".py", ".pkl", ".bin", ".pt", ".pth")):
            raise GateError("중복 파일 또는 실행 코드/비안전 가중치 형식")
        names.add(name)
        if type(item.get("bytes")) is not int or item["bytes"] <= 0:
            raise GateError("정확한 게시 바이트 수가 필요함")
        if not re.fullmatch(r"[0-9a-f]{40}", item.get("git_blob_sha1", "")):
            raise GateError("게시된 Git blob 해시가 필요함")
        if "sha256" in item and not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise GateError("게시 sha256 형식 오류")
        if name.endswith(".safetensors") and "sha256" not in item:
            raise GateError("가중치의 게시 sha256이 필요함")
        if report6 and ("sha256" not in item or item.get("git_storage") not in ("blob", "lfs")):
            raise GateError("Qwen3.5 파일별 SHA와 저장 방식 필요")
    if not {"config.json", "tokenizer_config.json"} <= names:
        raise GateError("모델·토크나이저 설정 누락")
    if doc.get("total_bytes") != sum(f["bytes"] for f in files):
        raise GateError("다운로드 합계 불일치")
    return doc


def require_colab_root(root: Path) -> Path:
    if platform.system() != "Linux" or not os.environ.get("COLAB_RELEASE_TAG"):
        raise GateError("원본 다운로드·모델 실행은 Colab에서만 허용됨")
    resolved = root.resolve()
    if resolved == VM_ROOT or not resolved.is_relative_to(VM_ROOT):
        raise GateError("Colab VM 전용 새 하위 폴더가 필요함")
    return resolved


def load_slot(path: Path, expected_sha256: str) -> dict:
    if file_sha256(path) != expected_sha256:
        raise GateError("실행 슬롯 기록 해시 불일치")
    slot = json.loads(path.read_text())
    if slot.get("e01_clearance") is not True or slot.get("smoke_only") is not True:
        raise GateError("E01과 분리된 smoke 슬롯 확인이 필요함")
    budget = slot.get("gpu_budget_seconds")
    if type(budget) is not int or not 1 <= budget <= 900:
        raise GateError("smoke GPU 예산은 최대 900초")
    expires = datetime.fromisoformat(slot["expires_at"])
    if expires.tzinfo is None or not datetime.now(UTC) < expires:
        raise GateError("유효한 슬롯 만료 시각이 필요함")
    return slot


def _verify_file(path: Path, item: dict) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
        raise GateError(f"파일 형식/크기 불일치: {item['path']}")
    digest = file_sha256(path)
    if item.get("sha256") and digest != item["sha256"]:
        raise GateError(f"게시 sha256 불일치: {item['path']}")
    if item.get("git_storage") == "lfs":
        pointer = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\n"
                   f"size {item['bytes']}\n").encode("ascii")
        blob = hashlib.sha1(b"blob " + str(len(pointer)).encode() + b"\0" + pointer)
        if blob.hexdigest() != item["git_blob_sha1"]:
            raise GateError(f"LFS 포인터 Git blob SHA 불일치: {item['path']}")
    elif item.get("git_storage") == "blob" or not item.get("sha256"):
        blob = hashlib.sha1(b"blob " + str(item["bytes"]).encode() + b"\0")
        with path.open("rb") as stream:
            for part in iter(lambda: stream.read(1024 * 1024), b""):
                blob.update(part)
        if blob.hexdigest() != item["git_blob_sha1"]:
            raise GateError(f"게시 Git blob 해시 불일치: {item['path']}")
    return digest


def verify_snapshot(root: Path, doc: dict, approval_sha256: str, *, receipt_path: Path | None = None) -> dict:
    receipt = json.loads((receipt_path or root / "RECEIPT.json").read_text())
    if (receipt.get("approval_sha256") != approval_sha256
            or receipt.get("model_id") != doc["model_id"]
            or receipt.get("revision") != doc["revision"]
            or (receipt_path is not None and receipt.get("snapshot") != str(root))):
        raise GateError("수신 receipt와 승인 기록 불일치")
    records = receipt.get("files", {})
    if set(records) != {f["path"] for f in doc["files"]}:
        raise GateError("receipt 파일 목록 불일치")
    for item in doc["files"]:
        p = root / item["path"]
        if not p.resolve().is_relative_to(root.resolve()):
            raise GateError("snapshot 밖을 참조하는 경로")
        if _verify_file(p, item) != records[item["path"]]["sha256"]:
            raise GateError("수신 후 파일 변경")
    return receipt


def _receive_file(root: Path, doc: dict, item: dict, *, check_time=None) -> str:
    target = root / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    url = (f"https://huggingface.co/{doc['model_id']}/resolve/{doc['revision']}/"
           + quote(item["path"], safe="/"))
    count = 0
    with urlopen(url, timeout=60) as response, target.open("xb") as output:
        while part := response.read(4 * 1024 * 1024):
            if check_time is not None:
                check_time()
            count += len(part)
            if count > item["bytes"]:
                raise GateError("게시된 크기를 초과한 응답")
            output.write(part)
    return _verify_file(target, item)


def download(approval: Path, digest: str, root: Path, slot_path: Path, slot_sha: str) -> Path:
    doc = load_approval(approval, digest)
    load_slot(slot_path, slot_sha)
    root = require_colab_root(root)
    root.mkdir(parents=True, exist_ok=False)
    receipt = {"model_id": doc["model_id"], "revision": doc["revision"],
               "approval_sha256": digest, "received_at": datetime.now(UTC).isoformat(),
               "files": {}}
    for item in doc["files"]:
        digest_file = _receive_file(root, doc, item)
        receipt["files"][item["path"]] = {"bytes": item["bytes"], "sha256": digest_file}
    write_new_json(root / "RECEIPT.json", receipt)
    verify_snapshot(root, doc, digest)
    return root


def write_new_json(path: Path, obj: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab 전용 승인 파일 수신")
    parser.add_argument("command", choices=["inspect", "download"])
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--slot", type=Path)
    parser.add_argument("--slot-sha256")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    doc = load_approval(args.approval, args.sha256)
    if args.command == "inspect":
        print(json.dumps({k: doc[k] for k in ("model_id", "revision", "total_bytes")}))
    else:
        if not args.slot or not args.slot_sha256:
            parser.error("download에는 --slot, --slot-sha256이 필요함")
        root = args.root or VM_ROOT / (doc["model_id"].split("/")[-1] + "-" + uuid.uuid4().hex)
        print(download(args.approval, args.sha256, root, args.slot, args.slot_sha256))


if __name__ == "__main__":
    try:
        main()
    except (GateError, OSError, KeyError) as exc:
        sys.exit(str(exc))

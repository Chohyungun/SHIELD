"""export manifest · 산출물별 sidecar · 모델 식별 4요소.

- sidecar 는 산출물 파일마다 하나(`<stem>_<precision>.json`, 검증 항목).
- 모델 식별 4요소 (model_id, model_version, artifact_sha256, class_map_version) 를 sidecar →
  측정 세션 header → 서버 이벤트 model 블록이 같은 값으로 나른다(게이트 X1). 앱(Kotlin) 도 같은 사상.
- manifest · sidecar 에는 파일명만 남기고 절대경로 · Drive ID 를 넣지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

IDENTITY_KEYS = ("model_id", "model_version", "artifact_sha256", "class_map_version")
D_PRECISIONS = {"fp32", "fp16", "int8"}
D_DELEGATES = {"nnapi", "gpu", "cpu", "other"}


class ArtifactMismatch(ValueError):
    """sidecar 의 artifact_sha256 과 파일이 다르다."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str | os.PathLike, obj: Mapping) -> str:
    """정렬 · UTF-8 로 쓰고 sha256 을 돌려준다."""
    data = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def identity(block: Mapping) -> tuple[str, str, str, str]:
    return tuple(block[k] for k in IDENTITY_KEYS)  # type: ignore[return-value]


def d_precision(precision: str) -> str:
    """산출물 정밀도(fp32 · fp16 · int8 · int8io) → 서버 스키마 precision(fp32 · fp16 · int8)."""
    return "int8" if precision.startswith("int8") else precision


def build_sidecar(artifact: Path, *, family: str, model_version: str, class_map_version: str,
                  contract_version: str, precision: str, input_spec: Mapping,
                  output_spec: Mapping, classes: list, thresholds: Mapping) -> dict:
    return {
        "sidecar_version": 1,
        "model_id": f"{family}-{precision}",
        "model_version": model_version,
        "artifact_sha256": sha256_file(artifact),
        "class_map_version": class_map_version,
        "family": family,
        "artifact_file": artifact.name,
        "artifact_bytes": artifact.stat().st_size,
        "contract_version": contract_version,
        "precision": precision,
        "input": dict(input_spec),
        "output": dict(output_spec),
        "classes": classes,
        "thresholds": dict(thresholds),
    }


def verify_sidecar(artifact: str | os.PathLike, sidecar: str | os.PathLike) -> dict:
    side = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    actual = sha256_file(artifact)
    if side["artifact_sha256"] != actual:
        raise ArtifactMismatch(f"{Path(artifact).name}: sidecar {side['artifact_sha256'][:12]}… "
                               f"!= file {actual[:12]}…")
    return side


def header_model_block(sidecar: Mapping, file_bytes: int) -> dict:
    """측정 세션 header 의 model 블록(앱 · Mac 도구 공통 사상)."""
    block = {k: sidecar[k] for k in IDENTITY_KEYS}
    block.update(file=sidecar["artifact_file"], bytes=int(file_bytes),
                 precision=sidecar["precision"], contract_version=sidecar["contract_version"],
                 input_hw=[sidecar["input"]["h"], sidecar["input"]["w"]],
                 output_kind=sidecar["output"]["kind"])
    return block


def event_model_block(header_model: Mapping, runtime: str, delegate: str) -> dict:
    """서버 검사 이벤트 스키마 v0 의 model 블록. input_size 는 서버 규약대로 [w, h]."""
    if delegate not in D_DELEGATES:
        raise ValueError(f"delegate {delegate!r} not in D schema v0 {sorted(D_DELEGATES)}")
    precision = d_precision(header_model["precision"])
    if precision not in D_PRECISIONS:
        raise ValueError(f"precision {precision!r} not in D schema v0")
    h, w = header_model["input_hw"]
    block = {k: header_model[k] for k in IDENTITY_KEYS}
    block.update(precision=precision, input_size=[w, h], runtime=runtime, delegate=delegate)
    return block


def check_no_abs_paths(obj) -> None:
    """manifest 류 객체 안에 절대경로 · 홈 경로 문자열이 없는지 확인한다."""
    home = str(Path.home())
    if isinstance(obj, str):
        if obj.startswith(("/", "~")) or home in obj:
            raise ValueError(f"absolute path in manifest: {obj[:80]!r}")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            check_no_abs_paths(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            check_no_abs_paths(v)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True, timeout=10).stdout
        return out.stdout.strip() + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def host_info() -> dict:
    return {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "host_kind": "colab" if "COLAB_RELEASE_TAG" in os.environ else "local"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

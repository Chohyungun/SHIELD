"""실데이터 fail-closed 검사.

데이터 루트는 (i) 합성 표지가 있거나 (ii) COMPLETE 해시가 일치하는 승인 파일이 있을 때만 연다.
사고 방지 장치이지 보안 장치가 아니다(표지는 위조할 수 있다).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

SYNTHETIC_MARKER = ".nova508_synthetic"
# 이 Mac 의 Drive 데스크톱 경로는 읽기만 해도 원본이 로컬 캐시로 내려온다 — 승인과 무관하게 거부.
DENY_PATTERNS = ("Library/CloudStorage", "/Volumes/GoogleDrive")
APPROVAL_FIELDS = ("subset_id", "complete_sha256", "approved_by", "approved_at", "ref")


class RealDataAccessDenied(PermissionError):
    pass


@dataclass(frozen=True)
class Approval:
    subset_id: str
    complete_sha256: str
    approved_by: str
    approved_at: str
    ref: str


def load_approval(path: Path) -> Approval:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise RealDataAccessDenied(f"승인 파일을 읽을 수 없다: {e}") from e
    missing = [k for k in APPROVAL_FIELDS if not str(raw.get(k) or "").strip()]
    if missing:
        raise RealDataAccessDenied(f"승인 파일 필드 누락: {missing}")
    return Approval(**{k: str(raw[k]).strip() for k in APPROVAL_FIELDS})


def _is_synthetic(root: Path) -> bool:
    marker = root / SYNTHETIC_MARKER
    if not marker.exists():
        return False
    try:
        content = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RealDataAccessDenied(f"합성 표지가 손상됐다: {e}") from e
    if not (isinstance(content, dict) and content.get("synthetic") is True):
        raise RealDataAccessDenied("합성 표지 내용이 synthetic: true 가 아니다")
    return True


def check_data_source(root: Path, approval_path: Path | None) -> str:
    """'synthetic' 또는 'approved' 를 돌려주고, 아니면 RealDataAccessDenied."""
    resolved = Path(root).resolve()
    text = resolved.as_posix()
    if any(p in text for p in DENY_PATTERNS):
        raise RealDataAccessDenied(f"금지 경로: {resolved}")
    if not resolved.is_dir():
        raise RealDataAccessDenied(f"데이터 루트가 없다: {resolved}")
    if _is_synthetic(resolved):
        return "synthetic"
    if approval_path is None:
        raise RealDataAccessDenied("합성 표지도 승인 파일도 없다 — 실데이터 경로는 기본 거부")
    approval = load_approval(approval_path)
    complete = resolved / "COMPLETE"
    if not complete.is_file():
        raise RealDataAccessDenied("COMPLETE 가 없는 서브셋은 열지 않는다")
    if complete.read_text(encoding="utf-8").strip() != approval.complete_sha256:
        raise RealDataAccessDenied("승인 파일의 complete_sha256 이 서브셋 COMPLETE 와 다르다")
    return "approved"

"""실데이터 경로 fail-closed 검사 — docs/REPRODUCIBILITY.md 불변조건 1 · 구현 규약

- 실데이터 경로는 미추적 configs/local/data_paths.yaml 에서만 읽는다. 파일이 없으면 합성 전용.
- 실데이터 모드는 mode=real · 승인(by · at · ref) · runtime=colab · 실제 Colab 판정이 모두 참일 때만.
  예외(입력 접근 승인, 사용자 결정 D16): runtime=mac 은 Colab 이 아닌 곳에서 승인 · image_root(Drive 마운트의
  194 데이터셋 폴더) · work_root(~/nova508_data) 가 모두 맞을 때만 — 조립(data.assemble_e01)용.
- Colab 이 아닌 곳(이 Mac)에서는 Drive 데스크톱 마운트 · 데이터셋 폴더 경로를 읽기부터 거부한다
  (Drive 데스크톱은 읽기만 해도 파일 전체를 로컬 캐시로 내려받는다).
- 쓰기는 work_root 아래 subsets/ · runs/ 의 새 디렉터리에만.
"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

LOCAL_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "local" / "data_paths.yaml"
DATASET_FOLDER_MARK = "194.선박 도장"
OUTPUT_AREAS = ("subsets", "runs")


class RealDataAccessDenied(PermissionError):
    pass


@dataclass(frozen=True)
class DataPaths:
    mode: str  # synthetic | real
    runtime: str  # colab | mac
    approval: dict | None
    label_root: Path
    image_root: Path
    work_root: Path


def load_data_paths(path: str | Path = LOCAL_CONFIG) -> DataPaths | None:
    path = Path(path)
    if not path.is_file():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return DataPaths(
        mode=str(raw.get("mode", "synthetic")), runtime=str(raw.get("runtime", "")),
        approval=raw.get("approval"), label_root=Path(str(raw.get("label_root", ""))),
        image_root=Path(str(raw.get("image_root", ""))),
        work_root=Path(str(raw.get("work_root", ""))),
    )


def is_colab(env=None, content_dir: Path | None = None) -> bool:
    env = os.environ if env is None else env
    content_dir = Path("/content") if content_dir is None else Path(content_dir)
    return bool(env.get("COLAB_RELEASE_TAG")) and content_dir.is_dir()


def require_real_access(paths: DataPaths, *, env=None, content_dir: Path | None = None) -> None:
    if paths.mode != "real":
        raise RealDataAccessDenied("mode is not 'real'")
    approval = paths.approval or {}
    if not all(str(approval.get(k) or "").strip() for k in ("by", "at", "ref")):
        raise RealDataAccessDenied("approval {by, at, ref} incomplete")
    if paths.runtime == "mac":
        require_mac_paths(paths, env=env, content_dir=content_dir)
        return
    if paths.runtime != "colab":
        raise RealDataAccessDenied("runtime must be 'colab' or an approved 'mac'")
    if not is_colab(env, content_dir):
        raise RealDataAccessDenied("not running on Colab")


def require_mac_paths(paths: DataPaths, *, data_root: str | Path | None = None, env=None,
                      content_dir: Path | None = None) -> None:
    """runtime=mac(1102d): Colab 밖이고 image_root 가 194 데이터셋 폴더, work_root 가 ~/nova508_data 일 때만.
    출력은 check_new_output_dir 로 work_root/{subsets,runs} 아래 새 폴더에만 간다."""
    if is_colab(env, content_dir):
        raise RealDataAccessDenied("runtime 'mac' declared on Colab")
    root = Path(data_root if data_root is not None else NOVA_DATA_ROOT).expanduser().resolve()
    if Path(paths.work_root).expanduser().resolve() != root:
        raise RealDataAccessDenied(f"mac work_root must be {root}")
    if not str(paths.image_root) or DATASET_FOLDER_MARK not in _norm(paths.image_root):
        raise RealDataAccessDenied("mac image_root must be the 194 dataset folder")


def check_mac_read_path(path: str | Path, paths: DataPaths) -> Path:
    """승인된 mac 조립에서 Drive 마운트를 읽는 경로는 image_root 아래만."""
    p = Path(path).expanduser().resolve()
    root = Path(paths.image_root).expanduser().resolve()
    if p != root and root not in p.parents:
        raise RealDataAccessDenied(f"{p} is not under the approved image_root")
    return p


def _norm(p: Path) -> str:
    return unicodedata.normalize("NFC", str(p))


def check_read_path(path: str | Path, *, env=None, content_dir: Path | None = None) -> Path:
    """읽기 경로 검사. Colab 이 아니면 Drive 마운트 · 데이터셋 폴더를 거부한다."""
    p = Path(path).expanduser().resolve()
    if is_colab(env, content_dir):
        return p
    s = _norm(p)
    cloud = _norm((Path.home() / "Library" / "CloudStorage").resolve())
    if s.startswith((cloud, "/Volumes/GoogleDrive")) or DATASET_FOLDER_MARK in s:
        raise RealDataAccessDenied(f"refusing to read {p} off Colab")
    return p


def check_new_output_dir(path: str | Path, work_root: str | Path) -> Path:
    """work_root/{subsets,runs}/ 아래의 새 디렉터리만 허용한다."""
    p = Path(path).expanduser().resolve()
    root = Path(work_root).expanduser().resolve()
    areas = [root / a for a in OUTPUT_AREAS]
    if not any(area in p.parents for area in areas):
        raise RealDataAccessDenied(f"{p} is not under {root}/{{subsets,runs}}")
    if DATASET_FOLDER_MARK in _norm(p):
        raise RealDataAccessDenied(f"{p} is inside the source dataset folder")
    if p.exists():
        raise FileExistsError(f"{p} exists — outputs are never overwritten")
    return p


# --------------------------------------------------------------------------- 1024c 라벨 ZIP 예외
# 사용자 결정(2026-10-24 13:34, data_access_policy): 이 Mac 에서 Drive 데스크톱 마운트의 라벨 ZIP(TL · VL)
# 만 읽어 라벨 단계 감사 · 잠정 분할을 할 수 있다. 원천 이미지 ZIP(TS · VS)은 여전히 Colab 에서만.
# 미추적 configs/local/data.yaml 에 approved: true · approved_label_root(s) · approval_ref 가 모두
# 있어야 열린다. 위의 check_read_path 는 그대로 Drive 경로를 거부한다 — 이 예외는 아래 함수로만 쓴다.

LOCAL_LABEL_APPROVAL = Path(__file__).resolve().parent.parent / "configs" / "local" / "data.yaml"
NOVA_DATA_ROOT = Path.home() / "nova508_data"
NOVA_DATA_CAP = 5 * 1024**3
# 검토 책임자 결정(후속 승인 용량, 사용자 E01-lite 허가의 연장 · 승인 기록): 2026-11-10 까지 임시 45 GiB(삭제 없이 Mac 조립),
# 그 뒤 5 GB 로 돌아간다. 앞선 임시 상한은 15 GB(초기 승인) → 30 GiB(용량 승인) → 45 GiB(후속 승인)
# → 65 GiB(검토 책임자 실행 조건1-03, 이전 검토 v1.1 조립, 만료 2026-11-10, 삭제 0)
NOVA_DATA_CAP_TEMP = (65 * 1024**3, "2026-11-10")


def nova_data_cap(today: str | None = None) -> int:
    import datetime

    today = today or datetime.date.today().isoformat()
    cap, until = NOVA_DATA_CAP_TEMP
    return cap if today <= until else NOVA_DATA_CAP


@dataclass(frozen=True)
class LabelApproval:
    approved: bool
    roots: tuple[Path, ...]
    ref: str


def load_label_approval(path: str | Path = LOCAL_LABEL_APPROVAL) -> LabelApproval | None:
    path = Path(path)
    if not path.is_file():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    roots = raw.get("approved_label_roots", raw.get("approved_label_root")) or []
    if isinstance(roots, str):
        roots = [roots]
    return LabelApproval(approved=raw.get("approved") is True,
                         roots=tuple(Path(r).expanduser().resolve() for r in roots),
                         ref=str(raw.get("approval_ref") or "").strip())


def _require_label_approval(appr: LabelApproval | None) -> LabelApproval:
    if appr is None or not appr.approved or not appr.ref or not appr.roots:
        raise RealDataAccessDenied("label ZIP access needs approved: true · approval_ref · roots")
    return appr


def check_label_archive(path: str | Path, appr: LabelApproval | None, rules=None) -> Path:
    """승인된 폴더 바로 아래의 라벨 ZIP(TL · VL 이름 규칙)만 허용한다."""
    from data.archives import load_archive_rules, parse_archive_name

    appr = _require_label_approval(appr)
    p = Path(path).expanduser().resolve()
    if p.parent not in appr.roots:
        raise RealDataAccessDenied(f"{p.name}: not directly under an approved label root")
    arc = parse_archive_name(p.name, rules or load_archive_rules())
    if not (arc.parsed and arc.kind == "label") or not p.is_file():
        raise RealDataAccessDenied(f"{p.name}: not a label ZIP")
    return p


def approved_label_archives(appr: LabelApproval | None, skipped: list | None = None,
                            rules=None) -> list[Path]:
    """승인 폴더의 라벨 ZIP 목록(이름순). 라벨 ZIP 이 아닌 항목 이름은 skipped 에 넣는다."""
    from data.archives import load_archive_rules

    appr = _require_label_approval(appr)
    rules = rules or load_archive_rules()
    out = []
    for root in appr.roots:
        if not root.is_dir():
            raise RealDataAccessDenied(f"approved root missing: {root.name}")
        for p in sorted(root.iterdir(), key=lambda q: unicodedata.normalize("NFC", q.name)):
            try:
                out.append(check_label_archive(p, appr, rules))
            except RealDataAccessDenied:
                if skipped is not None:
                    skipped.append(unicodedata.normalize("NFC", p.name))
    return out


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def check_audit_output_dir(path: str | Path, *, data_root: str | Path = NOVA_DATA_ROOT,
                           cap_bytes: int | None = None) -> Path:
    """~/nova508_data/audit/ 아래의 새 폴더만, 그리고 ~/nova508_data 합계가 상한 아래일 때만."""
    p = Path(path).expanduser().resolve()
    root = Path(data_root).expanduser().resolve()
    if (root / "audit") not in p.parents:
        raise RealDataAccessDenied(f"{p} is not under {root}/audit")
    if p.exists():
        raise FileExistsError(f"{p} exists — audit outputs are never overwritten")
    cap_bytes = nova_data_cap() if cap_bytes is None else cap_bytes
    if dir_size(root) >= cap_bytes:
        raise RealDataAccessDenied(f"{root} already at or over the {cap_bytes} byte cap")
    return p

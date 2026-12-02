"""실데이터 경로와 접근 승인 검사. 자세한 조건은 `docs/REPRODUCIBILITY.md`를 참고한다.

일반 실데이터 작업은 Git에서 추적하지 않는 `configs/local/data_paths.yaml`을 쓴다.
`mode: real`, `runtime: colab`, 승인 필드 `by`, `at`, `ref`를 명시하고 실제 Colab에서
실행해야 한다. 기본 설정 파일이 없으면 합성 데이터만 쓴다. 일반 출력 폴더는
`work_root` 아래 `subsets/`나 `runs/`에 새로 만든다.

Mac의 E01 조립 명령(`data.assemble_e01`)은 별도 `configs/local/data.yaml`에서
`mode: real`, `runtime: mac`과 승인 필드 `by`, `at`, `ref`를 읽는다.
`work_root`는 `~/nova508_data`여야 한다. 조립에 쓰는 선별본, 정상·원천
이미지 ZIP, 라벨 ZIP의 폴더는 승인된 194 데이터셋 `image_root` 안에 있어야 한다.
임시 작업과 학습용 폴더는 `~/nova508_data/subsets/` 아래에 둔다. 최종 ZIP과 해시
파일은 그 폴더 아래나 원천 데이터셋 밖의 `nova508_work/subsets/` 아래에 게시할 수 있다.

일반 로컬 읽기는 Drive 데스크톱과 데이터셋 경로를 거부한다. 읽기만 해도 Drive가
전체 파일을 캐시에 내려받을 수 있다. 라벨 감사용 ZIP 읽기에는 별도 승인 조건을 적용한다.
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
    """Colab 밖에서 194 데이터셋과 ~/nova508_data 작업 경로를 확인한다.
    임시 작업과 학습 폴더, 최종 ZIP의 허용 위치는 조립 명령에서 각각 검사한다."""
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


# 라벨 ZIP 읽기 예외
# 2026-10-24 13:34 승인(data_access_policy)은 Mac의 라벨 감사와 잠정 분할에
# 쓰는 TL·VL ZIP에 한정된다. configs/local/data.yaml에 approved: true,
# approved_label_root 또는 approved_label_roots, approval_ref가 필요하다.

LOCAL_LABEL_APPROVAL = Path(__file__).resolve().parent.parent / "configs" / "local" / "data.yaml"
NOVA_DATA_ROOT = Path.home() / "nova508_data"
NOVA_DATA_CAP = 5 * 1024**3
# 기본 상한은 5 GiB다. Mac 조립의 65 GiB 예외는 2026-11-10까지 적용됐으며
# 이후에는 기본 상한을 쓴다.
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

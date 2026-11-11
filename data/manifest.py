"""분할 manifest 쓰기 · 읽기 — 구현 규약 (2판 A2: provenance 분리).

계약 파일(CONTRACT_FILES)과 SHA256SUMS 는 같은 입력 · 같은 설정이면 바이트가 같다. 생성 시각 ·
코드 커밋 · 실행 환경은 provenance.json(+ SHA256SUMS.provenance)에만 둔다. 이미지는 복사하지
않고 (label_archive, label_member) · (image_archive, image_member) 로 가리킨다.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

from data.split import GROUP_STATEMENT, SplitResult  # noqa: F401  (GROUP_STATEMENT 재노출)

CONTRACT_FILES = ("assignments.csv", "holdout_independence.json", "images.csv", "meta.json",
                  "split_report.json")
IMAGE_COLUMNS = [
    "image_key", "official_split", "label_archive", "label_member", "label_member_sha256",
    "image_archive", "image_member", "image_sha256", "width", "height", "width_actual",
    "height_actual", "exif_orientation", "category_ids", "n_annotations", "part", "quality",
    "date_captured", "fname_prefix", "fname_token2", "dhash64", "group_id",
    "group_rule_version", "group_evidence", "task_det", "task_cls", "quarantine",
    "capture_source",
]
ASSIGNMENT_COLUMNS = ["image_key", "scheme", "bucket", "split"]


def _json(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def _csv(header, rows) -> bytes:
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(header)
    for row in rows:
        wr.writerow(["" if v is None else v for v in row])
    return buf.getvalue().encode("utf-8")


def _cell(col, value):
    if col == "category_ids":
        return "|".join(str(c) for c in value)
    return value


def contract_bytes(res: SplitResult) -> dict[str, bytes]:
    for row in res.rows:
        if list(row) != IMAGE_COLUMNS:
            raise ValueError("manifest: image row columns differ from IMAGE_COLUMNS")
    rows = sorted(res.rows, key=lambda r: r["image_key"])
    return {
        "images.csv": _csv(IMAGE_COLUMNS, ([_cell(c, r[c]) for c in IMAGE_COLUMNS] for r in rows)),
        "assignments.csv": _csv(ASSIGNMENT_COLUMNS,
                                sorted(res.assignments, key=lambda a: (a[1], a[0]))),
        "meta.json": _json(res.meta),
        "split_report.json": _json(res.report),
        "holdout_independence.json": _json(res.independence),
    }


def _sums(files: dict[str, bytes]) -> bytes:
    lines = [f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())]
    return "".join(lines).encode("utf-8")


def _package_versions() -> dict:
    out = {}
    for mod in ("numpy", "PIL", "yaml"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", "?")
        except ImportError:
            out[mod] = None
    return out


def write_manifest(res: SplitResult, out_dir: str | Path, *, now: datetime | None = None,
                   code_commit: str | None = None, extra_provenance: dict | None = None) -> Path:
    """status OK 인 분할만 쓴다. out_dir 은 새 폴더여야 한다(덮어쓰기 없음)."""
    if res.status != "OK":
        raise ValueError(f"manifest: split status {res.status} — 승인 코드를 확인하라")
    from data.split import check_exposure_isolation

    leaked = check_exposure_isolation(res)
    if leaked or res.independence.get("violations"):
        raise ValueError(f"manifest: 설계 노출 묶음이 평가 분할에 있다({len(leaked)}) — 쓰지 않는다")
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists — manifests are never overwritten")
    files = contract_bytes(res)
    prov = {
        "generated_at": (now or datetime.now()).isoformat(timespec="seconds"),
        "code_commit": code_commit or "unknown",
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": _package_versions(), **(extra_provenance or {}),
    }
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "SHA256SUMS").write_bytes(_sums(files))
    prov_bytes = _json(prov)
    (out / "provenance.json").write_bytes(prov_bytes)
    (out / "SHA256SUMS.provenance").write_bytes(_sums({"provenance.json": prov_bytes}))
    return out


def verify_manifest(out_dir: str | Path) -> list[str]:
    """SHA256SUMS 와 다른 계약 파일 이름 목록(비어 있으면 통과)."""
    out = Path(out_dir)
    bad = []
    for line in (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = out / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    return bad


def read_assignments(out_dir: str | Path) -> list[dict]:
    with open(Path(out_dir) / "assignments.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def holdout_keys(out_dir: str | Path) -> set[str]:
    """manifest 의 holdout image_key 집합 — 확정 단계의 동결 holdout 입력(A1)."""
    if verify_manifest(out_dir):
        raise ValueError(f"{out_dir}: SHA256SUMS mismatch")
    return {r["image_key"] for r in read_assignments(out_dir) if r["bucket"] == "holdout"}


def write_key_list(path: str | Path, keys) -> None:
    """노출 원장 등 image_key 목록 CSV(헤더 image_key, 정렬). 덮어쓰기 없음."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(_csv(["image_key"], ([k] for k in sorted(set(keys)))))


def read_key_list(path: str | Path) -> set[str]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "image_key" not in rows[0]:
        raise ValueError(f"{path}: header must be image_key")
    return {r["image_key"] for r in rows}

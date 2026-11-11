"""서브셋 선정 — 구현 규약 manifest 의 필터일 뿐 다시 나누지 않는다.

E01 파일럿용 기본값: 한 방식(scheme)의 사일로 train + val 만. test · holdout 은 요청 자체를 거부한다
(평가 자산 격리, 승인 조건). 묶음 일부만 뽑아도 칸이 같으므로 누수는 생기지 않는다.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from data.class_map import load_class_map
from data.manifest import read_assignments, verify_manifest

ALLOWED_SPLITS = ("train", "val")


@dataclass(frozen=True)
class SubsetConfig:
    subset_version: str = "a-subset-v1"
    scheme: str = "noniid"
    splits: tuple[str, ...] = ("train", "val")
    det_train_per_class: int = 300
    train_frac: float = 0.70
    val_frac: float = 0.15
    normal_train_frac: float = 0.10
    normal_val_per_split: int = 100
    max_per_group: int = 20
    calib_n: int = 200
    seed: int = 20261024
    shard_max_bytes: int = 2 * 1024**3
    det_classes: tuple[int, ...] | None = None  # 과제 보기(검출 클래스 부분집합). None = 8종 전부
    normal_train_count: int | None = None  # 정해진 수. None 이면 normal_train_frac 규칙


def load_subset_config(path, overrides: dict | None = None) -> SubsetConfig:
    """YAML → SubsetConfig. 목록 값은 tuple 로, 모르는 키는 거부."""
    from dataclasses import fields

    import yaml

    raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}) | (overrides or {})
    unknown = set(raw) - {f.name for f in fields(SubsetConfig)}
    if unknown:
        raise ValueError(f"subset config: unknown keys {sorted(unknown)}")
    for k in ("splits", "det_classes"):
        if raw.get(k) is not None:
            raw[k] = tuple(raw[k])
    return SubsetConfig(**raw)


def task_classes(cfg: SubsetConfig, cmap=None) -> tuple[int, ...]:
    """과제 보기의 검출 클래스(aihub_id, det_index 순). 검출 클래스가 아니면 거부."""
    cmap = cmap or load_class_map()
    if cfg.det_classes is None:
        return cmap.detection_ids
    task = tuple(sorted(set(cfg.det_classes), key=lambda c: cmap.by_id[c].det_index
                        if c in cmap.by_id and cmap.by_id[c].det_index is not None else -1))
    if not task or any(c not in cmap.detection_ids for c in task):
        raise ValueError(f"subset: det_classes must be detection classes, got {cfg.det_classes}")
    return task


@dataclass
class Selection:
    rows: list[dict]
    calib: list[str]
    exposure: list[str]
    report: dict
    config: dict


def _read_images(manifest_dir: Path) -> dict[str, dict]:
    with open(manifest_dir / "images.csv", encoding="utf-8", newline="") as fh:
        return {r["image_key"]: r for r in csv.DictReader(fh)}


class _Picker:
    """묶음 라운드로빈 선택. 묶음당 상한은 한 split 안에서 공유한다."""

    def __init__(self, rows, max_per_group):
        self.rows = rows
        self.max_per_group = max_per_group
        self.taken = defaultdict(int)
        self.selected: set[str] = set()

    def take(self, candidates: list[str], need: int, rng) -> int:
        """candidates 에서 need 개를 더 고른다(이미 고른 것은 센다). 고른 총수를 돌려준다."""
        have = sum(1 for k in candidates if k in self.selected)
        by_group = defaultdict(list)
        for k in sorted(candidates):
            if k not in self.selected:
                by_group[self.rows[k]["group_id"]].append(k)
        order = sorted(by_group)
        order = [order[i] for i in rng.permutation(len(order))]
        progress = True
        while have < need and progress:
            progress = False
            for gid in order:
                if have >= need:
                    break
                if by_group[gid] and self.taken[gid] < self.max_per_group:
                    k = by_group[gid].pop(0)
                    self.selected.add(k)
                    self.taken[gid] += 1
                    have += 1
                    progress = True
        return have


def select_subset(manifest_dir: str | Path, cfg: SubsetConfig) -> Selection:
    manifest_dir = Path(manifest_dir)
    bad_splits = set(cfg.splits) - set(ALLOWED_SPLITS)
    if bad_splits:
        raise ValueError(f"subset: splits {sorted(bad_splits)} are evaluation assets — refused")
    if verify_manifest(manifest_dir):
        raise ValueError(f"{manifest_dir}: SHA256SUMS mismatch")
    cmap = load_class_map()
    det_ids = set(cmap.detection_ids)
    task = task_classes(cfg, cmap)
    rows = _read_images(manifest_dir)
    cell = {a["image_key"]: (a["bucket"], a["split"]) for a in read_assignments(manifest_dir)
            if a["scheme"] == cfg.scheme}
    cats = {k: {int(c) for c in r["category_ids"].split("|") if c} for k, r in rows.items()}
    eligible = {k for k, (bucket, split) in cell.items()
                if bucket != "holdout" and split in cfg.splits and rows[k]["task_det"] == "1"
                and not rows[k]["quarantine"]}
    report = {"det": {}, "normal": {}, "excluded_other_classes": {}}
    chosen: dict[str, str] = {}
    for s_idx, split in enumerate(cfg.splits):
        picker = _Picker(rows, cfg.max_per_group)
        in_split = sorted(k for k in eligible if cell[k][1] == split)
        det_all = [k for k in in_split if cats[k] & det_ids and cmap.background_id not in cats[k]]
        # 과제 밖 결함이 하나라도 있는 이미지는 뺀다(구현 규약 — 보류 · 제외)
        det = [k for k in det_all if (cats[k] & det_ids) <= set(task)]
        report["excluded_other_classes"][split] = len(det_all) - len(det)
        normal = [k for k in in_split if cats[k] == {cmap.background_id}]
        n_det = (cfg.det_train_per_class if split == "train"
                 else round(cfg.det_train_per_class * cfg.val_frac / cfg.train_frac))
        rep = {}
        for c in task:
            cand = [k for k in det if c in cats[k]]
            got = picker.take(cand, n_det, np.random.default_rng([cfg.seed, s_idx, c]))
            rep[str(c)] = {"requested": n_det, "selected": got, "shortfall": max(n_det - got, 0)}
        report["det"][split] = rep
        n_det_selected = len(picker.selected)
        if split != "train":
            n_norm = cfg.normal_val_per_split
        elif cfg.normal_train_count is not None:
            n_norm = cfg.normal_train_count
        else:
            n_norm = round(cfg.normal_train_frac * n_det_selected)
        report["normal"][split] = _take_normals(picker, normal, rows, n_norm,
                                                cfg.seed, s_idx)
        for k in picker.selected:
            chosen[k] = split
    train = sorted(k for k, s in chosen.items() if s == "train")
    rng = np.random.default_rng([cfg.seed, 99])
    n_cal = min(cfg.calib_n, len(train))
    calib = sorted(train[i] for i in rng.choice(len(train), size=n_cal, replace=False)) \
        if n_cal else []
    out_rows = []
    for k in sorted(chosen, key=lambda k: (chosen[k], k)):
        out_rows.append({**rows[k], "scheme": cfg.scheme, "bucket": cell[k][0],
                         "split": cell[k][1]})
    return Selection(out_rows, calib, sorted(set(chosen) | set(calib)), report,
                     asdict(cfg) | {"splits": list(cfg.splits), "task_classes": list(task)})


def _take_normals(picker: _Picker, normal: list[str], rows, need: int, seed: int, s_idx: int):
    """부위별 균등 할당. 어떤 부위가 모자라면 남은 몫을 다른 부위로 돌린다."""
    by_part = defaultdict(list)
    for k in normal:
        by_part[rows[k]["part"]].append(k)
    parts = sorted(by_part)
    got = dict.fromkeys(parts, 0)
    remaining = need
    while remaining > 0:
        open_parts = [p for p in parts if got[p] < len(by_part[p])]
        if not open_parts:
            break
        share, extra = divmod(remaining, len(open_parts))
        progressed = 0
        for i, p in enumerate(open_parts):
            want = got[p] + share + (1 if i < extra else 0)
            rng = np.random.default_rng([seed, s_idx, 101, parts.index(p)])
            before = got[p]
            got[p] = picker.take(by_part[p], want, rng)
            progressed += got[p] - before
        remaining = need - sum(got.values())
        if progressed == 0:
            break
    return {"requested": need, "selected": sum(got.values()),
            "shortfall": max(need - sum(got.values()), 0), "by_part": got}

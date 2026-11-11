"""스크래치 우선 pool v1 — 검토 책임자 보충(1024e-1)의 pool 정의를 감사 이미지 표에 적용한다.

scratch pool = 302 보유 · 부위 ∉ exclude_parts · 스크래치 상자 최대 면적비 ≥ min_max_area_ratio.
part_tier = flat_hull(flat_parts) / cabin_engine(그 밖). 정상 pool = normal_archives 의 101 이미지 전부.
group_id 는 **전체 모집단**(모든 클래스)에서 만든 묶음(R2 촬영일 + 부위 + 연속 시각, R4)이다 — 스크래치만으로
묶으면 사이의 다른 클래스 이미지가 빠져 한 세션이 갈라진다(구현 규약). 고정 시험셋 후보 =
test_candidate_tiers 이미지를 담은 묶음의 pool 이미지 전부. 산출물은 파일 단위 상세라 미추적 폴더에만 쓴다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

from data.class_map import load_class_map
from data.split import SplitConfig, candidate_groups, load_split_config

DEFAULT_CONFIG_PATH = (Path(__file__).resolve().parent.parent / "configs" / "data"
                       / "scratch_pool.yaml")
POOL_FILES = ("scratch_pool_v1.jsonl", "normal_pool_v1.jsonl", "pool_summary.json")


@dataclass(frozen=True)
class ScratchPoolConfig:
    pool_version: str = "scratch-pool-v1"
    target_class: int = 302
    exclude_parts: tuple[str, ...] = ("파이프",)
    min_max_area_ratio: float = 0.02
    flat_parts: tuple[str, ...] = ("외판", "갑판", "선수", "선미", "해치커버")
    test_candidate_tiers: tuple[str, ...] = ("flat_hull",)
    normal_archives: tuple[str, ...] = ("VL_양품_외판.zip", "VL_양품_갑판.zip", "VL_양품_선실.zip")
    group_gap_minutes: float = 5
    group_day_bounded: bool = True


def load_pool_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ScratchPoolConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - {f.name for f in fields(ScratchPoolConfig)}
    if unknown:
        raise ValueError(f"pool config: unknown keys {sorted(unknown)}")
    for k in ("exclude_parts", "flat_parts", "test_candidate_tiers", "normal_archives"):
        if k in raw:
            raw[k] = tuple(raw[k])
    return ScratchPoolConfig(**raw)


@dataclass
class Pools:
    scratch: list[dict]
    normal: list[dict]
    summary: dict


def _tier(part, cfg: ScratchPoolConfig) -> str:
    return "flat_hull" if part in cfg.flat_parts else "cabin_engine"


def build_pools(images, cfg: ScratchPoolConfig, split_cfg: SplitConfig) -> Pools:
    cmap = load_class_map()
    target_det = cmap.by_id[cfg.target_class].det_index
    gcfg = replace(split_cfg, r2_gap_minutes=cfg.group_gap_minutes,
                   r2_day_bounded=cfg.group_day_bounded)
    cg = candidate_groups(images, gcfg)
    group_of, rule_version = cg["groups"], cg["stats"]["rule_version"]
    by_key = {}
    for r in sorted(images, key=lambda r: (r.image_key, r.doc_ref)):
        by_key.setdefault(r.image_key, r)
    excluded = Counter()
    scratch, normal = [], []
    for key, r in sorted(by_key.items()):
        base = {"image_key": key, "official_split": r.official_split, "label_archive": r.archive,
                "label_member": r.member, "label_member_sha256": r.label_member_sha256,
                "width": r.width, "height": r.height, "part": r.part,
                "part_tier": _tier(r.part, cfg), "date_captured": r.date_captured,
                "group_id": group_of[key], "capture_source": r.capture_source}
        if cfg.target_class in r.category_ids:
            if r.quarantine:
                excluded["quarantine"] += 1
                continue
            if r.part in cfg.exclude_parts:
                excluded["part"] += 1
                continue
            boxes = [list(b[1:]) for b in r.det_boxes if b[0] == target_det]
            area = r.width * r.height
            ratio = max((b[2] * b[3] / area for b in boxes), default=0.0)
            if ratio < cfg.min_max_area_ratio:
                excluded["area"] += 1
                continue
            scratch.append({**base, "n_scratch_boxes": len(boxes), "scratch_boxes": boxes,
                            "max_area_ratio": round(ratio, 6),
                            "other_class_ids": [c for c in r.category_ids
                                                if c != cfg.target_class]})
        elif (r.category_ids == (cmap.background_id,) and r.archive in cfg.normal_archives
              and not r.quarantine):
            normal.append(base)
    cand_groups = {p["group_id"] for p in scratch if p["part_tier"] in cfg.test_candidate_tiers}
    for p in scratch:
        p["test_candidate"] = p["group_id"] in cand_groups
    return Pools(scratch, normal, _summary(scratch, normal, excluded, cfg, rule_version, cmap))


def _summary(scratch, normal, excluded, cfg, rule_version, cmap) -> dict:
    def by(rows, *keys):
        out = defaultdict(Counter)
        for p in rows:
            out[p[keys[0]]][p[keys[1]]] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}

    def groups(rows, key):
        g = defaultdict(set)
        for p in rows:
            g[p[key]].add(p["group_id"])
        return {k: len(v) for k, v in sorted(g.items())}

    def days(rows, key):
        d = defaultdict(set)
        for p in rows:
            d[p[key]].add(p["date_captured"][:10])
        return {k: len(v) for k, v in sorted(d.items())}

    lines = sorted({f"{p['label_archive']}\t{p['label_member']}\t{p['label_member_sha256']}\n"
                    for p in scratch + normal})
    cand = [p for p in scratch if p["test_candidate"]]
    return {
        "pool_version": cfg.pool_version, "config": asdict(cfg),
        "class_map_version": cmap.version, "class_map_digest": cmap.digest(),
        "group_rule_version": rule_version,
        "input_digest": hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(),
        "scratch": {
            "images": len(scratch), "boxes": sum(p["n_scratch_boxes"] for p in scratch),
            "by_tier_split": by(scratch, "part_tier", "official_split"),
            "by_part": dict(sorted(Counter(p["part"] for p in scratch).items())),
            "groups_by_tier": groups(scratch, "part_tier"), "days_by_tier": days(scratch, "part_tier"),
            "excluded": dict(sorted(excluded.items())),
            "mixed_class_images": sum(1 for p in scratch if p["other_class_ids"]),
            "test_candidates": {"images": len(cand),
                                "groups": len({p["group_id"] for p in cand})},
        },
        "normal": {"images": len(normal), "by_part": dict(sorted(Counter(p["part"] for p in normal).items())),
                   "by_tier_split": by(normal, "part_tier", "official_split"),
                   "groups_by_tier": groups(normal, "part_tier")},
    }


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf-8")


def write_pools(pools: Pools, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists — pools are never overwritten")
    files = {"scratch_pool_v1.jsonl": _jsonl(pools.scratch),
             "normal_pool_v1.jsonl": _jsonl(pools.normal),
             "pool_summary.json": (json.dumps(pools.summary, ensure_ascii=False, sort_keys=True,
                                              indent=1) + "\n").encode("utf-8")}
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n"
                                            for n, d in sorted(files.items())), encoding="utf-8")
    return out


def main(argv=None) -> int:
    from data.audit import read_images_csv
    from data.paths import NOVA_DATA_ROOT, RealDataAccessDenied, check_audit_output_dir

    ap = argparse.ArgumentParser(description="스크래치 우선 pool v1 생성(감사 이미지 표 → jsonl)")
    ap.add_argument("--audit-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=NOVA_DATA_ROOT)
    args = ap.parse_args(argv)
    try:
        out = check_audit_output_dir(args.out, data_root=args.data_root)
    except (RealDataAccessDenied, FileExistsError) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    pools = build_pools(read_images_csv(args.audit_dir / "audit_images.csv"), load_pool_config(),
                        load_split_config())
    write_pools(pools, out)
    s = pools.summary
    print(f"scratch pool {s['scratch']['images']} (시험 후보 {s['scratch']['test_candidates']}), "
          f"normal pool {s['normal']['images']} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

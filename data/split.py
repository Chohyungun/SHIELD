"""누수 차단 분할 — 구현 규약 (2판: A1 동결 holdout · A3 승인 상태 · A4 하한 투영).

순서: 후보 묶음(union-find) → 공통 보류(holdout) → 3 사일로(IID · Non-IID, holdout 공통) →
사일로 안 train/val/test. 묶음은 쪼개지 않는다. 묶음은 격리 이미지까지 포함한 전체 이미지로
만든다(격리 이미지를 거친 연결도 끊지 않는다). 배정은 격리되지 않은 이미지만 받는다.

결정성: 묶음 id 는 구성원 image_key 로 정해지고, 처리 순서는 묶음 id 정렬 + split_seed 에서
나온 고정 난수 흐름으로만 정한다. 입력 순서 · 시각과 무관하다.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml

from data.archives import load_archive_rules
from data.class_map import ClassMap, load_class_map
from data.schema import parse_captured_at

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "data" / "split.yaml"
MANIFEST_VERSION = "a-manifest-v1"
SPLITS = ("train", "val", "test")
SCHEMES = ("iid", "noniid")
ORIGINS = ("Training", "Validation", "unknown")
RULE_STRENGTH = {"R0": 5, "R1": 4, "R4": 3, "R2": 2, "R3": 1}
GROUP_STATEMENT = ("묶음은 date_captured · 파일명 · part · 유사도로 만든 후보 묶음이며 "
                   "원선박 · 촬영 세션 단위 독립성을 증명하지 않는다.")
DUP_REASON = "A05.dup_file_name"
EXCLUDED_REASON = "class_excluded"


@dataclass(frozen=True)
class SplitConfig:
    split_version: str = "a-split-v1"
    split_seed: int = 20261024
    holdout_frac: float = 0.10
    holdout_tol: float = 0.015
    holdout_class_band: tuple[float, float] = (0.07, 0.13)
    n_silos: int = 3
    within_silo: dict = field(default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15})
    noniid_alpha: float = 0.5
    noniid_floor: float = 0.05
    weights: dict = field(default_factory=lambda: {"total": 1.0, "class": 1.0, "origin": 0.5,
                                                   "part": 0.25})
    group_rules: tuple[str, ...] = ("R2", "R4")
    r2_gap_minutes: float = 30
    r2_day_bounded: bool = False  # 참이면 R2 연쇄를 촬영일 경계에서 끊는다(촬영일 + 부위 + 연속 시각)
    max_group_frac: float = 0.02
    min_groups_full: int = 10
    approvals: dict = field(default_factory=dict)
    exclude_classes: tuple[int, ...] = ()

    def digest(self) -> str:
        canon = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def load_split_config(path: str | Path = DEFAULT_CONFIG_PATH) -> SplitConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - {f.name for f in fields(SplitConfig)}
    if unknown:
        raise ValueError(f"split config: unknown keys {sorted(unknown)}")
    for key in ("holdout_class_band", "group_rules", "exclude_classes"):
        if key in raw:
            raw[key] = tuple(raw[key])
    raw["approvals"] = dict(raw.get("approvals") or {})
    cfg = SplitConfig(**raw)
    if cfg.n_silos * cfg.noniid_floor > 1:
        raise ValueError("split config: n_silos * noniid_floor > 1")
    if abs(sum(cfg.within_silo[s] for s in SPLITS) - 1) > 1e-9:
        raise ValueError("split config: within_silo must sum to 1")
    return cfg


def project_floor(p, floor: float) -> np.ndarray:
    """{q : q_i ≥ floor, Σq = 1} 위로의 유클리드 투영. 해는 q_i = max(p_i − τ, floor)."""
    p = np.asarray(p, dtype=float)
    k = len(p)
    if k * floor > 1 + 1e-12:
        raise ValueError(f"infeasible floor {floor} for {k} parts")
    free = np.ones(k, dtype=bool)
    while True:
        tau = (p[free].sum() + floor * (~free).sum() - 1) / free.sum()
        q = np.where(free, p - tau, floor)
        below = free & (q < floor)
        if not below.any():
            return q
        free &= ~below


def key_set_digest(keys) -> str:
    return hashlib.sha256("".join(f"{k}\n" for k in sorted(keys)).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- 묶음


class _UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


@dataclass(frozen=True)
class _Node:
    key: str
    captured_at: datetime | None
    token2: str | None
    part: str | None
    poly_sig: str


def _chain(items, rule, out):
    for a, b in pairwise(items):
        out.append((a, b, rule))


def build_links(nodes: dict[str, _Node], cfg: SplitConfig, relations) -> tuple[list, int]:
    links: list[tuple[str, str, str]] = []
    if "R2" in cfg.group_rules:
        buckets = defaultdict(list)
        for n in nodes.values():
            if n.captured_at is not None and n.token2 is not None:
                day = n.captured_at.date() if cfg.r2_day_bounded else None
                buckets[(n.token2, n.part, day)].append(n)
        gap = timedelta(minutes=cfg.r2_gap_minutes)
        for items in buckets.values():
            items.sort(key=lambda n: (n.captured_at, n.key))
            for a, b in pairwise(items):
                if b.captured_at - a.captured_at <= gap:
                    links.append((a.key, b.key, "R2"))
    if "R3" in cfg.group_rules:
        buckets = defaultdict(list)
        for n in nodes.values():
            if n.captured_at is not None:
                buckets[(n.captured_at.date(), n.part)].append(n.key)
        for items in buckets.values():
            _chain(sorted(items), "R3", links)
    if "R4" in cfg.group_rules:
        buckets = defaultdict(list)
        for n in nodes.values():
            if n.poly_sig:
                buckets[n.poly_sig].append(n.key)
        for items in buckets.values():
            _chain(sorted(items), "R4", links)
    unknown = 0
    for a, b, rule in relations:
        if a in nodes and b in nodes:
            if a != b:
                links.append((min(a, b), max(a, b), rule))
        else:
            unknown += 1
    return sorted(set(links)), unknown


# --------------------------------------------------------------------------- 결과


@dataclass
class SplitResult:
    status: str  # OK | NEEDS_APPROVAL | FATAL | REJECTED(배정 뒤 노출 격리 검사 실패)
    codes: list[dict]
    rows: list[dict]
    groups: dict[str, str]
    relations: list[tuple[str, str, str]]
    assignments: list[tuple[str, str, str, str]]  # (image_key, scheme, bucket, split)
    report: dict
    independence: dict
    meta: dict
    exposed: frozenset = frozenset()  # 설계 노출 image_key(노출 원장 · 앵커 · 기열람 표본)


@dataclass
class _Group:
    gid: str
    members: list[str]  # 전체(격리 포함)
    assignable: list[str]
    vec: np.ndarray = None
    classes: frozenset = frozenset()
    evidence: str = "single"
    rank: dict = field(default_factory=dict)


def _greedy(groups, targets, counts, weights, order_key, forbid=None):
    """각 묶음을 넣었을 때 '목표 대비 상대 오차 제곱의 가중합'이 가장 적게 늘어나는 칸에 넣는다.

    부족분 최대 규칙과 달리 큰 묶음이 작은 칸(holdout 등)을 넘치게 채우지 않는다. 목표 0 인
    성분은 절대 오차로 센다. 동률이면 이미지 수 상대 부족분이 큰 칸, 그다음 칸 번호 순.
    forbid = {gid: {칸 번호}} 는 그 묶음이 들어갈 수 없는 칸(설계 노출 묶음의 holdout · test).
    counts 를 갱신하고 {gid: 칸 번호} 를 돌려준다.
    """
    placed = {}
    pos = targets > 0
    safe = np.where(pos, targets, 1.0)
    for g in sorted(groups, key=order_key):
        before = ((counts - targets) / safe) ** 2
        after = ((counts + g.vec - targets) / safe) ** 2
        cost = ((after - before) * weights).sum(axis=1)
        rel = (targets[:, 0] - counts[:, 0]) / safe[:, 0]
        banned = (forbid or {}).get(g.gid, set())
        allowed = [i for i in range(len(targets)) if i not in banned]
        b = min(allowed, key=lambda i: (cost[i], -rel[i], i))
        counts[b] += g.vec
        placed[g.gid] = b
    return placed


class _Splitter:
    def __init__(self, images, cfg: SplitConfig, cmap: ClassMap, stage, relations, frozen,
                 exposed, audit_summary):
        self.cfg, self.cmap, self.stage = cfg, cmap, stage
        self.frozen = set(frozen) if frozen is not None else None
        self.exposed = set(exposed)
        self.audit_summary = audit_summary or {}
        self.parts = load_archive_rules().parts
        self.raw_images = list(images)
        self.relations_in = list(relations)
        self.codes: dict[str, str] = {}  # code → approval | fatal

    # ---- 입력 정리
    def collapse(self):
        by_key = defaultdict(list)
        for r in self.raw_images:
            by_key[r.image_key].append(r)
        self.recs, self.reasons = {}, {}
        excluded = set(self.cfg.exclude_classes)
        for key in sorted(by_key):
            rows = sorted(by_key[key], key=lambda r: r.doc_ref)
            why = {c for r in rows for c in r.quarantine.split("|") if c}
            if len(rows) > 1:
                why.add(DUP_REASON)
            if excluded & set(rows[0].category_ids):
                why.add(EXCLUDED_REASON)
            self.recs[key] = rows[0]
            self.reasons[key] = why
        self.assignable = {k for k, why in self.reasons.items() if not why}

    def make_groups(self):
        nodes = {k: _Node(k, parse_captured_at(r.date_captured), r.fname_token2, r.part,
                          r.poly_sig) for k, r in self.recs.items()}
        self.links, self.unknown_rel = build_links(nodes, self.cfg, self.relations_in)
        uf = _UnionFind(nodes)
        for a, b, _ in self.links:
            uf.union(a, b)
        comp = defaultdict(list)
        for k in sorted(nodes):
            comp[uf.find(k)].append(k)
        strength = {}
        for a, b, rule in self.links:
            root = uf.find(a)
            strength[root] = max(strength.get(root, 0), RULE_STRENGTH.get(rule, 0))
        name = {v: k for k, v in RULE_STRENGTH.items()}
        self.groups: dict[str, _Group] = {}
        self.group_of: dict[str, str] = {}
        for root, members in comp.items():
            gid = "g_" + key_set_digest(members)[:12]
            g = _Group(gid, members, [m for m in members if m in self.assignable])
            g.evidence = name.get(strength.get(root, 0), "single")
            self.groups[gid] = g
            for m in members:
                self.group_of[m] = gid
        rules = []
        for r in self.cfg.group_rules:
            if r == "R2":
                day = ",day" if self.cfg.r2_day_bounded else ""
                rules.append(f"R2({self.cfg.r2_gap_minutes:g}m{day})")
            else:
                rules.append(r)
        rules += sorted({rule for _, _, rule in self.relations_in} - set(self.cfg.group_rules))
        self.group_rule_version = "g1:" + "+".join(rules)

    def vectors(self):
        self.classes = sorted({c for k in self.assignable for c in self.recs[k].category_ids})
        cidx = {c: i for i, c in enumerate(self.classes)}
        n_c, n_o = len(self.classes), len(ORIGINS)
        parts = list(self.parts) + ["other"]
        pidx = {p: i for i, p in enumerate(parts)}
        dim = 1 + n_c + n_o + len(parts)
        w = self.cfg.weights
        self.weights = np.array([w["total"]] + [w["class"]] * n_c + [w["origin"]] * n_o
                                + [w["part"]] * len(parts))
        self.sl_class = slice(1, 1 + n_c)
        self.sl_origin = slice(1 + n_c, 1 + n_c + n_o)
        for g in self.groups.values():
            v = np.zeros(dim)
            for k in g.assignable:
                r = self.recs[k]
                v[0] += 1
                for c in r.category_ids:
                    v[1 + cidx[c]] += 1
                v[1 + n_c + ORIGINS.index(r.official_split if r.official_split in ORIGINS
                                          else "unknown")] += 1
                v[1 + n_c + n_o + pidx.get(r.part, pidx["other"])] += 1
            g.vec = v
            g.classes = frozenset(c for k in g.assignable for c in self.recs[k].category_ids)
        self.live = sorted((g for g in self.groups.values() if g.assignable), key=lambda g: g.gid)
        self.total = sum((g.vec for g in self.live), np.zeros(dim))

    # ---- 게이트(A3)
    def gate(self):
        cfg = self.cfg
        if any(DUP_REASON in why for why in self.reasons.values()):
            self.codes["dup_file_name"] = "approval"
        rate = self.audit_summary.get("parse_failure_rate")
        rate_max = self.audit_summary.get("config", {}).get("parse_failure_rate_max", 0.001)
        if rate is not None and rate > rate_max:
            self.codes["parse_failure_rate"] = "approval"
        n_total = self.total[0]
        if self.live and max(g.vec[0] for g in self.live) / n_total > cfg.max_group_frac:
            self.codes["giant_group"] = "approval"
        self.groups_per_class = {c: sum(1 for g in self.live if c in g.classes)
                                 for c in self.classes}
        self.sparse = []
        for c, n in self.groups_per_class.items():
            if n < 2:
                self.codes[f"class_too_few_groups:{c}"] = "fatal"
            elif n < cfg.min_groups_full:
                self.codes[f"sparse_class:{c}"] = "approval"
                if f"sparse_class:{c}" in cfg.approvals:
                    self.sparse.append(c)
        if self.frozen is not None and self.frozen & self.exposed:
            self.codes["exposed_in_frozen_holdout"] = "fatal"
        if self.exposed - set(self.recs):
            self.codes["exposure_unresolved"] = "fatal"  # 목록의 이미지가 모집단에 없다
        self.exposed_gids = {self.group_of[k] for k in self.exposed if k in self.group_of}

    def rng(self, *stream):
        return np.random.default_rng([self.cfg.split_seed, *stream])

    def ranks(self, groups, *stream):
        perm = self.rng(*stream).permutation(len(groups))
        return {g.gid: int(perm[i]) for i, g in enumerate(groups)}

    def order_key(self, rank):
        rarity = {c: self.total[self.sl_class][i] for i, c in enumerate(self.classes)}

        def key(g):
            rare = min((rarity[c] for c in g.classes), default=float("inf"))
            return (rare, -g.vec[0], rank[g.gid])
        return key

    # ---- holdout
    def holdout(self):
        cfg = self.cfg
        self.sparse_pool = {}
        if self.frozen is not None:
            hold = {g.gid for g in self.live
                    if any(m in self.frozen for m in g.members)
                    and not any(m in self.exposed for m in g.members)}
        else:
            rank = self.ranks(self.live, 1)
            # 설계 노출 묶음은 holdout 후보가 아니다 — 처음부터 pool 쪽에 둔다.
            hold, pool = set(), {g.gid for g in self.live if g.gid in self.exposed_gids}
            for c in sorted(self.sparse):
                cgroups = sorted((g for g in self.live if c in g.classes
                                  and g.gid not in hold | pool), key=lambda g: rank[g.gid])
                if cgroups and not any(c in self.groups[h].classes for h in hold):
                    hold.add(cgroups[0].gid)
                    cgroups = cgroups[1:]
                pool |= {g.gid for g in cgroups}
            rest = [g for g in self.live if g.gid not in hold | pool]
            f = np.array([cfg.holdout_frac, 1 - cfg.holdout_frac])[:, None]
            targets = f * self.total
            counts = np.zeros_like(targets)
            for gid in hold:
                counts[0] += self.groups[gid].vec
            for gid in pool:
                counts[1] += self.groups[gid].vec
            placed = _greedy(rest, targets, counts, self.weights, self.order_key(rank))
            hold |= {gid for gid, b in placed.items() if b == 0}
        self.hold = hold
        for c in sorted(self.sparse):
            self.sparse_pool[c] = [g for g in sorted(self.live, key=lambda g: g.gid)
                                   if c in g.classes and g.gid not in hold]
        n_h = sum(self.groups[g].vec[0] for g in hold)
        frac = n_h / self.total[0]
        bad = abs(frac - cfg.holdout_frac) > cfg.holdout_tol + 1e-12
        lo, hi = cfg.holdout_class_band
        for i, c in enumerate(self.classes):
            if self.groups_per_class[c] >= cfg.min_groups_full:
                cf = sum(self.groups[g].vec[1 + i] for g in hold) / self.total[1 + i]
                bad |= not (lo - 1e-12 <= cf <= hi + 1e-12)
        if bad:
            self.codes["holdout_ratio_drift"] = "approval"

    # ---- 사일로
    def silo_targets(self, scheme, pool_total):
        k = self.cfg.n_silos
        if scheme == "iid":
            return np.tile(pool_total / k, (k, 1)), None
        rng = self.rng(2)
        q = {}
        for c in self.classes:
            if c == self.cmap.background_id:
                q[c] = np.full(k, 1 / k)
            else:
                q[c] = project_floor(rng.dirichlet([self.cfg.noniid_alpha] * k),
                                     self.cfg.noniid_floor)
        t = np.zeros((k, len(pool_total)))
        for i, c in enumerate(self.classes):
            t[:, 1 + i] = q[c] * pool_total[1 + i]
        cls_total = pool_total[self.sl_class].sum()
        share = t[:, self.sl_class].sum(axis=1) / cls_total if cls_total else np.full(k, 1 / k)
        for d in [0, *range(self.sl_origin.start, len(pool_total))]:
            t[:, d] = share * pool_total[d]
        return t, q

    def assign_scheme(self, s_idx, scheme):
        cfg, k = self.cfg, self.cfg.n_silos
        pool = [g for g in self.live if g.gid not in self.hold]
        pool_total = sum((g.vec for g in pool), np.zeros_like(self.total))
        targets, q = self.silo_targets(scheme, pool_total)
        silo_of, split_of = {}, {}
        counts = np.zeros_like(targets)
        cell_has = defaultdict(set)  # (silo, split) → classes
        for c in sorted(self.sparse):
            order = list(range(k)) if scheme == "iid" else sorted(range(k), key=lambda i: (-q[c][i], i))
            cells = [(s, sp) for sp in ("train", "test", "val") for s in order]
            queue = [g for g in self.sparse_pool[c] if g.gid not in silo_of]
            for cell in cells:
                if not queue:
                    break
                if c in cell_has[cell]:
                    continue
                ok = [g for g in queue if not (cell[1] == "test" and g.gid in self.exposed_gids)]
                if not ok:
                    continue
                g = ok[0]
                queue.remove(g)
                silo_of[g.gid], split_of[g.gid] = cell
                counts[cell[0]] += g.vec
                cell_has[cell] |= g.classes
        rest = [g for g in pool if g.gid not in silo_of]
        placed = _greedy(rest, targets, counts, self.weights,
                         self.order_key(self.ranks(pool, 3 + s_idx)))
        silo_of.update(placed)
        f = np.array([cfg.within_silo[s] for s in SPLITS])[:, None]
        for s in range(k):
            members = [g for g in pool if silo_of[g.gid] == s]
            total = sum((g.vec for g in members), np.zeros_like(self.total))
            sp_counts = np.zeros((len(SPLITS), len(total)))
            for g in members:
                if g.gid in split_of:
                    sp_counts[SPLITS.index(split_of[g.gid])] += g.vec
            rest = [g for g in members if g.gid not in split_of]
            test_idx = SPLITS.index("test")
            forbid = {g.gid: {test_idx} for g in rest if g.gid in self.exposed_gids}
            placed = _greedy(rest, f * total, sp_counts, self.weights,
                             self.order_key(self.ranks(members, 5, s_idx, s)), forbid)
            for gid, b in placed.items():
                split_of[gid] = SPLITS[b]
        return silo_of, split_of, q

    # ---- 전체
    def run(self) -> SplitResult:
        self.collapse()
        self.make_groups()
        self.vectors()
        self.gate()
        fatal = any(kind == "fatal" for kind in self.codes.values())
        assignments, schemes, q_all = [], {}, {}
        if not fatal:
            self.holdout()
            for s_idx, scheme in enumerate(SCHEMES):
                silo_of, split_of, q = self.assign_scheme(s_idx, scheme)
                schemes[scheme] = (silo_of, split_of)
                q_all[scheme] = q
                for g in self.live:
                    for key in g.assignable:
                        if g.gid in self.hold:
                            assignments.append((key, scheme, "holdout", "holdout"))
                        else:
                            assignments.append((key, scheme, f"s{silo_of[g.gid] + 1}",
                                                split_of[g.gid]))
        codes = [{"code": c, "kind": kind,
                  "approved_by": self.cfg.approvals.get(c) if kind == "approval" else None}
                 for c, kind in sorted(self.codes.items())]
        if fatal:
            status = "FATAL"
        elif any(c["kind"] == "approval" and c["approved_by"] is None for c in codes):
            status = "NEEDS_APPROVAL"
        else:
            status = "OK"
        assignments.sort(key=lambda a: (a[1], a[0]))
        if status == "OK" and _exposure_violations(assignments, self.group_of, self.exposed):
            # 배정 규칙이 막아야 하지만, 막지 못했으면 결과를 쓰지 않는다(이중 잠금).
            self.codes["exposed_in_eval"] = "rejected"
            codes.append({"code": "exposed_in_eval", "kind": "rejected", "approved_by": None})
            status = "REJECTED"
        report = self.report(status, codes, assignments, q_all)
        if status != "OK":
            assignments = []
        independence = self.independence_record(assignments)
        return SplitResult(status, codes, self.rows(), dict(sorted(self.group_of.items())),
                           self.links, assignments, report, independence,
                           self.meta(codes, independence), frozenset(self.exposed))

    # ---- 산출 표
    def rows(self) -> list[dict]:
        out = []
        for key, r in self.recs.items():
            g = self.groups[self.group_of[key]]
            why = sorted(self.reasons[key])
            ok = not why
            out.append({
                "image_key": key, "official_split": r.official_split, "label_archive": r.archive,
                "label_member": r.member, "label_member_sha256": r.label_member_sha256,
                "image_archive": "", "image_member": "", "image_sha256": "",
                "width": r.width, "height": r.height, "width_actual": "", "height_actual": "",
                "exif_orientation": "", "category_ids": tuple(r.category_ids),
                "n_annotations": r.n_annotations, "part": r.part, "quality": r.quality,
                "date_captured": r.date_captured, "fname_prefix": r.fname_prefix,
                "fname_token2": r.fname_token2, "dhash64": "", "group_id": g.gid,
                "group_rule_version": self.group_rule_version, "group_evidence": g.evidence,
                "task_det": r.task_det if ok else 0, "task_cls": r.task_cls if ok else 0,
                "quarantine": "|".join(why), "capture_source": r.capture_source,
            })
        return out

    def report(self, status, codes, assignments, q_all) -> dict:
        cfg, recs = self.cfg, self.recs
        size_hist = Counter(int(g.vec[0]) for g in self.live)
        span = sum(1 for g in self.live
                   if len({recs[k].official_split for k in g.assignable}) > 1)
        rep = {
            "status": status, "codes": codes, "stage": self.stage,
            "groups": {"n": len(self.groups), "with_assignable": len(self.live),
                       "size_hist": {str(k): v for k, v in sorted(size_hist.items())},
                       "max_frac": round(max((g.vec[0] for g in self.live), default=0)
                                         / max(self.total[0], 1), 6),
                       "evidence": dict(sorted(Counter(g.evidence for g in self.live).items())),
                       "spanning_official_splits": span,
                       "relations": dict(sorted(Counter(r for _, _, r in self.links).items())),
                       "relations_unknown_keys": self.unknown_rel},
            "groups_per_class": {str(c): n for c, n in sorted(self.groups_per_class.items())},
            "sparse_classes": [str(c) for c in sorted(self.sparse)],
            "quarantine": {"total": sum(1 for w in self.reasons.values() if w),
                           "by_reason": dict(sorted(Counter(c for w in self.reasons.values()
                                                            for c in w).items()))},
        }
        if not assignments:
            return rep
        cls_of = {k: recs[k].category_ids for k in recs}
        hold_keys = {k for k, sch, b, _ in assignments if sch == "iid" and b == "holdout"}
        n_assign = sum(1 for _, sch, _, _ in assignments if sch == "iid")
        by_class = {}
        for c in self.classes:
            imgs = sum(1 for k in hold_keys if c in cls_of[k])
            tot = sum(1 for k in self.assignable if c in cls_of[k])
            by_class[str(c)] = {"images": imgs, "frac": round(imgs / tot, 6),
                                "groups": len({self.group_of[k] for k in hold_keys
                                               if c in cls_of[k]})}
        rep["holdout"] = {"images": len(hold_keys), "frac": round(len(hold_keys) / n_assign, 6),
                          "by_class": by_class}
        cells_all = ["holdout"] + [f"s{s + 1}/{sp}" for s in range(cfg.n_silos) for sp in SPLITS]
        rep["schemes"] = {}
        for scheme in SCHEMES:
            cell_of = {k: (b if b == "holdout" else f"{b}/{s}")
                       for k, sch, b, s in assignments if sch == scheme}
            cells = {c: {"images": Counter(), "groups": defaultdict(set)} for c in cells_all}
            xt = defaultdict(Counter)
            for k, cell in cell_of.items():
                for c in cls_of[k]:
                    cells[cell]["images"][str(c)] += 1
                    cells[cell]["groups"][str(c)].add(self.group_of[k])
                xt[recs[k].official_split][cell.split("/")[-1]] += 1
            na = {}
            for c in self.classes:
                missing = [cell for cell in cells_all if not cells[cell]["groups"].get(str(c))]
                if missing:
                    na[str(c)] = missing
            within = {}
            for s in range(cfg.n_silos):
                n_s = Counter(cell.split("/")[1] for cell in cell_of.values()
                              if cell.startswith(f"s{s + 1}/"))
                tot = sum(n_s.values())
                within[f"s{s + 1}"] = {sp: round(n_s[sp] / tot, 6) if tot else 0.0
                                       for sp in SPLITS}
            share = {}
            for c in self.classes:
                per = Counter(cell.split("/")[0] for k, cell in cell_of.items()
                              if c in cls_of[k] and cell != "holdout")
                tot = sum(per.values())
                share[str(c)] = {f"s{s + 1}": round(per[f"s{s + 1}"] / tot, 6) if tot else 0.0
                                 for s in range(cfg.n_silos)}
            rep["schemes"][scheme] = {
                "cells": {cell: {"images": dict(sorted(v["images"].items())),
                                 "groups": {c: len(g) for c, g in sorted(v["groups"].items())}}
                          for cell, v in cells.items()},
                "na_cells": na, "within_silo_frac": within, "silo_class_share": share,
                "official_split_crosstab": {o: dict(sorted(v.items()))
                                            for o, v in sorted(xt.items())},
            }
            if q_all.get(scheme) is not None:
                rep["schemes"][scheme]["q"] = {str(c): [round(float(x), 6) for x in q]
                                               for c, q in q_all[scheme].items()}
        return rep

    def independence_record(self, assignments) -> dict:
        hold = {k for k, sch, b, _ in assignments if sch == "iid" and b == "holdout"}
        rec = {"stage": self.stage, "exposure_digest": key_set_digest(self.exposed),
               "n_exposed": len(self.exposed), "n_holdout": len(hold),
               "frozen_holdout_digest": None, "n_frozen": None, "evicted": 0, "absorbed": 0}
        if self.frozen is not None:
            rec.update(frozen_holdout_digest=key_set_digest(self.frozen),
                       n_frozen=len(self.frozen),
                       evicted=len((self.frozen & self.assignable) - hold) if assignments else 0,
                       absorbed=len(hold - self.frozen))
        violations = 0
        for gid in {self.group_of[k] for k in hold}:
            violations += int(any(m in self.exposed for m in self.groups[gid].members))
        rec["components_with_holdout"] = len({self.group_of[k] for k in hold})
        rec["violations"] = violations
        rec["exposed_groups"] = len(getattr(self, "exposed_gids", ()))
        rec["exposed_in_eval"] = len(_exposure_violations(assignments, self.group_of, self.exposed))
        return rec

    def meta(self, codes, independence) -> dict:
        lines = sorted({f"{r.archive}\t{r.member}\t{r.label_member_sha256}\n"
                        for r in self.raw_images})
        return {
            "manifest_version": MANIFEST_VERSION, "stage": self.stage,
            "class_map_version": self.cmap.version, "class_map_digest": self.cmap.digest(),
            "split_version": self.cfg.split_version, "split_seed": self.cfg.split_seed,
            "split_config_digest": self.cfg.digest(),
            "group_rule_version": self.group_rule_version, "groups_statement": GROUP_STATEMENT,
            "input_digest": hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(),
            "audit_version": self.audit_summary.get("audit_version"),
            "capture_sources": sorted({r.capture_source for r in self.recs.values()}),
            "approvals_used": {c["code"]: c["approved_by"] for c in codes if c["approved_by"]},
            "status_codes": [c["code"] for c in codes],
            "frozen_holdout_digest": independence["frozen_holdout_digest"],
            "exposure_digest": independence["exposure_digest"],
            "counts": {"images": len(self.recs), "assignable": len(self.assignable),
                       "groups": len(self.groups)},
        }


@dataclass(frozen=True)
class Exposure:
    keys: frozenset
    source: dict


def resolve_exposure(path: str | Path, sha_to_key: dict | None = None) -> Exposure:
    """설계 노출 목록 CSV → image_key 집합.

    열: `image_key`(NFC 원본 파일명) 와/또는 `image_sha256`(원천 이미지 바이트). 해시 항목은 이미지 해시 표
    (sha_to_key, I 단계)가 있어야 풀린다. 풀리지 않은 항목은 `sha256:<hex>` 로 남겨 분할이 FATAL
    (exposure_unresolved)로 멈추게 한다 — 노출을 모른 채 평가셋을 만들지 않는다.
    """
    import csv
    import unicodedata

    path = Path(path)
    data = path.read_bytes()
    keys, resolved, entries = set(), 0, 0
    for row in csv.DictReader(data.decode("utf-8").splitlines()):
        key = unicodedata.normalize("NFC", (row.get("image_key") or "").strip())
        sha = (row.get("image_sha256") or "").strip().lower()
        if not key and not sha:
            continue
        entries += 1
        if key:
            keys.add(key)
            resolved += 1
        elif sha_to_key and sha in sha_to_key:
            keys.add(sha_to_key[sha])
            resolved += 1
        else:
            keys.add(f"sha256:{sha}")
    return Exposure(frozenset(keys), {"name": path.name, "sha256": hashlib.sha256(data).hexdigest(),
                                      "entries": entries, "resolved": resolved})


def build_split(images, config: SplitConfig, *, stage: str = "provisional", relations=(),
                frozen_holdout=None, exposed=(), audit_summary=None,
                cmap: ClassMap | None = None, exposure_sources=()) -> SplitResult:
    """감사 이미지 표(ImageAudit 목록) → 분할. stage=final 이면 frozen_holdout(잠정 holdout
    image_key 집합)과 exposed(노출 원장) 를 받아 A1 규칙으로 holdout 을 정한다."""
    if stage not in ("provisional", "final"):
        raise ValueError(f"stage: {stage}")
    if stage == "final" and frozen_holdout is None:
        raise ValueError("final stage needs frozen_holdout")
    res = _Splitter(images, config, cmap or load_class_map(), stage, relations, frozen_holdout,
                    exposed, audit_summary).run()
    res.meta["exposure_sources"] = list(exposure_sources)
    return res


# --------------------------------------------------------------------------- 검사


def check_no_leakage(res: SplitResult) -> list[str]:
    """누수 검사(§7.7). 위반 설명 목록 — 비어 있어야 통과."""
    bad = []
    quarantined = {r["image_key"] for r in res.rows if r["quarantine"]}
    by_scheme = defaultdict(dict)
    for key, scheme, bucket, split in res.assignments:
        if key in by_scheme[scheme]:
            bad.append(f"{scheme}: {key} assigned twice")
        by_scheme[scheme][key] = (bucket, split)
        if key in quarantined:
            bad.append(f"{scheme}: quarantined {key} assigned")
    for scheme, cells in by_scheme.items():
        per_group = defaultdict(set)
        for key, cell in cells.items():
            per_group[res.groups[key]].add(cell)
        bad += [f"{scheme}: group {g} spans {sorted(c)}" for g, c in per_group.items()
                if len(c) > 1]
        for a, b, rule in res.relations:
            if a in cells and b in cells and cells[a] != cells[b]:
                bad.append(f"{scheme}: {rule} pair split")
    holdouts = [{k for k, c in cells.items() if c[0] == "holdout"} for cells in by_scheme.values()]
    if holdouts and any(h != holdouts[0] for h in holdouts):
        bad.append("holdout differs between schemes")
    return bad


def _exposure_violations(assignments, group_of, exposed) -> list[str]:
    """노출 이미지와 같은 묶음의 이미지가 holdout · test 에 있으면 그 (image_key, scheme) 목록."""
    gids = {group_of[k] for k in exposed if k in group_of}
    return sorted(f"{k}@{sch}" for k, sch, b, s in assignments
                  if (b == "holdout" or s == "test") and group_of.get(k) in gids)


def check_exposure_isolation(res: SplitResult, exposed=None) -> list[str]:
    """설계 노출 묶음(연결 성분 전체)이 어떤 방식의 holdout · 사일로 test 에도 없어야 한다(044 Critical 1)."""
    exposed = res.exposed if exposed is None else frozenset(exposed)
    return [f"exposed group in eval split: {v}"
            for v in _exposure_violations(res.assignments, res.groups, exposed)]


def check_holdout_independence(res: SplitResult, exposed) -> list[str]:
    """holdout 이미지의 연결 성분(격리 이미지 포함)에 노출 이미지가 없어야 한다(A1)."""
    exposed = set(exposed)
    members = defaultdict(set)
    for key, gid in res.groups.items():
        members[gid].add(key)
    hold = {k for k, _, b, _ in res.assignments if b == "holdout"}
    bad = [f"exposed {k} in holdout" for k in sorted(hold & exposed)]
    for gid in sorted({res.groups[k] for k in hold}):
        if members[gid] & exposed:
            bad.append(f"holdout group {gid} contains exposed images")
    return bad


def candidate_groups(images, config: SplitConfig, relations=(), cmap: ClassMap | None = None) -> dict:
    """묶음 후보만 만들고 통계를 낸다(배정 없음) — 묶음 규칙을 고르기 전 비교용(A17)."""
    sp = _Splitter(images, config, cmap or load_class_map(), "provisional", relations, None, (),
                   None)
    sp.collapse()
    sp.make_groups()
    sp.vectors()
    sizes = [int(g.vec[0]) for g in sp.live]
    hist = Counter()
    for n in sizes:
        hist["1" if n == 1 else "2-5" if n <= 5 else "6-20" if n <= 20 else "21-100"
             if n <= 100 else "101-1000" if n <= 1000 else ">1000"] += 1
    per_class = {str(c): sum(1 for g in sp.live if c in g.classes) for c in sp.classes}
    total = max(int(sp.total[0]), 1)
    return {
        "groups": dict(sorted(sp.group_of.items())),
        "stats": {
            "rule_version": sp.group_rule_version, "n_groups": len(sp.live),
            "n_images": total, "max_size": max(sizes, default=0),
            "max_frac": round(max(sizes, default=0) / total, 6),
            "size_hist": dict(sorted(hist.items())),
            "singleton_frac": round(sum(1 for n in sizes if n == 1) / max(len(sizes), 1), 6),
            "evidence": dict(sorted(Counter(g.evidence for g in sp.live).items())),
            "groups_per_class": per_class,
            "multi_class_groups": sum(1 for g in sp.live if len(g.classes) > 1),
            "spanning_official_splits": sum(
                1 for g in sp.live
                if len({sp.recs[k].official_split for k in g.assignable}) > 1),
            "links": dict(sorted(Counter(r for _, _, r in sp.links).items())),
        },
    }

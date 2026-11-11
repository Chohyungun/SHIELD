"""E01 서브셋 v1 · E01-lite 선택 목록(이미지 0) — 실행 조건 · 검토 책임자 실행 조건 · 1102c.

입력은 메타데이터뿐이다: 라벨 감사 이미지 표(묶음), pool v1(스크래치 상자 · 정상), 수집 원장(데이터 계획 ·
체크포인트, Collector v1 · v2 원장), 정상 원천 ZIP 의 중앙 목록. 이미지 조립은 Colab(data.assemble_e01).

규칙(고정값은 E01Config):
- 묶음 = 전체 모집단의 R2 30 분 연쇄 + R4(평가 계약 §3, data.split 기본 설정).
- 스크래치 후보 = 수집본 ∩ pool v1(302 · 파이프 제외 · 면적비 ≥ 2 %) · 다른 결함 없음 · 같은 바이트는 하나.
  묶음 안 순위 = sha256(f"{seed}|{image_key}") 오름차순, 상한 group_cap(v1 60 · lite 30 — 같은 순위라 중첩).
- 공통 holdout = 부류(선실 / 그 밖)마다 묶음의 10 %(시드 순서, 이미지 수가 목표의 1.5 배를 넘는 묶음은 건너뜀).
- 사일로: s3 = 선실 밖 전부, s1 · s2 = 선실 묶음을 첫 촬영 시각 순으로 이미지 수 반씩. 사일로 안
  train/val/test 70/15/15 는 data.split._greedy(묶음 단위).
- 정상 = 외판 · 선실 정상 중 결함 이미지와 같은 묶음이 아닌 것. 칸별 수 = split 목표를 사일로의 스크래치 수에
  비례 배분. 칸 안 부위 = 스크래치 부위의 정상 짝(normal_pair: 선실 → 선실, 엔진커버 · 기관실 → 엔진커버, 그 밖 →
  외판, 짝 정상이 없으면 외판으로 대신하고 normal_pair_fallback 에 센다) 비율, 외판은 최소 normal_min_hull.
  묶음은 한 칸에만 간다.
- lite = v1 에서 holdout 묶음을 뺀 칸만, 스크래치 묶음 상한 lite_cap, 정상은 v1 칸 · 부위 안 순위 앞쪽.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from data.class_map import load_class_map
from data.split import _greedy, _Group, candidate_groups, load_split_config

VERSION = "a-e01-subset-v1"
CABIN = "선실"
HULL = "외판"
SPLITS = ("train", "val", "test")
SCHEME = "noniid"
COLUMNS = [
    "image_key", "role", "scheme", "bucket", "split", "part", "part_tier", "group_id", "group_rank",
    "date_captured", "official_split", "category_ids", "label_archive", "label_member",
    "label_member_sha256", "width", "height", "image_source", "image_member", "image_sha256",
    "image_crc32", "collect_source", "n_boxes",
]


@dataclass(frozen=True)
class E01Config:
    seed: int = 20261024
    group_cap: int = 60
    holdout_frac: float = 0.10
    holdout_overshoot: float = 1.5
    within_silo: dict = field(default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15})
    normal_targets: dict = field(default_factory=lambda: {"train": 600, "val": 150, "test": 150,
                                                          "holdout": 150})
    normal_min_hull: float = 0.20
    # 스크래치 부위 → 정상 짝 부위(나머지 = 외판). 기관실은 엔진커버 쪽으로 둔다(잠정)
    normal_pair: dict = field(default_factory=lambda: {"선실": "선실", "엔진커버": "엔진커버",
                                                       "기관실": "엔진커버"})
    normal_group_cap: int = 10**6  # 정상 묶음 상한 없음(실행 조건 의 상한 60 은 스크래치) — 묶음은 어차피 한 칸에만 간다
    lite_cap: int = 30
    lite_normal: dict = field(default_factory=lambda: {"train": 300, "val": 75, "test": 75})
    statement: str = "예비결과(묶음 65): 공통 holdout 묶음 수가 평가 계약 §3 의 60 묶음에 못 미친다."


def nkey(name: str) -> str:
    return unicodedata.normalize("NFC", name.rsplit("/", 1)[-1]).casefold()


def rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def _apportion(total: int, weights: dict) -> dict:
    """최대 나머지 방식 정수 배분(동률은 키 순)."""
    s = sum(weights.values())
    if total <= 0 or s <= 0:
        return {k: 0 for k in weights}
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


# --------------------------------------------------------------------------- 입력(Mac, 메타데이터)


def load_collected(sel_dir: str | Path) -> tuple[list[dict], dict]:
    """데이터 계획 · 마지막 체크포인트 + Collector 원장(v1 · v2 마지막 complete) → 수집 행. 초기 Collector part 는 알 수 없다."""
    sel = Path(sel_dir)
    rows, info = [], {}
    plans = sorted(sel.glob("a-collect-v1-plan-*.json"))
    if len(plans) != 1:
        raise ValueError(f"A plan must be unique, found {len(plans)}")
    plan = json.loads(plans[0].read_bytes())
    sha16 = plan["plan_sha256"][:16]
    cks = sorted(sel.glob(f"a-collect-v1-ckpt-{sha16}-*.json"))
    ck = json.loads(cks[-1].read_bytes())
    if ck["plan_sha256"] != plan["plan_sha256"] or ck["next_index"] != len(plan["items"]):
        raise ValueError("A checkpoint does not complete the plan")
    excluded = {e["index"] for e in ck["excluded"]}
    for part in ck["parts"]:
        for i in range(part["first_index"], part["end_index"]):
            if i in excluded:
                continue
            it = plan["items"][i]
            rows.append({"image_key": it["image_key"], "image_sha256": it["image_sha256"],
                         "image_source": part["name"],
                         "image_member": "raw/" + it["member"].rsplit("/", 1)[-1],
                         "collect_source": "a-collect-v1", "order": (0, i)})
    info["a"] = {"plan": plans[0].name, "checkpoint": cks[-1].name, "saved": ck["counts"]["saved"],
                 "listed": len(rows)}
    if len(rows) != ck["counts"]["saved"]:
        raise ValueError("A parts do not partition the saved count")
    ledger_parts = set()
    for v in ("v1", "v2"):
        comp = sorted(sel.glob(f"scratch-indexed-collection-{v}-*-complete.zip"))
        with zipfile.ZipFile(comp[-1]) as zf:
            state = json.loads(zf.read("checkpoint.json"))["state"]
        n = 0
        for p in state.get("new_parts", []):
            ledger_parts.add(p["name"])
            for r in p.get("records", []):
                rows.append({"image_key": r["image_name_candidate"],
                             "image_sha256": r["image_sha256"], "image_source": p["name"],
                             "image_member": r["raw_path"], "collect_source": f"collector-ledger-{v}",
                             "order": (1, r["local_header_offset"])})
                n += 1
        info[f"collector_{v}"] = {"complete": comp[-1].name, "rows": n}
    info["collector_ledger_parts"] = sorted(ledger_parts)
    return rows, info


def normal_listing(zip_paths) -> dict:
    """정상 원천 ZIP 중앙 목록(이미지 바이트는 읽지 않는다) → {nkey: (zip 이름, 멤버, crc32)}."""
    out = {}
    for p in zip_paths:
        name = unicodedata.normalize("NFC", Path(p).name)
        with zipfile.ZipFile(p) as zf:
            for i in zf.infolist():
                if i.is_dir():
                    continue
                k = nkey(i.filename)
                if k in out:
                    raise ValueError(f"normal member listed twice: {i.filename}")
                out[k] = (name, i.filename, f"{i.CRC:08x}")
    return out


# --------------------------------------------------------------------------- 계획


@dataclass
class Plan:
    variants: dict  # name → list[row]
    groups: dict  # group_id → {bucket, split, role, part_class}
    c156: list  # Colab 에서 Collector 초기 part 로 풀 후보
    report: dict
    group_of: dict = field(default_factory=dict, repr=False)  # 전체 모집단 image_key → 묶음


def _row(base: dict, **kw) -> dict:
    r = {c: "" for c in COLUMNS}
    r.update({k: base[k] for k in base if k in r})
    r.update(kw)
    return r


def plan_e01(images, scratch_pool, normal_pool, collected, normals_listed,
             cfg: E01Config | None = None) -> Plan:
    cfg = cfg or E01Config()
    split_cfg = load_split_config()
    cg = candidate_groups(images, split_cfg)
    group_of, rule_version = cg["groups"], cg["stats"]["rule_version"]
    defect_groups = {group_of[r.image_key] for r in images if r.category_ids != (101,)}
    pool = {nkey(p["image_key"]): p for p in scratch_pool}
    seed = cfg.seed
    rep = {"rule_version": rule_version, "config": asdict(cfg), "excluded": Counter()}

    # 스크래치 후보
    seen_sha, scratch = {}, []
    for c in sorted(collected, key=lambda c: c["order"]):
        p = pool.get(nkey(c["image_key"]))
        if p is None:
            rep["excluded"]["scratch_not_in_pool_v1"] += 1
            continue
        if p["other_class_ids"]:
            rep["excluded"]["scratch_other_class"] += 1
            continue
        if c["image_sha256"] in seen_sha:
            rep["excluded"]["scratch_same_bytes"] += 1
            continue
        seen_sha[c["image_sha256"]] = p["image_key"]
        scratch.append({**p, **{k: c[k] for k in ("image_sha256", "image_source", "image_member",
                                                    "collect_source")},
                        "group_id": group_of[p["image_key"]]})
    by_group = defaultdict(list)
    for s in scratch:
        by_group[s["group_id"]].append(s)
    capped = []
    for members in by_group.values():
        members.sort(key=lambda s: rank(seed, s["image_key"]))
        for i, s in enumerate(members):
            s["group_rank"] = i
        capped += members[: cfg.group_cap]
        rep["excluded"]["scratch_group_cap"] += max(0, len(members) - cfg.group_cap)
    gsize = Counter(s["group_id"] for s in capped)
    gclass = {s["group_id"]: ("cabin" if s["part"] == CABIN else "other") for s in capped}
    mixed = {g for g in gsize if len({s["part"] == CABIN for s in by_group[g]}) > 1}
    if mixed:
        rep["mixed_cabin_groups"] = sorted(mixed)  # 부류는 첫 이미지로 정한다(보고)

    # 공통 holdout
    hold = set()
    for cls in ("cabin", "other"):
        gids = sorted((g for g in gsize if gclass[g] == cls), key=lambda g: rank(seed, "hold|" + g))
        k = max(1, round(cfg.holdout_frac * len(gids))) if gids else 0
        limit = cfg.holdout_overshoot * cfg.holdout_frac * sum(gsize[g] for g in gids)
        n = 0
        for g in gids:
            if len([h for h in hold if gclass[h] == cls]) >= k:
                break
            if n + gsize[g] <= limit:
                hold.add(g)
                n += gsize[g]
    cell_of = {g: ("holdout", "holdout") for g in hold}

    # 사일로
    first = {}
    for s in capped:
        first[s["group_id"]] = min(first.get(s["group_id"], "9999"), s["date_captured"] or "9999")
    cabin = sorted((g for g in gsize if gclass[g] == "cabin" and g not in hold),
                   key=lambda g: (first[g], g))
    half, cum, silo = sum(gsize[g] for g in cabin) / 2, 0, {}
    for g in cabin:
        silo[g] = "s1" if cum + gsize[g] / 2 <= half else "s2"
        cum += gsize[g]
    for g in gsize:
        if gclass[g] == "other" and g not in hold:
            silo[g] = "s3"
    f = np.array([cfg.within_silo[s] for s in SPLITS])[:, None]
    for s_name in ("s1", "s2", "s3"):
        gids = sorted(g for g in silo if silo[g] == s_name)
        groups = [_Group(g, [], [], vec=np.array([float(gsize[g])])) for g in gids]
        total = np.array([float(sum(gsize[g] for g in gids))])
        order = {grp.gid: rank(seed, f"split|{s_name}|{grp.gid}") for grp in groups}
        placed = _greedy(groups, f * total, np.zeros((3, 1)), np.array([1.0]),
                         lambda grp, order=order: (-grp.vec[0], order[grp.gid]))
        for g, b in placed.items():
            cell_of[g] = (s_name, SPLITS[b])

    v1 = []
    for s in capped:
        bucket, split = cell_of[s["group_id"]]
        v1.append(_row(s, role="scratch", scheme=SCHEME, bucket=bucket, split=split,
                       group_rank=s["group_rank"], category_ids="302",
                       n_boxes=len(s["scratch_boxes"]), _boxes=s["scratch_boxes"]))

    # 정상
    cells = [("holdout", "holdout")] + [(s, sp) for s in ("s1", "s2", "s3") for sp in SPLITS]
    sc_cell = Counter((r["bucket"], r["split"]) for r in v1)
    ngroups = defaultdict(list)
    for p in normal_pool:
        if p["part"] not in set(cfg.normal_pair.values()) | {HULL}:
            continue
        g = group_of[p["image_key"]]
        if g in defect_groups:
            rep["excluded"]["normal_defect_group"] += 1
            continue
        lst = normals_listed.get(nkey(p["image_key"]))
        if lst is None:
            rep["excluded"]["normal_not_in_source_zip"] += 1
            continue
        ngroups[(p["part"], g)].append({**p, "group_id": g, "image_source": lst[0],
                                        "image_member": lst[1], "image_crc32": lst[2]})
    supply = {pt for pt, _ in ngroups}
    fallback = Counter()

    def paired(part):  # 양성 부위의 정상 짝(실행 조건 정정). 짝 정상이 아직 없으면 외판으로 대신하고 센다
        want = cfg.normal_pair.get(part, HULL)
        if want not in supply:
            fallback[f"{part}->{HULL}"] += 1
            return HULL
        return want

    sc_pair = defaultdict(Counter)
    for r in v1:
        sc_pair[(r["bucket"], r["split"])][paired(r["part"])] += 1
    need = {}
    for sp in ("holdout", *SPLITS):
        cs = [c for c in cells if c[1] == sp]
        alloc = _apportion(cfg.normal_targets[sp], {c: sc_cell[c] for c in cs})
        for c in cs:  # 스크래치가 있는 칸은 정상도 1장 이상(가장 큰 칸에서 옮긴다)
            if sc_cell[c] and not alloc[c]:
                big = max(cs, key=lambda x: (alloc[x], -cs.index(x)))
                if alloc[big] > 1:
                    alloc[big] -= 1
                    alloc[c] = 1
        for c in cs:
            share = {pt: n / sc_cell[c] for pt, n in sc_pair[c].items()} if sc_cell[c] else {}
            hull_share = max(cfg.normal_min_hull, share.get(HULL, 0))
            n_hull = min(alloc[c], round(alloc[c] * hull_share))
            others = {pt: w for pt, w in share.items() if pt != HULL and w > 0} or {CABIN: 1}
            need[c] = {HULL: n_hull, **_apportion(alloc[c] - n_hull, others)}
    normal_parts = [HULL] + sorted(supply - {HULL})
    rep["normal_pair_fallback"] = dict(sorted(fallback.items()))
    normals = []
    for part in normal_parts:
        gids = sorted((g for (pt, g) in ngroups if pt == part),
                      key=lambda g: (-len(ngroups[(part, g)]), rank(seed, f"normal|{g}")))
        for g in gids:
            open_cells = [c for c in cells if need[c].get(part, 0) > 0]
            if not open_cells:
                break
            members = sorted(ngroups[(part, g)], key=lambda p: rank(seed, p["image_key"]))
            size = min(len(members), cfg.normal_group_cap)
            # 큰 묶음부터, 묶음이 통째로 들어가는 칸 중 남은 수가 가장 적은 칸(버림 최소) → 없으면 가장 큰 칸
            fit = [c for c in open_cells if need[c][part] >= size]
            c = (min(fit, key=lambda c: (need[c][part], cells.index(c))) if fit
                 else max(open_cells, key=lambda c: (need[c][part], -cells.index(c))))
            take = min(size, need[c][part])
            need[c][part] -= take
            cell_of[g] = c
            for i, p in enumerate(members[:take]):
                normals.append(_row(p, role="normal", scheme=SCHEME, bucket=c[0], split=c[1],
                                    group_rank=i, category_ids="101", n_boxes=0,
                                    collect_source="normal-source-zip", _boxes=[]))
    rep["normal_shortfall"] = {f"{c[0]}/{c[1]}": v for c in cells
                               for v in [{k: n for k, n in need[c].items() if n}] if v}
    v1 += normals

    # lite
    lite = [r for r in v1 if r["role"] == "scratch" and r["bucket"] != "holdout"
            and r["group_rank"] < cfg.lite_cap]
    for sp in SPLITS:
        keys = sorted({(r["bucket"], r["part"]) for r in normals if r["split"] == sp})
        n_have = Counter((r["bucket"], r["part"]) for r in normals if r["split"] == sp)
        alloc = _apportion(cfg.lite_normal[sp], {k: n_have[k] for k in keys})
        for k in keys:  # v1 에서 정상이 있던 사일로는 lite 에서도 1장 이상
            if not any(alloc[x] for x in keys if x[0] == k[0]):
                big = max(keys, key=lambda x: (alloc[x], x))
                if alloc[big] > 1:
                    alloc[big] -= 1
                    alloc[k] = 1
        for k in keys:
            rows = sorted((r for r in normals if r["split"] == sp and (r["bucket"], r["part"]) == k),
                          key=lambda r: rank(seed, r["image_key"]))
            lite += rows[: alloc[k]]

    # Collector 초기 part 후보(Colab 에서 manifest 로 확인)
    known = {nkey(c["image_key"]) for c in collected} | {c["image_sha256"] for c in collected}
    c156 = []
    for p in sorted(scratch_pool, key=lambda p: p["image_key"]):
        if p["other_class_ids"] or nkey(p["image_key"]) in known:
            continue
        g = group_of[p["image_key"]]
        bucket, split = cell_of.get(g, ("", ""))
        c156.append(_row(p, role="scratch", scheme=SCHEME, bucket=bucket, split=split,
                         group_id=g, category_ids="302", n_boxes=len(p["scratch_boxes"]),
                         collect_source="resolve_in_colab", _boxes=p["scratch_boxes"]))
    groups = {g: {"bucket": c[0], "split": c[1]} for g, c in sorted(cell_of.items())}
    rep["excluded"] = dict(sorted(rep["excluded"].items()))
    rep["holdout_groups"] = len(hold)
    return Plan({"e01_v1": sorted(v1, key=lambda r: r["image_key"]),
                 "e01_lite": sorted(lite, key=lambda r: r["image_key"])}, groups, c156, rep,
                group_of)


# --------------------------------------------------------------------------- 검사 · 표


def table(rows) -> dict:
    t = defaultdict(lambda: defaultdict(Counter))
    g = defaultdict(lambda: defaultdict(set))
    for r in rows:
        cell = "holdout" if r["bucket"] == "holdout" else f"{r['bucket']}/{r['split']}"
        t[cell][r["role"]][r["part"]] += 1
        g[cell][r["role"]].add(r["group_id"])
    return {cell: {role: {"images": sum(parts.values()), "groups": len(g[cell][role]),
                          "by_part": dict(sorted(parts.items()))}
                   for role, parts in sorted(roles.items())}
            for cell, roles in sorted(t.items())}


def check(rows, *, holdout: bool) -> list[str]:
    bad = []
    cells_of = defaultdict(set)
    for r in rows:
        cells_of[r["group_id"]].add((r["bucket"], r["split"]))
    bad += [f"group {g} spans {sorted(c)}" for g, c in sorted(cells_of.items()) if len(c) > 1]
    keys = Counter(r["image_key"] for r in rows)
    bad += [f"image {k} listed {n} times" for k, n in keys.items() if n > 1]
    shas = Counter(r["image_sha256"] for r in rows if r["image_sha256"])
    bad += [f"sha {s} listed {n} times" for s, n in shas.items() if n > 1]
    t = table(rows)
    cells = (["holdout"] if holdout else []) + [f"s{i}/{sp}" for i in (1, 2, 3) for sp in SPLITS]
    for cell in cells:
        for role in ("scratch", "normal"):
            if not t.get(cell, {}).get(role, {}).get("images"):
                bad.append(f"empty cell {cell} {role}")
    if not holdout and "holdout" in t:
        bad.append("holdout rows present")
    return bad


# --------------------------------------------------------------------------- 수집 대상(1102b)

PRIORITY = {"엔진커버": 1, "외판": 2, "갑판": 2, "선수": 2, "선미": 2, "기관실": 2, "해치커버": 2,
            CABIN: 3}
TARGET_COLUMNS = ["order", "priority", "image_key", "part", "official_split", "label_archive",
                  "label_member", "label_member_sha256", "group_id", "group_collected",
                  "adds_new_group", "new_groups_cumulative", "status", "image_sha256",
                  "local_header_offset"]
TS_SCRATCH_LABEL = "TL_도막 손상_스크래치.zip"


def load_index_rows(index_dir: str | Path) -> dict:
    """색인 segment ZIP 의 index.jsonl → {nkey: 행}. 체인 검증은 Colab 수집기(load_index)가 한다."""
    out = {}
    for seg in sorted(Path(index_dir).glob("scratch-index-v1-*-segment.zip")):
        with zipfile.ZipFile(seg) as zf:
            for line in zf.read("index.jsonl").decode("utf-8").splitlines():
                r = json.loads(line)
                out.setdefault(nkey(r["member"]), r)
    return out


def load_exclusions(sel_dir: str | Path) -> dict:
    """이전 수집에서 제외된 이미지 sha256 → 사유(데이터 체크포인트 · Collector 원장 runtime_exclusions)."""
    sel, out = Path(sel_dir), {}
    cks = sorted(sel.glob("a-collect-v1-ckpt-*.json"))
    for e in json.loads(cks[-1].read_bytes())["excluded"] if cks else []:
        out[e["image_sha256"]] = e["reason"]
    for v in ("v1", "v2"):
        for comp in sorted(sel.glob(f"scratch-indexed-collection-{v}-*-complete.zip"))[-1:]:
            with zipfile.ZipFile(comp) as zf:
                state = json.loads(zf.read("checkpoint.json"))["state"]
            for e in state.get("runtime_exclusions", []):
                out[e["image_sha256"]] = e["reason"]
    return out


def collection_targets(scratch_pool, collected, index_rows, exclusions, group_of, planned=(),
                       seed: int = 20261024) -> tuple[list[dict], dict]:
    """pool v1 − 수집본(이름 · 바이트) − 같은 바이트 중복, 우선순위 엔진커버 → 평판 · 기관실 → 선실.

    status: indexed(색인으로 받을 수 있음) · indexed_previously_excluded:<사유>(다시 받아도 같은 검사에 걸림)
    · indexed_collector_initial_inferred(색인 안인데 데이터 계획(planned)에도 원장에도 없음 — 데이터 계획이 "이미 수집"으로
    뺀 Collector 초기 part 의 쌍으로 추정, Colab 조립 때 manifest 로 확인) · unindexed_ts_tail(TS 스크래치 원천 끝,
    색인 밖) · unindexed_other_source(<라벨 ZIP> 의 원천이 Drive 색인에 없음).
    """
    planned = {nkey(k) for k in planned}
    known_names = {nkey(c["image_key"]) for c in collected}
    known_sha = {c["image_sha256"] for c in collected}
    collected_groups = {group_of[c["image_key"]] for c in collected if c["image_key"] in group_of}
    rows, seen_sha, skipped = [], set(), Counter()
    for p in scratch_pool:
        k = nkey(p["image_key"])
        if k in known_names:
            skipped["collected_name"] += 1
            continue
        ix = index_rows.get(k)
        sha = ix["image_sha256"] if ix else ""
        if sha and sha in known_sha:
            skipped["collected_same_bytes"] += 1
            continue
        if sha and sha in seen_sha:
            skipped["duplicate_bytes"] += 1
            continue
        if sha:
            seen_sha.add(sha)
        if ix:
            reason = exclusions.get(sha)
            if reason:
                status = f"indexed_previously_excluded:{reason}"
            elif planned and k not in planned:
                status = "indexed_collector_initial_inferred"
            else:
                status = "indexed"
        elif p["label_archive"] == TS_SCRATCH_LABEL:
            status = "unindexed_ts_tail"
        else:
            status = f"unindexed_other_source:{p['label_archive']}"
        g = group_of[p["image_key"]]
        rows.append({"priority": PRIORITY.get(p["part"], 9), "image_key": p["image_key"],
                     "part": p["part"], "official_split": p["official_split"],
                     "label_archive": p["label_archive"], "label_member": p["label_member"],
                     "label_member_sha256": p["label_member_sha256"], "group_id": g,
                     "group_collected": g in collected_groups, "status": status,
                     "image_sha256": sha,
                     "local_header_offset": ix["local_header_offset"] if ix else ""})
    # 같은 우선순위 안: 새 묶음을 먼저 여는 순서(묶음 순위) → 묶음 안 순위
    rows.sort(key=lambda r: (r["priority"], r["group_collected"], rank(seed, "target|" + r["group_id"]),
                             rank(seed, r["image_key"])))
    opened, n_new = set(collected_groups), 0
    for i, r in enumerate(rows):
        r["order"] = i
        r["adds_new_group"] = r["group_id"] not in opened
        if r["adds_new_group"]:
            opened.add(r["group_id"])
            n_new += 1
        r["new_groups_cumulative"] = n_new
    summary = {"rows": len(rows), "skipped": dict(sorted(skipped.items())),
               "collected_groups": len(collected_groups),
               "by_status_part": {}, "new_groups_by_status_part": {}}
    for r in rows:
        st = r["status"].split(":")[0]
        summary["by_status_part"].setdefault(st, Counter())[r["part"]] += 1
        if r["adds_new_group"]:
            summary["new_groups_by_status_part"].setdefault(st, Counter())[r["part"]] += 1
    for key in ("by_status_part", "new_groups_by_status_part"):
        summary[key] = {s: dict(sorted(c.items())) for s, c in sorted(summary[key].items())}
    return rows, summary


def targets_csv(rows) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(TARGET_COLUMNS)
    for r in rows:
        w.writerow([r[c] for c in TARGET_COLUMNS])
    return buf.getvalue().encode("utf-8")


# --------------------------------------------------------------------------- 쓰기


def _csv(rows) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for r in rows:
        w.writerow([r[c] for c in COLUMNS])
    return buf.getvalue().encode("utf-8")


def _jsonl(objs) -> bytes:
    return "".join(json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                   for o in objs).encode("utf-8")


def b_metadata(rows) -> dict[str, bytes]:
    """학습 어댑터 형식(data.b_adapter 와 같은 꼴): 스크래치 과제 classes.yaml · 상자 행 annotations.jsonl."""
    cmap = load_class_map()
    c = cmap.by_id[302]
    classes = {"class_map_version": cmap.version, "class_map_digest": cmap.digest(),
               "index_space": "task", "task_classes": [302],
               "classes": [{"aihub_id": 302, "det_index": 0, "name_en": c.name_en,
                            "name_ko": c.name_ko}]}
    boxes = sorted(({"image_key": r["image_key"], "det_index": 0, "aihub_id": 302,
                     "bbox_xywh": list(b)} for r in rows for b in r["_boxes"]),
                   key=lambda a: (a["image_key"], a["bbox_xywh"]))
    return {"classes.yaml": yaml.safe_dump(classes, allow_unicode=True, sort_keys=False).encode(),
            "annotations.jsonl": _jsonl(boxes)}


def write_plan(plan: Plan, out_dir: str | Path, inputs: dict) -> dict:
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists — selections are never overwritten")
    summary = {}
    files_all = {}
    for name, rows in plan.variants.items():
        files = {"selection.csv": _csv(rows), **b_metadata(rows),
                 "table.json": json.dumps(table(rows), ensure_ascii=False, sort_keys=True,
                                          indent=1).encode() + b"\n"}
        if name == "e01_v1":
            files["c156_candidates.csv"] = _csv(plan.c156)
            files["c156_candidates_boxes.jsonl"] = _jsonl(
                {"image_key": r["image_key"], "boxes": r["_boxes"]} for r in plan.c156)
            files["groups.json"] = json.dumps(plan.groups, sort_keys=True, indent=1).encode() + b"\n"
        problems = check(rows, holdout=name == "e01_v1")
        meta = {"version": VERSION, "variant": name, "inputs": inputs, "report": plan.report,
                "counts": dict(sorted(Counter(f"{r['role']}:{r['split']}" for r in rows).items())),
                "checks": problems,
                "files": {n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())}}
        files["meta.json"] = json.dumps(meta, ensure_ascii=False, sort_keys=True,
                                        indent=1).encode() + b"\n"
        files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                                      for n, b in sorted(files.items())).encode()
        files_all[name] = files
        summary[name] = {"counts": meta["counts"], "checks": problems,
                         "sha256sums": hashlib.sha256(files["SHA256SUMS"]).hexdigest()}
    for name, files in files_all.items():
        (out / name).mkdir(parents=True)
        for n, b in files.items():
            (out / name / n).write_bytes(b)
    return summary


def check_selection_out(path: str | Path) -> Path:
    """선택 목록은 이미지 0 의 메타데이터다. ~/nova508_data/audit/ 의 새 폴더(용량 상한 검사) 또는
    Drive 의 nova508_work/ 아래 새 폴더(Drive 쓰기는 새 파일만)에만 쓴다."""
    from data.paths import check_audit_output_dir

    p = Path(path).expanduser().resolve()
    if "nova508_work" in p.parts:
        if p.exists():
            raise FileExistsError(f"{p} exists — selections are never overwritten")
        return p
    return check_audit_output_dir(p)


def main(argv=None) -> int:
    import argparse
    import sys

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["increment"]:
        return main_increment(argv[1:])

    from data.audit import read_images_csv
    from data.paths import RealDataAccessDenied

    ap = argparse.ArgumentParser(description="E01 v1 · lite 선택 목록 + 1102b 수집 대상(메타데이터만)")
    ap.add_argument("--audit-dir", required=True, type=Path)
    ap.add_argument("--pool-dir", required=True, type=Path)
    ap.add_argument("--sel-dir", required=True, type=Path, help="수집 원장 사본(계획 · 체크포인트 · 원장 ZIP)")
    ap.add_argument("--index-dir", required=True, type=Path, help="색인 segment ZIP 사본")
    ap.add_argument("--normal-zip", action="append", default=[], type=Path,
                    help="정상 원천 ZIP — 중앙 목록만 읽는다(실행 조건 허용)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        out = check_selection_out(args.out)
    except (RealDataAccessDenied, FileExistsError) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    images = read_images_csv(args.audit_dir / "audit_images.csv")
    load = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]
    scratch_pool = load(args.pool_dir / "scratch_pool_v1.jsonl")
    normal_pool = load(args.pool_dir / "normal_pool_v1.jsonl")
    collected, cinfo = load_collected(args.sel_dir)
    plan = plan_e01(images, scratch_pool, normal_pool, collected, normal_listing(args.normal_zip))
    used = {cinfo["a"]["plan"], cinfo["a"]["checkpoint"], cinfo["collector_v1"]["complete"],
            cinfo["collector_v2"]["complete"]}
    inputs = {"audit_images.csv": sha(args.audit_dir / "audit_images.csv"),
              "scratch_pool_v1.jsonl": sha(args.pool_dir / "scratch_pool_v1.jsonl"),
              "normal_pool_v1.jsonl": sha(args.pool_dir / "normal_pool_v1.jsonl"),
              "collected": cinfo, "collected_files": {n: sha(args.sel_dir / n) for n in sorted(used)},
              "normal_zips": {unicodedata.normalize("NFC", p.name): p.stat().st_size
                              for p in args.normal_zip}}
    summary = write_plan(plan, out, inputs)
    index_rows = load_index_rows(args.index_dir)
    a_plan = json.loads((args.sel_dir / cinfo["a"]["plan"]).read_bytes())
    rows, tsum = collection_targets(scratch_pool, collected, index_rows,
                                    load_exclusions(args.sel_dir), plan.group_of,
                                    planned=[it["image_key"] for it in a_plan["items"]])
    body = targets_csv(rows)
    tsum.update(index_members=len(index_rows), csv_sha256=hashlib.sha256(body).hexdigest(),
                inputs={k: inputs[k] for k in ("audit_images.csv", "scratch_pool_v1.jsonl",
                                               "collected_files")})
    (out / "collect_targets_1102b").mkdir()
    (out / "collect_targets_1102b" / "collect_targets.csv").write_bytes(body)
    (out / "collect_targets_1102b" / "summary.json").write_text(
        json.dumps(tsum, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    summary["collect_targets_1102b"] = tsum
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0



# --------------------------------------------------------------------------- 증분 묶음(1103a-2, 구현 규약)

INCREMENT_VERSION = "a-e01-increment-v1"


def read_selection(path: str | Path) -> tuple[list[dict], bytes]:
    body = Path(path).read_bytes()
    return list(csv.DictReader(io.StringIO(body.decode("utf-8")))), body


def plan_increment(v1_rows, v1_groups, images, scratch_pool, add_listing, normals_listed,
                   cfg: E01Config | None = None, *, normal_ratio: float = 0.40,
                   add_source: str = "increment") -> dict:
    """v1 행 · 칸을 고정하고, add_listing(새 원천 중앙 목록)의 pool 이미지 중 새 묶음만 v1 절차로 배정한다.

    돌려주는 dict: rows(v1 + 새, image_key 순) · new_rows · groups(v1 + 새) · holdout_v2 · report.
    """
    cfg = cfg or E01Config()
    seed = cfg.seed
    cg = candidate_groups(images, load_split_config())
    group_of, rule_version = cg["groups"], cg["stats"]["rule_version"]
    by_nkey = {nkey(k): g for k, g in group_of.items()}
    drift = [r["image_key"] for r in v1_rows if by_nkey.get(nkey(r["image_key"])) != r["group_id"]]
    if drift:
        raise ValueError(f"group ids differ from v1 for {len(drift)} rows, e.g. {drift[:3]}")
    v1_keys = {nkey(r["image_key"]) for r in v1_rows}
    defect_groups = {group_of[r.image_key] for r in images if r.category_ids != (101,)}
    rep = {"version": INCREMENT_VERSION, "rule_version": rule_version, "config": asdict(cfg),
           "normal_ratio": normal_ratio, "excluded": Counter()}

    # 스크래치 후보
    by_group = defaultdict(list)
    for p in sorted(scratch_pool, key=lambda p: p["image_key"]):
        k = nkey(p["image_key"])
        lst = add_listing.get(k)
        if lst is None:
            continue
        g = group_of[p["image_key"]]
        if k in v1_keys:
            rep["excluded"]["already_in_v1"] += 1
        elif p["other_class_ids"]:
            rep["excluded"]["scratch_other_class"] += 1
        elif g in v1_groups:
            rep["excluded"]["v1_group_frozen"] += 1
        else:
            by_group[g].append({**p, "group_id": g, "image_source": lst[0], "image_member": lst[1],
                                "image_crc32": lst[2], "collect_source": add_source})
    capped = []
    for members in by_group.values():
        members.sort(key=lambda s: rank(seed, s["image_key"]))
        for i, s in enumerate(members):
            s["group_rank"] = i
        capped += members[: cfg.group_cap]
        rep["excluded"]["scratch_group_cap"] += max(0, len(members) - cfg.group_cap)
    gsize = Counter(s["group_id"] for s in capped)
    gclass = {s["group_id"]: ("cabin" if s["part"] == CABIN else "other") for s in capped}

    # 공통 보류(새 묶음만, v1 규칙)
    hold = set()
    for cls in ("cabin", "other"):
        gids = sorted((g for g in gsize if gclass[g] == cls), key=lambda g: rank(seed, "hold|" + g))
        k = max(1, round(cfg.holdout_frac * len(gids))) if gids else 0
        limit = cfg.holdout_overshoot * cfg.holdout_frac * sum(gsize[g] for g in gids)
        n = 0
        for g in gids:
            if len([h for h in hold if gclass[h] == cls]) >= k:
                break
            if n + gsize[g] <= limit:
                hold.add(g)
                n += gsize[g]
    cell_of = {g: ("holdout", "holdout") for g in hold}

    # 사일로: 선실 → s1 · s2(첫 촬영 시각 순, 스크래치 수가 적은 쪽), 그 밖 → s3
    v1_sc = [r for r in v1_rows if r["role"] == "scratch"]
    silo_n = Counter(r["bucket"] for r in v1_sc)
    first = {}
    for s in capped:
        first[s["group_id"]] = min(first.get(s["group_id"], "9999"), s["date_captured"] or "9999")
    silo = {}
    for g in sorted((g for g in gsize if g not in hold), key=lambda g: (first[g], g)):
        if gclass[g] == "other":
            silo[g] = "s3"
        else:
            silo[g] = min(("s1", "s2"), key=lambda s: (silo_n[s], s))
            silo_n[silo[g]] += gsize[g]
    f = np.array([cfg.within_silo[s] for s in SPLITS])[:, None]
    for s_name in ("s1", "s2", "s3"):
        gids = sorted(g for g in silo if silo[g] == s_name)
        if not gids:
            continue
        base = Counter(r["split"] for r in v1_sc if r["bucket"] == s_name)
        counts = np.array([[float(base[sp])] for sp in SPLITS])
        total = np.array([counts.sum() + sum(gsize[g] for g in gids)])
        groups = [_Group(g, [], [], vec=np.array([float(gsize[g])])) for g in gids]
        order = {grp.gid: rank(seed, f"split|{s_name}|{grp.gid}") for grp in groups}
        placed = _greedy(groups, f * total, counts, np.array([1.0]),
                         lambda grp, order=order: (-grp.vec[0], order[grp.gid]))
        for g, b in placed.items():
            cell_of[g] = (s_name, SPLITS[b])
    new_rows = [_row(s, role="scratch", scheme=SCHEME, bucket=cell_of[s["group_id"]][0],
                     split=cell_of[s["group_id"]][1], group_rank=s["group_rank"],
                     category_ids="302", n_boxes=len(s["scratch_boxes"]), image_sha256="",
                     _boxes=s["scratch_boxes"]) for s in capped]

    # 정상(D2): 새 스크래치 칸 × 짝 부위마다 floor(n × ρ / (1 − ρ))
    need = defaultdict(Counter)
    for r in new_rows:
        need[(r["bucket"], r["split"])][cfg.normal_pair.get(r["part"], HULL)] += 1
    for c in need:
        for pt in need[c]:
            need[c][pt] = int(need[c][pt] * normal_ratio / (1 - normal_ratio))
    want_parts = {pt for c in need for pt in need[c]}
    used_groups = set(v1_groups) | set(gsize)
    ngroups = defaultdict(list)
    for r in images:
        if r.category_ids != (101,) or r.part not in want_parts:
            continue
        g = group_of[r.image_key]
        lst = normals_listed.get(nkey(r.image_key))
        if nkey(r.image_key) in v1_keys:
            rep["excluded"]["normal_already_in_v1"] += 1
        elif g in defect_groups:
            rep["excluded"]["normal_defect_group"] += 1
        elif g in used_groups:
            rep["excluded"]["normal_used_group"] += 1
        elif lst is None:
            rep["excluded"]["normal_not_in_source_zip"] += 1
        else:
            ngroups[(r.part, g)].append({
                "image_key": r.image_key, "official_split": r.official_split,
                "label_archive": r.archive, "label_member": r.member,
                "label_member_sha256": r.label_member_sha256, "width": r.width,
                "height": r.height, "part": r.part, "date_captured": r.date_captured or "",
                "group_id": g, "image_source": lst[0], "image_member": lst[1],
                "image_crc32": lst[2]})
    cells = sorted(need, key=lambda c: (c != ("holdout", "holdout"), c))
    for part in sorted(want_parts):
        gids = sorted((g for (pt, g) in ngroups if pt == part),
                      key=lambda g: (-len(ngroups[(part, g)]), rank(seed, f"normal|{g}")))
        for g in gids:
            open_cells = [c for c in cells if need[c].get(part, 0) > 0]
            if not open_cells:
                break
            members = sorted(ngroups[(part, g)], key=lambda p: rank(seed, p["image_key"]))
            size = min(len(members), cfg.normal_group_cap)
            fit = [c for c in open_cells if need[c][part] >= size]
            c = (min(fit, key=lambda c: (need[c][part], cells.index(c))) if fit
                 else max(open_cells, key=lambda c: (need[c][part], -cells.index(c))))
            take = min(size, need[c][part])
            need[c][part] -= take
            cell_of[g] = c
            for i, p in enumerate(members[:take]):
                new_rows.append(_row(p, role="normal", scheme=SCHEME, bucket=c[0], split=c[1],
                                     group_rank=i, category_ids="101", n_boxes=0,
                                     part_tier="cabin_engine" if part != HULL else "flat_hull",
                                     collect_source="normal-source-zip", _boxes=[]))
    rep["normal_shortfall"] = {f"{c[0]}/{c[1]}": v for c in cells
                               for v in [{k: n for k, n in need[c].items() if n}] if v}
    rep["excluded"] = dict(sorted(rep["excluded"].items()))
    new_groups = {g: {"bucket": c[0], "split": c[1]} for g, c in sorted(cell_of.items())}
    overlap = set(new_groups) & set(v1_groups)
    if overlap:
        raise ValueError(f"new groups overlap v1: {sorted(overlap)[:3]}")
    v1_plain = [{**r, "_boxes": None} for r in v1_rows]
    rows = sorted(v1_plain + new_rows, key=lambda r: r["image_key"])
    hv1 = [r for r in v1_rows if r["bucket"] == "holdout"]
    hnew = [r for r in new_rows if r["bucket"] == "holdout"]

    def hsum(rs):
        out = {}
        for role in ("scratch", "normal"):
            sel = [r for r in rs if r["role"] == role]
            out[role] = {"images": len(sel), "groups": len({r["group_id"] for r in sel}),
                         "by_part": dict(sorted(Counter(r["part"] for r in sel).items()))}
        return out
    holdout_v2 = {"version": "holdout-v2", "base": "holdout-v1(e01_v1_20261102_r3)",
                  "v1": hsum(hv1), "added": hsum(hnew), "v2": hsum(hv1 + hnew),
                  "groups": sorted({r["group_id"] for r in hv1 + hnew}),
                  "image_keys": sorted(r["image_key"] for r in hv1 + hnew)}
    rep["new_counts"] = dict(sorted(Counter(f"{r['role']}:{r['bucket']}/{r['split']}"
                                            for r in new_rows).items()))
    return {"rows": rows, "new_rows": new_rows, "groups": {**v1_groups, **new_groups},
            "holdout_v2": holdout_v2, "report": rep}


def write_increment(inc: dict, out_dir: str | Path, v1_selection_bytes: bytes,
                    v1_annotations: list[dict], inputs: dict) -> dict:
    """새 폴더 e01_v1_1/ 에 manifest 를 쓴다(덮어쓰기 0). v1 행 바이트 불변을 meta 에 남긴다."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists — selections are never overwritten")
    v1_rows = [r for r in inc["rows"] if r["_boxes"] is None]
    v1_same = _csv(sorted(v1_rows, key=lambda r: r["image_key"])) == v1_selection_bytes
    if not v1_same:
        raise ValueError("v1 rows do not reproduce v1 selection.csv bytes")
    meta_b = b_metadata(inc["new_rows"])
    new_ann = [json.loads(x) for x in meta_b["annotations.jsonl"].decode().splitlines()]
    ann = sorted(v1_annotations + new_ann, key=lambda a: (a["image_key"], a["bbox_xywh"]))
    files = {"selection.csv": _csv(inc["rows"]), "classes.yaml": meta_b["classes.yaml"],
             "annotations.jsonl": _jsonl(ann),
             "groups.json": json.dumps(inc["groups"], sort_keys=True, indent=1).encode() + b"\n",
             "table.json": json.dumps(table(inc["rows"]), ensure_ascii=False, sort_keys=True,
                                      indent=1).encode() + b"\n",
             "holdout_v2.json": json.dumps(inc["holdout_v2"], ensure_ascii=False, sort_keys=True,
                                           indent=1).encode() + b"\n"}
    problems = check(inc["rows"], holdout=True)
    meta = {"version": INCREMENT_VERSION, "variant": "e01_v1_1", "inputs": inputs,
            "report": inc["report"], "v1_rows_unchanged": v1_same,
            "frame_rule": "normal = EXIF-applied frame (label width/height); defect = stored frame",
            "counts": dict(sorted(Counter(f"{r['role']}:{r['split']}" for r in inc["rows"]).items())),
            "checks": problems,
            "files": {n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())}}
    files["meta.json"] = json.dumps(meta, ensure_ascii=False, sort_keys=True,
                                    indent=1).encode() + b"\n"
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                                  for n, b in sorted(files.items())).encode()
    (out / "e01_v1_1").mkdir(parents=True)
    for n, b in files.items():
        (out / "e01_v1_1" / n).write_bytes(b)
    return {"checks": problems, "counts": meta["counts"],
            "sha256sums": hashlib.sha256(files["SHA256SUMS"]).hexdigest()}


def main_increment(argv) -> int:
    import argparse
    import sys

    from data.audit import read_images_csv
    from data.paths import RealDataAccessDenied
    from data.vs_source import source_listing

    ap = argparse.ArgumentParser(description="E01 v1 고정 + 증분 묶음 → 분할 v1.1 · 보류셋 v2 manifest")
    ap.add_argument("--v1-dir", required=True, type=Path, help="e01_v1 폴더(selection.csv · groups.json)")
    ap.add_argument("--audit-dir", required=True, type=Path)
    ap.add_argument("--pool-dir", required=True, type=Path)
    ap.add_argument("--add-source", required=True, type=Path, help="검증 PASS 한 원천 tar 또는 ZIP")
    ap.add_argument("--add-name", required=True, help="원천 ZIP 이름, 예: 'VS_도막 손상_스크래치.zip'")
    ap.add_argument("--normal-zip", action="append", default=[], type=Path,
                    help="정상 원천 ZIP — 중앙 목록만 읽는다")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        out = check_selection_out(args.out)
    except (RealDataAccessDenied, FileExistsError) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    v1_rows, v1_body = read_selection(args.v1_dir / "selection.csv")
    v1_groups = json.loads((args.v1_dir / "groups.json").read_bytes())
    v1_ann = [json.loads(x) for x in
              (args.v1_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    images = read_images_csv(args.audit_dir / "audit_images.csv")
    scratch_pool = [json.loads(x) for x in (args.pool_dir / "scratch_pool_v1.jsonl")
                    .read_text(encoding="utf-8").splitlines()]
    add_listing = source_listing(args.add_source, args.add_name)
    inc = plan_increment(v1_rows, v1_groups, images, scratch_pool, add_listing,
                         normal_listing(args.normal_zip),
                         add_source=f"source:{unicodedata.normalize('NFC', args.add_name)}")
    inputs = {"v1": {n: sha(args.v1_dir / n) for n in
                     ("selection.csv", "groups.json", "annotations.jsonl", "SHA256SUMS")},
              "audit_images.csv": sha(args.audit_dir / "audit_images.csv"),
              "scratch_pool_v1.jsonl": sha(args.pool_dir / "scratch_pool_v1.jsonl"),
              "add_source": {"name": unicodedata.normalize("NFC", args.add_name),
                             "members": len(add_listing)},
              "normal_zips": {unicodedata.normalize("NFC", p.name): p.stat().st_size
                              for p in args.normal_zip}}
    summary = write_increment(inc, out, v1_body, v1_ann, inputs)
    summary["holdout_v2"] = {k: inc["holdout_v2"][k] for k in ("v1", "added", "v2")}
    summary["report"] = inc["report"]
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if not summary["checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

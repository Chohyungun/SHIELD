"""누수 차단 분할 시험 — 묶음 · 보류 · 사일로(IID/Non-IID) · 희소 분기(A3) · 하한 투영(A4) ·
동결 holdout(A1). 숨은 세션은 합성 정답이며 실데이터에는 없다."""

import random
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import pytest

from data.split import (
    build_split,
    check_holdout_independence,
    check_no_leakage,
    load_split_config,
    project_floor,
)

ALL = (101, 201, 202, 203, 204, 205, 206, 207, 301, 302, 303)
GPC20 = {c: 20 for c in ALL}


def _rows(factory, gpc=GPC20, **kw):
    return factory(gpc, **kw)


def _cells(res, scheme):
    return {k: (b, s) for k, sch, b, s in res.assignments if sch == scheme}


def _holdout(res, scheme="iid"):
    return {k for k, (b, _) in _cells(res, scheme).items() if b == "holdout"}


# --------------------------------------------------------------------------- A4 투영


def test_project_floor_example_from_review():
    q = project_floor(np.array([0.98, 0.01, 0.01]), 0.05)
    assert np.allclose(q, [0.90, 0.05, 0.05])


def test_project_floor_properties():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = rng.dirichlet([0.5, 0.5, 0.5])
        q = project_floor(p, 0.05)
        assert q.min() >= 0.05 - 1e-12 and abs(q.sum() - 1) < 1e-12
        if p.min() >= 0.05:
            assert np.allclose(q, p)
        # 투영은 하한을 넘는 성분에서 같은 양을 뺀다(유클리드 투영의 해).
        free = q > 0.05 + 1e-12
        if free.sum() > 1:
            assert np.allclose((p - q)[free], (p - q)[free][0])


def test_project_floor_infeasible():
    with pytest.raises(ValueError):
        project_floor(np.array([0.5, 0.3, 0.2]), 0.4)


# --------------------------------------------------------------------------- 묶음


def test_r2_groups_reconstruct_hidden_sessions(rows_factory):
    rows, sessions = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    by_group = defaultdict(set)
    for key, gid in res.groups.items():
        by_group[gid].add(sessions[key])
    assert all(len(s) == 1 for s in by_group.values())
    assert len(by_group) == len(set(sessions.values()))


def test_group_ids_and_assignments_ignore_input_order(rows_factory):
    rows, _ = _rows(rows_factory)
    shuffled = rows[:]
    random.Random(5).shuffle(shuffled)
    a = build_split(rows, load_split_config())
    b = build_split(shuffled, load_split_config())
    assert a.groups == b.groups and a.assignments == b.assignments


def test_r4_and_external_relations_merge_groups(rows_factory):
    rows, sessions = _rows(rows_factory)
    det = [r for r in rows if r.poly_sig]
    a, b = det[0], next(r for r in det if sessions[r.image_key] != sessions[det[0].image_key])
    rows = [replace(r, poly_sig=a.poly_sig) if r.image_key == b.image_key else r for r in rows]
    c, d = rows[10], rows[200]
    res = build_split(rows, load_split_config(), relations=[(c.image_key, d.image_key, "R1")])
    assert res.groups[a.image_key] == res.groups[b.image_key]
    assert res.groups[c.image_key] == res.groups[d.image_key]
    for scheme in ("iid", "noniid"):
        cells = _cells(res, scheme)
        assert cells[a.image_key] == cells[b.image_key]
        assert cells[c.image_key] == cells[d.image_key]
    assert check_no_leakage(res) == []


def test_quarantined_image_still_links_groups(rows_factory):
    rows, sessions = _rows(rows_factory)
    det = [r for r in rows if r.poly_sig]
    a = det[0]
    b = next(r for r in det if sessions[r.image_key] != sessions[a.image_key])
    q = next(r for r in det if sessions[r.image_key] not in (sessions[a.image_key],
                                                             sessions[b.image_key]))
    # q 는 격리됐다. a –R4– q –R1– b 로만 이어진다 — a · b 는 q 를 거쳐 같은 묶음이어야 한다.
    rows = [replace(r, poly_sig=a.poly_sig, quarantine="A09.oob", task_det=0, task_cls=0)
            if r.image_key == q.image_key else r for r in rows]
    res = build_split(rows, load_split_config(), relations=[(q.image_key, b.image_key, "R1")])
    assert res.groups[a.image_key] == res.groups[b.image_key] == res.groups[q.image_key]
    assert q.image_key not in _cells(res, "iid")


# --------------------------------------------------------------------------- 보류 · 사일로


def test_holdout_ratio_and_class_band(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    assert res.status == "OK"
    h = res.report["holdout"]
    assert abs(h["frac"] - 0.10) <= 0.015
    for c, v in h["by_class"].items():
        assert 0.07 <= v["frac"] <= 0.13, c


def test_holdout_identical_across_schemes_and_disjoint(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    assert _holdout(res, "iid") == _holdout(res, "noniid")
    for scheme in ("iid", "noniid"):
        cells = _cells(res, scheme)
        assert len(cells) == len({r.image_key for r in rows})
        assert {b for b, _ in cells.values()} == {"holdout", "s1", "s2", "s3"}
    assert check_no_leakage(res) == []


def test_groups_never_span_cells(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    for scheme in ("iid", "noniid"):
        cells = _cells(res, scheme)
        per_group = defaultdict(set)
        for key, cell in cells.items():
            per_group[res.groups[key]].add(cell)
        assert all(len(v) == 1 for v in per_group.values())


def test_within_silo_ratios(rows_factory):
    # 사일로 안 클래스당 묶음이 30개쯤이면 70/15/15 를 ±3 %p 안에 맞출 수 있다. 묶음이 6개쯤이면
    # 클래스마다 4/1/1(0.667)이 최선이라 이 허용오차는 정의상 닿지 않는다(보고만 하는 목표).
    rows, _ = _rows(rows_factory, gpc={c: 100 for c in ALL}, images_per_group=1)
    res = build_split(rows, load_split_config())
    for scheme in ("iid", "noniid"):
        for silo, fr in res.report["schemes"][scheme]["within_silo_frac"].items():
            assert abs(fr["train"] - 0.70) <= 0.03, (scheme, silo, fr)
            assert abs(fr["val"] - 0.15) <= 0.03 and abs(fr["test"] - 0.15) <= 0.03


def test_iid_silos_are_balanced(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    cells = _cells(res, "iid")
    cls = {r.image_key: r.category_ids[0] for r in rows}
    for c in ALL:
        per_silo = Counter(cells[k][0] for k in cells if cls[k] == c and cells[k][0] != "holdout")
        total = sum(per_silo.values())
        assert all(abs(per_silo[s] / total - 1 / 3) <= 0.1 for s in ("s1", "s2", "s3")), c


def test_noniid_follows_projected_targets(rows_factory):
    rows, _ = _rows(rows_factory, gpc={c: 40 for c in ALL})
    res = build_split(rows, load_split_config())
    q = res.report["schemes"]["noniid"]["q"]
    assert q["101"] == pytest.approx([1 / 3] * 3)
    for c, row in q.items():
        assert min(row) >= 0.05 - 1e-6 and sum(row) == pytest.approx(1, abs=1e-5)  # 보고서는 6자리 반올림
    realized = res.report["schemes"]["noniid"]["silo_class_share"]
    for c, row in q.items():
        for s, share in zip(("s1", "s2", "s3"), row):
            assert abs(realized[c][s] - share) <= 0.12, (c, s)
    spread = [max(r) - min(r) for c, r in q.items() if c != "101"]
    assert max(spread) > 0.3  # 실제로 편향이 걸렸는지


def test_official_split_preserved_and_crosstab(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    origin = {r.image_key: r.official_split for r in rows}
    assert {row["image_key"]: row["official_split"] for row in res.rows} == origin
    xt = res.report["schemes"]["iid"]["official_split_crosstab"]
    assert sum(sum(v.values()) for v in xt.values()) == len(rows)
    assert res.report["groups"]["spanning_official_splits"] > 0


def test_seed_changes_assignment(rows_factory):
    rows, _ = _rows(rows_factory)
    a = build_split(rows, load_split_config())
    b = build_split(rows, replace(load_split_config(), split_seed=7))
    assert a.groups == b.groups and a.assignments != b.assignments


# --------------------------------------------------------------------------- 게이트 상태(A3)


def _sparse_rows(factory, n):
    gpc = dict(GPC20)
    gpc[205] = n
    return factory(gpc)


def test_one_group_class_is_fatal(rows_factory):
    rows, _ = _sparse_rows(rows_factory, 1)
    res = build_split(rows, load_split_config())
    assert res.status == "FATAL"
    assert {c["code"] for c in res.codes} == {"class_too_few_groups:205"}
    assert res.assignments == []


def test_excluded_class_unblocks_fatal(rows_factory):
    rows, _ = _sparse_rows(rows_factory, 1)
    res = build_split(rows, replace(load_split_config(), exclude_classes=(205,)))
    assert res.status == "OK"
    q = {row["image_key"]: row["quarantine"] for row in res.rows if 205 in row["category_ids"]}
    assert q and all(v == "class_excluded" for v in q.values())
    assert not set(q) & set(_cells(res, "iid"))


def test_two_group_class_needs_approval(rows_factory):
    rows, _ = _sparse_rows(rows_factory, 2)
    res = build_split(rows, load_split_config())
    assert res.status == "NEEDS_APPROVAL"
    assert res.codes == [{"code": "sparse_class:205", "kind": "approval", "approved_by": None}]
    assert res.assignments == []


@pytest.mark.parametrize("n,expect_cells", [
    (2, {"holdout", "s?/train#1"}),
    (9, {"holdout", "s?/train#1", "s?/train#2", "s?/train#3", "s?/test#1", "s?/test#2",
         "s?/test#3", "s?/val#1", "s?/val#2"}),
])
def test_sparse_branch_after_approval(rows_factory, n, expect_cells):
    rows, sessions = _sparse_rows(rows_factory, n)
    cfg = replace(load_split_config(), approvals={"sparse_class:205": "docs/local/test#q"})
    res = build_split(rows, cfg)
    assert res.status == "OK"
    assert res.codes == [{"code": "sparse_class:205", "kind": "approval",
                          "approved_by": "docs/local/test#q"}]
    for scheme in ("iid", "noniid"):
        cells = _cells(res, scheme)
        groups_in = defaultdict(set)
        for key, cell in cells.items():
            if sessions[key][0] == 205:
                groups_in[cell].add(sessions[key])
        assert all(len(g) == 1 for g in groups_in.values())  # 한 칸에 묶음 하나
        labels = set()
        counts = Counter()
        for (bucket, split) in groups_in:
            if bucket == "holdout":
                labels.add("holdout")
            else:
                counts[split] += 1
                labels.add(f"s?/{split}#{counts[split]}")
        assert labels == expect_cells, scheme
        na = res.report["schemes"][scheme]["na_cells"].get("205", [])
        assert len(na) == 9 - (n - 1)


def test_giant_group_needs_approval(rows_factory):
    rows, _ = rows_factory(GPC20, sizes={(202, 0): 40})
    res = build_split(rows, load_split_config())
    assert res.status == "NEEDS_APPROVAL"
    assert "giant_group" in {c["code"] for c in res.codes}
    ok = build_split(rows, replace(load_split_config(), approvals={"giant_group": "ref"}))
    assert ok.status == "OK"


def test_duplicate_file_names_need_approval(rows_factory):
    rows, _ = _rows(rows_factory)
    rows = [replace(r, quarantine="A05.dup_file_name", task_det=0, task_cls=0)
            if i == 3 else r for i, r in enumerate(rows)]
    res = build_split(rows, load_split_config())
    assert res.status == "NEEDS_APPROVAL" and res.codes[0]["code"] == "dup_file_name"


def test_parse_failure_rate_needs_approval(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config(), audit_summary={"parse_failure_rate": 0.01})
    assert {c["code"] for c in res.codes} == {"parse_failure_rate"}


# --------------------------------------------------------------------------- 동결 holdout(A1)


def _provisional(rows_factory):
    rows, sessions = _rows(rows_factory)
    prov = build_split(rows, load_split_config())
    cells = _cells(prov, "iid")
    holdout = {k for k, (b, _) in cells.items() if b == "holdout"}
    train = sorted(k for k, (b, s) in cells.items() if s == "train")
    test = sorted(k for k, (b, s) in cells.items() if s == "test")
    exposed = set(train[::2])
    return rows, sessions, prov, holdout, exposed, train, test


def test_final_stage_without_new_links_keeps_holdout(rows_factory):
    rows, _, _, holdout, exposed, _, _ = _provisional(rows_factory)
    fin = build_split(rows, load_split_config(), stage="final", frozen_holdout=holdout,
                      exposed=exposed)
    assert fin.status == "OK"
    assert _holdout(fin) == holdout
    assert fin.independence["evicted"] == 0 and fin.independence["absorbed"] == 0
    assert check_holdout_independence(fin, exposed) == []


def test_final_stage_evicts_holdout_linked_to_exposed_and_absorbs_clean(rows_factory):
    rows, _, prov, holdout, exposed, _, test = _provisional(rows_factory)
    h = sorted(holdout)
    h_other = next(k for k in h if prov.groups[k] != prov.groups[h[0]])
    exposed_img = min(exposed)
    clean_test = next(k for k in test if k not in exposed)
    relations = [(exposed_img, h[0], "R1"), (h_other, clean_test, "R1")]
    fin = build_split(rows, load_split_config(), stage="final", frozen_holdout=holdout,
                      exposed=exposed, relations=relations)
    final_h = _holdout(fin)
    assert h[0] not in final_h and exposed_img not in final_h
    assert clean_test in final_h
    group_of = fin.groups
    evicted = {k for k in holdout if group_of[k] == group_of[h[0]]}
    absorbed = {k for k in final_h - holdout}
    assert fin.independence["evicted"] == len(evicted)
    assert fin.independence["absorbed"] == len(absorbed) > 0
    assert not final_h & exposed
    assert check_holdout_independence(fin, exposed) == []
    assert check_no_leakage(fin) == []


def test_exposed_images_never_move_into_holdout(rows_factory):
    rows, _, _, holdout, exposed, _, _ = _provisional(rows_factory)
    keys = sorted(r.image_key for r in rows)
    rng = random.Random(3)
    n_ok = 0
    for _ in range(5):
        rel = [(rng.choice(keys), rng.choice(keys), "R1") for _ in range(30)]
        fin = build_split(rows, replace(load_split_config(),
                                        approvals={"holdout_ratio_drift": "t", "giant_group": "t"}),
                          stage="final", frozen_holdout=holdout, exposed=exposed, relations=rel)
        if fin.status != "OK":
            continue
        n_ok += 1
        assert not _holdout(fin) & exposed
        assert check_holdout_independence(fin, exposed) == []
    assert n_ok >= 3


def test_frozen_holdout_already_exposed_is_fatal(rows_factory):
    rows, _, _, holdout, exposed, _, _ = _provisional(rows_factory)
    fin = build_split(rows, load_split_config(), stage="final", frozen_holdout=holdout,
                      exposed=exposed | {min(holdout)})
    assert fin.status == "FATAL"
    assert {c["code"] for c in fin.codes} == {"exposed_in_frozen_holdout"}


def test_holdout_drift_needs_approval(rows_factory):
    rows, _, prov, holdout, exposed, _, _ = _provisional(rows_factory)
    gids = sorted({prov.groups[k] for k in holdout})
    small = {k for k in holdout if prov.groups[k] in gids[: len(gids) // 3]}
    fin = build_split(rows, load_split_config(), stage="final", frozen_holdout=small,
                      exposed=exposed)
    assert fin.status == "NEEDS_APPROVAL"
    assert "holdout_ratio_drift" in {c["code"] for c in fin.codes}


def test_check_no_leakage_detects_tampering(rows_factory):
    rows, _ = _rows(rows_factory)
    res = build_split(rows, load_split_config())
    cells = _cells(res, "iid")
    victim = next(k for k in sorted(cells) if cells[k] != ("s1", "train"))
    bad = [(k, sch, "s1", "train") if (k == victim and sch == "iid") else (k, sch, b, s)
           for k, sch, b, s in res.assignments]
    assert check_no_leakage(replace(res, assignments=bad))


def test_r3_fallback_links_same_day_and_part(rows_factory):
    rows, sessions = _rows(rows_factory)
    a = rows[0]
    other = next(r for r in rows if sessions[r.image_key] != sessions[a.image_key]
                 and r.part != a.part)
    moved = replace(other, part=a.part, fname_token2="99", date_captured=a.date_captured[:10]
                    + " 23:00:00")
    rows = [moved if r.image_key == other.image_key else r for r in rows]
    r2 = build_split(rows, load_split_config())
    assert r2.groups[a.image_key] != r2.groups[other.image_key]
    r3 = build_split(rows, replace(load_split_config(), group_rules=("R3", "R4")))
    assert r3.groups[a.image_key] == r3.groups[other.image_key]
    assert r3.meta["group_rule_version"] == "g1:R3+R4"


def test_candidate_groups_match_split_groups_and_report_stats(rows_factory):
    from data.split import candidate_groups

    rows, sessions = _rows(rows_factory)
    cg = candidate_groups(rows, load_split_config())
    assert cg["groups"] == build_split(rows, load_split_config()).groups
    st = cg["stats"]
    assert st["n_groups"] == len(set(sessions.values()))
    assert st["max_size"] == 3 and st["groups_per_class"]["202"] == 20
    assert st["rule_version"] == "g1:R2(30m)+R4"


def test_r2_day_bounded_cuts_at_midnight(rows_factory):
    rows, sessions = _rows(rows_factory)
    a = rows[0]
    b = next(r for r in rows if sessions[r.image_key] != sessions[a.image_key])
    # 같은 부위 · 23:58 과 다음 날 00:01 → 3분 차이
    day = a.date_captured[:10]
    nxt = f"{day[:8]}{int(day[8:]) + 1:02d}"
    rows = [replace(r, date_captured=f"{day} 23:58:00") if r.image_key == a.image_key else
            replace(r, date_captured=f"{nxt} 00:01:00", part=a.part, fname_token2=a.fname_token2)
            if r.image_key == b.image_key else r for r in rows]
    plain = build_split(rows, load_split_config())
    assert plain.groups[a.image_key] == plain.groups[b.image_key]
    bounded = build_split(rows, replace(load_split_config(), r2_day_bounded=True))
    assert bounded.groups[a.image_key] != bounded.groups[b.image_key]
    assert bounded.meta["group_rule_version"] == "g1:R2(30m,day)+R4"

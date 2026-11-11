"""설계 노출 방지 회귀 시험 — 설계 노출 묶음은 어떤 단계에서도 holdout · test 에 들어가지 않는다.

노출 = 앵커(시연 참고) · 기열람 표본 · 설계에 쓴 이미지. 그 이미지와 같은 묶음(격리 이미지 포함 연결 성분)
전체가 평가 분할(holdout · 사일로 test)에서 빠져야 하며, 그렇지 않은 분할 결과는 manifest 로 쓰지 못한다.
"""

from dataclasses import replace
from datetime import datetime

import pytest

from data.fixtures import make_audit_rows
from data.manifest import write_manifest
from data.split import build_split, check_exposure_isolation, load_split_config

GPC = {c: 20 for c in (101, 201, 202, 203, 204, 205, 206, 207, 301, 302, 303)}  # 3 × 220 = 660


def _eval_cells(res):
    return {(k, sch): (b, s) for k, sch, b, s in res.assignments if b == "holdout" or s == "test"}


def _exposed_groups(res, exposed):
    return {res.groups[k] for k in exposed}


def _members(res, gids):
    return {k for k, g in res.groups.items() if g in gids}


def test_provisional_holdout_and_test_exclude_exposed_groups():
    rows, _ = make_audit_rows(GPC)
    base = build_split(rows, load_split_config())
    # 아무 조치가 없으면 holdout 에 들어갔을 이미지들을 노출로 지정한다(최악의 경우).
    hold = sorted(k for k, sch, b, _ in base.assignments if b == "holdout" and sch == "iid")
    test = sorted(k for k, sch, _, s in base.assignments if s == "test" and sch == "noniid")
    exposed = set(hold[::3]) | set(test[::3])
    res = build_split(rows, load_split_config(), exposed=exposed)
    assert res.status in ("OK", "NEEDS_APPROVAL")
    banned = _members(res, _exposed_groups(res, exposed))
    leaked = {k for (k, _sch) in _eval_cells(res)} & banned
    assert leaked == set()
    assert check_exposure_isolation(res) == []
    assert res.independence["exposed_in_eval"] == 0


def test_final_stage_silo_test_excludes_exposed_groups_and_manifest_enforces(tmp_path):
    rows, _ = make_audit_rows(GPC)
    prov = build_split(rows, load_split_config())
    holdout = {k for k, sch, b, _ in prov.assignments if b == "holdout" and sch == "iid"}
    test = sorted(k for k, sch, _, s in prov.assignments if s == "test")
    exposed = set(test[::2])
    fin = build_split(rows, replace(load_split_config(), approvals={"holdout_ratio_drift": "t"}),
                      stage="final", frozen_holdout=holdout, exposed=exposed)
    assert fin.status == "OK"
    banned = _members(fin, _exposed_groups(fin, exposed))
    assert not {k for (k, _sch) in _eval_cells(fin)} & banned
    assert check_exposure_isolation(fin) == []
    write_manifest(fin, tmp_path / "ok", now=datetime(2026, 1, 1), code_commit="x")
    # 배정을 조작해 노출 이미지를 test 로 옮기면 manifest 쓰기가 거부한다.
    k = min(exposed)
    bad = [(a, sch, b, "test") if a == k else (a, sch, b, s) for a, sch, b, s in fin.assignments]
    tampered = replace(fin, assignments=bad)
    assert check_exposure_isolation(tampered)
    with pytest.raises(ValueError):
        write_manifest(tampered, tmp_path / "bad", now=datetime(2026, 1, 1), code_commit="x")


def test_unresolved_exposure_entries_are_fatal():
    rows, _ = make_audit_rows(GPC)
    res = build_split(rows, load_split_config(), exposed={"no_such_image.jpg"})
    assert res.status == "FATAL"
    assert {c["code"] for c in res.codes} == {"exposure_unresolved"}


def test_exposure_list_formats_and_provenance(tmp_path):
    import hashlib

    from data.split import resolve_exposure

    rows, _ = make_audit_rows(GPC)
    keys = sorted(r.image_key for r in rows)
    path = tmp_path / "exposure.csv"
    path.write_text("image_key,image_sha256\n"
                    f"{keys[0]},\n,{'a' * 64}\n,{'b' * 64}\n", encoding="utf-8")
    # 이미지 해시 표가 없으면(라벨 단계) 해시 항목은 풀리지 않고 분할은 FATAL
    exp = resolve_exposure(path)
    assert exp.keys == frozenset({keys[0], "sha256:" + "a" * 64, "sha256:" + "b" * 64})
    assert exp.source == {"name": "exposure.csv",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "entries": 3, "resolved": 1}
    res = build_split(rows, load_split_config(), exposed=exp.keys, exposure_sources=[exp.source])
    assert res.status == "FATAL" and res.meta["exposure_sources"] == [exp.source]
    # 해시 표가 있으면 풀린다
    exp2 = resolve_exposure(path, sha_to_key={"a" * 64: keys[1], "b" * 64: keys[2]})
    assert exp2.keys == frozenset(keys[:3]) and exp2.source["resolved"] == 3
    assert build_split(rows, load_split_config(), exposed=exp2.keys).status == "OK"

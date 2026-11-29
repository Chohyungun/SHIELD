"""부록 A v1.1 증거 · 크기 구간 분석 · 주 지표 CI(검증 규칙, 미니스펙 구현 규약 §5). 합성만 쓴다."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from train_fixtures import DET_AIHUB, make_synthetic_subset

from training import evaluate as ev_mod
from training import final_eval as fe
from training import size_bins as sb
from training.config import load_config
from training.data import Item
from training.evaluate import Detections, contract_records, write_result
from training.hashing import pretty_json_bytes, sha256_bytes
from training.importer import import_subset
from training.postprocess import PostCfg, postprocess_raw
from training.preprocess import letterbox_params
from training.run import run_training
from training.scoring import (
    SCORER_VERSION,
    bootstrap,
    greedy_match,
    iou_matrix,
    scorer_sha256,
    summarize,
)
from training.size_evidence import (
    EvidenceError,
    build_ci,
    build_size_source,
    dec,
    enc,
    image_evidence,
)

ROOT = Path(__file__).resolve().parents[2]

# ---- 합성 도우미 ----------------------------------------------------------------------------


def item(key, group, boxes_xywh=(), W=640, H=640, normal=False, site="s1"):
    return Item(
        key,
        f"{key}.jpg",
        W,
        H,
        site,
        "test",
        group,
        normal,
        tuple(sorted((0, *map(float, b)) for b in boxes_xywh)),
    )


def det(xyxy=(), scores=()):
    return Detections(
        np.asarray(xyxy, float).reshape(-1, 4),
        np.asarray(scores, float),
        np.zeros(len(scores), np.int64),
    )


PROV = {
    "run_id": "r",
    "experiment": "E01",
    "arm": "pooled",
    "local_silo": None,
    "seed": 0,
    "split": "test",
}
RUN_FIELDS = ("run_id", "experiment", "arm", "local_silo", "seed", "split")


def rt(o):
    return json.loads(pretty_json_bytes(o))


def fsha(final):
    return sha256_bytes(pretty_json_bytes(final))


def build(sites: dict, prov=PROV, input_wh=(640, 640), frozen=None):
    """sites[site] = [(Item, Detections)] → (증거, 주 결과, CI). final_eval 과 같은 출처 연결 · JSON 왕복."""
    mem, contracts, recs, pairs = {}, {}, {}, {}
    for s, rows in sites.items():
        items = [i for i, _ in rows]
        p = {i.image_key: d for i, d in rows}
        mem[s] = (items, p, p)
        recs[s] = contract_records(items, p, p)
        contracts[s] = summarize(recs[s], 1)
        pairs[s] = [(i.image_key, i.group_id) for i in items]
    run = {k: prov[k] for k in RUN_FIELDS}
    ident = {
        "checkpoint": {"name": "round_0001.pt", "sha256": prov.get("ck", "c" * 64)},
        "model_state_sha256": "m" * 64,
        "result_sha256": "r" * 64,
    }
    scorer = {"version": SCORER_VERSION, "source_sha256": scorer_sha256()}
    final = rt(
        {
            **run,
            **ident,
            "frozen": {"file": "f.json", "sha256": frozen} if frozen else None,
            "scores": {s: {"contract": c} for s, c in contracts.items()},
            "scorer": {"contract": scorer},
        }
    )
    full = {
        **run,
        **ident,
        "final_result_sha256": fsha(final),
        "frozen_manifest_sha256": frozen,
        "data": {"subset_complete_sha256": "d" * 64},
        "scorer": scorer,
        "input_wh": list(input_wh),
    }
    ev = rt(build_size_source(mem, contracts, full))
    ci = rt(build_ci(recs, pairs, 1, full, bootstrap))
    return ev, final, ci


def an(ev, final, ci, run_id=None, split=None):
    return sb.analyze(
        ev,
        final,
        ci,
        final_result_sha256=fsha(final),
        run_id=run_id or final["run_id"],
        split=split or final["split"],
    )


def three_sites(extra=None):
    """사이트 3곳, 묶음 여러 개, 구간 셋 모두 정답이 있는 기본 배치."""
    sites = {}
    for s in ("s1", "s2", "s3"):
        rows = []
        for g in range(4):
            rows.append(
                (
                    item(
                        f"{s}_{g}a",
                        f"{s}g{g}",
                        [(10, 10, 20, 20), (100, 100, 50, 50), (300, 300, 120, 120)],
                        site=s,
                    ),
                    det([[10, 10, 30, 30], [300, 300, 420, 420]], [0.9, 0.8]),
                )
            )
            rows.append(
                (item(f"{s}_{g}n", f"{s}g{g}", normal=True, site=s), det([[0, 0, 5, 5]], [0.3]))
            )
        sites[s] = rows
    if extra:
        sites.update(extra)
    return sites


# ---- A7: 경계 · 축척 ----------------------------------------------------------------------------


def test_bin_edges_exact():
    assert sb.size_bin(1024.0) == "medium" and sb.size_bin(np.nextafter(1024.0, 0)) == "small"
    assert sb.size_bin(9216.0) == "large" and sb.size_bin(np.nextafter(9216.0, 0)) == "medium"
    a, q, m = sb.box_scale(np.array([[0, 0, 32, 32], [0, 0, 96, 96]]), 1.0, 1.0)
    assert (
        [sb.size_bin(x) for x in a] == ["medium", "large"] and q[0] == 1024 / 409600 and m[0] == 32
    )
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(sb.AnalysisInputError):
            sb.size_bin(bad)
    with pytest.raises(sb.AnalysisInputError):
        sb.box_scale(np.array([[5, 5, 5, 20]]), 1.0, 1.0)  # 폭 0 은 작은 구간이 아니라 입력 오류


def test_non_square_uses_per_axis_rounded_scale():
    W, H = 1000, 333
    lb = letterbox_params(W, H, 640, 640)
    sx, sy = lb.new_w / W, lb.new_h / H
    assert sx != sy  # new_h = round(213.12) = 213
    w, h = 50.0, 50.01
    a_true = (w * sx) * (h * sy)
    s = 640 / max(W, H)
    a_common = (w * s) * (h * s)
    assert sb.size_bin(a_true) == "small" and sb.size_bin(a_common) == "medium"
    e = image_evidence(item("k", "g", [(0, 0, w, h)], W=W, H=H), det())
    assert (e["sx"], e["sy"]) == (sx, sy) and (e["new_w"], e["new_h"]) == (640, 213)


# ---- A7: 매칭 보존 반례 ---------------------------------------------------------------------------


def test_coordinate_rounding_counterexample_keeps_raw_match():
    gts = [(0, 0, 31.9996, 32), (0, 0, 32.0002, 32)]
    it = item("k", "g", gts)
    d = det([[0, 0, 31.99985, 32]], [0.9])
    e = image_evidence(it, d)
    md = dec(e["gt"]["match_det"])
    xyxy = dec(e["gt"]["xyxy"])
    a, _, _ = sb.box_scale(xyxy, 1.0, 1.0)
    assert md.tolist() == [0, -1] and sb.size_bin(a[0]) == "small" and sb.size_bin(a[1]) == "medium"
    rounded = np.round(d.boxes_xyxy, 3)  # 게시 예측 파일의 xywh 3자리 복원
    m = greedy_match(iou_matrix(rounded, xyxy), d.scores, np.ones((1, 2), bool), 0.5)
    assert m.tolist() == [1]  # 반올림 좌표로 다시 맞추면 중간 구간 정답이 TP 가 된다
    assert dec(e["det"]["xyxy"]).tobytes() == d.boxes_xyxy.tobytes()


def test_score_rounding_counterexample():
    s32 = np.float32(0.24999959766864777)
    raw = torch.zeros(1, 5, 1)
    raw[0, :4, 0] = torch.tensor([10.0, 10.0, 4.0, 4.0])
    raw[0, 4, 0] = torch.tensor(s32)
    _boxes, scores, _ = postprocess_raw(raw, PostCfg("deploy", 0.25, 0.7, 300))[0]
    assert len(scores) == 0  # 원 float32 점수는 운영점 밖
    assert round(float(s32), 6) >= 0.25  # 6자리 반올림 파일로 복원하면 운영점 안으로 들어온다
    e = enc(np.array([s32], np.float32))
    assert dec(json.loads(json.dumps(e))).tobytes() == np.array([s32], np.float32).tobytes()


def test_presplit_by_bin_would_change_result():
    """작은 정답 S · 중간 정답 M 을 한 예측이 둘 다 IoU ≥ 0.5 로 덮을 때 — 전체 매칭은 M, 선분할은 S."""
    it = item("k", "g", [(0, 0, 31, 31), (0, 0, 34, 34)])
    d = det([[0, 0, 33, 33]], [0.9])
    ev, final, ci = build({"s1": [(it, d)]})
    out = an(ev, final, ci)
    cells = out["sites"]["s1"]
    assert (cells["small"]["tp"], cells["small"]["fn_near"], cells["medium"]["tp"]) == (0, 1, 1)
    xyxy = dec(ev["sites"]["s1"]["images"][0]["gt"]["xyxy"])
    small_only = xyxy[:1]  # 선분할: 작은 구간 정답만 두고 다시 매칭
    m = greedy_match(iou_matrix(d.boxes_xyxy, small_only), d.scores, np.ones((1, 1), bool), 0.5)
    assert m.tolist() == [0]  # 선분할이면 작은 구간 TP 1 — 다른 결과


def test_ties_and_300_truncation_preserved():
    A = 400
    raw = torch.zeros(1, 5, A)
    xs = torch.arange(A, dtype=torch.float32)
    raw[0, 0] = (xs % 20) * 30 + 10
    raw[0, 1] = (xs // 20) * 30 + 10
    raw[0, 2] = raw[0, 3] = 8.0  # 겹치지 않는 상자
    raw[0, 4] = 0.9
    raw[0, 4, :5] = 0.95  # 동점 무리
    b, s, c = postprocess_raw(raw, PostCfg("deploy", 0.25, 0.7, 300))[0]
    assert len(s) == 300
    d = Detections(b, s, c)
    e = image_evidence(item("k", "g", [(6, 6, 8, 8)], W=640, H=640), d)
    assert dec(e["det"]["rank"]).tolist() == list(range(300))
    assert (
        dec(e["det"]["score"]).tobytes() == s.tobytes()
        and dec(e["det"]["xyxy"]).tobytes() == b.tobytes()
    )
    # 동점: 같은 정답을 덮는 두 예측 중 앞 순번이 TP(stable), 뒤는 중복
    t = det([[0, 0, 10, 10], [0, 0, 10, 10.5]], [0.5, 0.5])
    k = image_evidence(item("t", "g", [(0, 0, 10, 10)]), t)["det"]["kind"]
    assert k == ["tp", "duplicate"]


# ---- A7: 이미지 · 사이트 · 묶음 경우 ------------------------------------------------------------------


def test_normal_and_zero_detection_images_are_kept():
    rows = [
        (item("n", "g1", normal=True), det([[0, 0, 40, 40]], [0.5])),
        (item("z", "g2", [(0, 0, 40, 40)]), det()),
        (item("e", "g3"), det()),
    ]
    sites = three_sites()
    sites["s1"] = rows
    ev, final, ci = build(sites)
    ims = {im["image_key"]: im for im in ev["sites"]["s1"]["images"]}
    assert set(ims) == {"n", "z", "e"}
    assert ims["n"]["det"]["kind"] == ["normal_image"] and ims["z"]["gt"]["fn_kind"] == ["missed"]
    out = an(ev, final, ci)
    assert out["status"] == "ok"
    assert out["fp_by_pred_box_size"]["s1"]["medium"]["normal_image"] == 1


def test_zero_gt_site_gives_null_and_null_site_mean():
    s3 = [(item(f"n{g}", f"g{g}", normal=True, site="s3"), det()) for g in range(3)]
    sites = three_sites()
    sites["s3"] = s3
    ev, final, ci = build(sites)
    out = an(ev, final, ci)
    c = out["sites"]["s3"]["small"]
    assert c["n_gt"] == 0 and c["recall"] is None and c["lo"] is None and c["flags"] == ["no_gt"]
    summ = sb.summarize_runs([out], "test", seeds=(0,))
    assert summ["runs"]["r"]["site_mean"]["small"] is None


def test_single_bundle_point_only():
    rows = [
        (item(f"k{i}", "only", [(0, 0, 20, 20)]), det([[0, 0, 20, 20]], [0.9])) for i in range(3)
    ]
    rows.append((item("other", "g2", normal=True), det()))
    ev, final, ci = build({"s1": rows})
    c = an(ev, final, ci)["sites"]["s1"]["small"]
    assert (
        c["recall"] == 1.0 and "single_bundle" in c["flags"] and c["lo"] is None and c["hi"] is None
    )
    assert "insufficient" in c["flags"]


def test_resample_denominator_zero_is_null_not_zero():
    rows = [
        (item("s", "gA", [(0, 0, 20, 20)]), det([[0, 0, 20, 20]], [0.9])),
        (item("s2", "gB", [(0, 0, 20, 20)]), det()),
    ]
    rows += [
        (item(f"x{g}", f"gX{g}", [(0, 0, 200, 200)]), det([[0, 0, 200, 200]], [0.9]))
        for g in range(6)
    ]
    ev, final, ci = build({"s1": rows})
    c = an(ev, final, ci)["sites"]["s1"]["small"]
    assert 0 < c["n_defined"] < 1000 and c["ci_note"] == sb.CI_NOTE
    assert 0.0 <= c["lo"] <= c["hi"] <= 1.0
    assert an(ev, final, ci)["sites"]["s1"]["medium"]["n_defined"] == 0


def test_bins_sum_to_contract_and_fn_split():
    ev, final, ci = build(three_sites())
    out = an(ev, final, ci)
    assert out["status"] == "ok" and out["interpretable"]
    for s, cells in out["sites"].items():
        con = final["scores"][s]["contract"]
        assert sum(c["tp"] for c in cells.values()) == con["tp"]
        assert sum(c["n_gt"] for c in cells.values()) == con["tp"] + con["fn"]
        assert all(c["tp"] + c["fn_near"] + c["fn_missed"] == c["n_gt"] for c in cells.values())
        assert {c["n_bundles_total"] for c in cells.values()} == {4}
    assert {o["bin"] for o in out["objects"]} == {"small", "medium", "large"}
    assert all("m" in o and "a" in o for o in out["objects"])


# ---- A7: 대조 · 해시 · 덮어쓰기 ------------------------------------------------------------------


def test_contract_mismatch_is_reconciliation_failed():
    ev, final, ci = build(three_sites())
    final["scores"]["s2"]["contract"]["tp"] += 1
    out = an(ev, final, ci)
    assert out["status"] == "reconciliation_failed" and not out["interpretable"]
    assert any("s2" in e for e in out["errors"])


def test_bundle_hash_mismatch_between_runs_and_with_ci():
    ev, final, ci = build(three_sites())
    a = an(ev, final, ci)
    sites = three_sites()
    sites["s1"][0] = (item("s1_0a", "OTHER", [(10, 10, 20, 20)]), det())
    ev2, final2, ci2 = build(sites, {**PROV, "run_id": "r2", "arm": "fedavg"})
    b = an(ev2, final2, ci2)
    summ = sb.summarize_runs([a, b], "test", seeds=(0,))
    assert not summ["sample_identity"]["ok"]
    assert all(v["site_mean"]["status"] == "incomplete" for v in summ["arms"].values())
    bad = an(ev, final, ci2)  # 다른 표본의 CI
    assert bad["status"] == "reconciliation_failed"


def test_numeric_roundtrip_and_tamper():
    x = np.array([[0.1, 1 / 3, 1e-7, 1234.5678]], np.float32)
    e = json.loads(json.dumps(enc(x)))
    assert dec(e).tobytes() == x.tobytes() and dec(e).dtype == np.float32
    e["values"][1] = float(np.float32(1 / 3) + np.float32(1e-6))
    with pytest.raises(EvidenceError):
        dec(e)


def _write_inputs(work, rid, sites, prov=PROV):
    ev, final, ci = build(sites, {**prov, "run_id": rid})
    d = Path(work) / "final_eval" / rid
    write_result(final, d, "final_test.json", exclusive=True)
    write_result(ci, d, "final_test_ci_v1.json", exclusive=True)
    write_result(ev, d, "final_test_size_source_v1.json", exclusive=True)


def test_analysis_ledger_reuse_and_overwrite_refusal(tmp_path):
    _write_inputs(tmp_path, "r", three_sites())
    p1 = sb.run_analysis(tmp_path, "r", "test")
    log = sb.analysis_log_path(tmp_path)
    before = log.read_bytes()
    p2 = sb.run_analysis(tmp_path, "r", "test")
    assert p2.reused and p2.sha256 == p1.sha256 and log.read_bytes().startswith(before)
    out = json.loads(p1.path.read_bytes())
    p1.path.write_bytes(
        p1.path.read_bytes().replace(b'"ok"', b'"xx"', 1)
    )  # 다른 바이트가 이미 있으면
    with pytest.raises(FileExistsError):
        sb.run_analysis(tmp_path, "r", "test")
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["event"] for r in rows] == [
        "analysis_open",
        "analysis_inputs",
        "analysis_done",
    ] * 2 + ["analysis_open", "analysis_inputs", "analysis_failed"]
    assert "evidence_sha256" not in rows[0]  # 기존 open 행은 그대로(입력 해시는 inputs 행에)
    assert rows[1]["evidence_sha256"] and rows[1]["final_result_sha256"] and rows[1]["ci_sha256"]
    assert rows[1]["addendum_sha256"] and rows[1]["code_sha256"]
    assert rows[2]["output_sha256"] == p1.sha256
    assert out["inputs"]["ci_sha256"]
    assert not (
        tmp_path / "final_eval" / "access_log.jsonl"
    ).exists()  # test 접근 원장에 쓰지 않는다


def test_analysis_without_ci_is_not_interpretable(tmp_path):
    ev, final, _ = build(three_sites())
    d = tmp_path / "final_eval" / "r"
    write_result(final, d, "final_test.json", exclusive=True)
    write_result(ev, d, "final_test_size_source_v1.json", exclusive=True)
    out = json.loads(sb.run_analysis(tmp_path, "r", "test").path.read_bytes())
    assert out["status"] == "reconciliation_failed" and not out["interpretable"]
    assert any("CI" in e for e in out["provenance_mismatch"])


def test_summary_seeds_local_self_site_and_incomplete(tmp_path):
    outs = []
    for seed in (0, 1, 2):
        for arm, silo in (("local", "s1"), ("local", "s2"), ("local", "s3"), ("pooled", None)):
            prov = {
                **PROV,
                "run_id": f"{arm}{silo}{seed}",
                "arm": arm,
                "local_silo": silo,
                "seed": seed,
            }
            ev, final, ci = build(three_sites(), prov)
            outs.append(an(ev, final, ci))
    summ = sb.summarize_runs(outs, "test")
    assert summ["sample_identity"]["ok"]
    loc = summ["arms"]["local_self_site"]["site_mean"]
    assert loc["status"] == "complete" and set(loc["bins"]) == {"small", "medium", "large"}
    r = outs[0]["sites"]
    want = np.mean([r[s]["small"]["recall"] for s in ("s1", "s2", "s3")])
    assert loc["bins"]["small"]["mean"] == pytest.approx(want)
    part = sb.summarize_runs(outs[:-1], "test")  # 시드 2 pooled 빠짐
    assert part["arms"]["pooled"]["site_mean"]["status"] == "incomplete"


# ---- 주 지표 CI ----------------------------------------------------------------------------


def test_ci_same_input_same_bytes_and_hash_matches_evidence():
    ev1, _, ci1 = build(three_sites())
    ev2, _, ci2 = build(three_sites())
    assert pretty_json_bytes(ci1) == pretty_json_bytes(ci2) and pretty_json_bytes(
        ev1
    ) == pretty_json_bytes(ev2)
    for s in ("s1", "s2", "s3"):
        assert ci1["sites"][s]["bundle_identity"] == ev1["sites"][s]["bundle_identity"]
        bs = ci1["sites"][s]["bootstrap"]
        assert bs["n_resamples"] == 1000 and bs["seed"] == 0 and bs["n_bundles"] == 4
        assert bs["metrics"]["map50"]["n_defined"] == 1000


def test_ci_denominator_zero_metrics_are_null():
    rows = [
        (item(f"k{g}", f"g{g}", [(0, 0, 40, 40)]), det([[0, 0, 40, 40]], [0.9])) for g in range(3)
    ]
    _, _, ci = build({"s1": rows})
    m = ci["sites"]["s1"]["bootstrap"]["metrics"]["fp_per_normal_image"]
    assert m["point"] is None and m["n_defined"] == 0 and m["lo"] is None


# ---- final_eval 경로: 추가 호출 0 · 실패 격리 ------------------------------------------------------

CFG = [str(ROOT / f"configs/train/{n}.yaml") for n in ("base", "e01_v1", "e01_pooled")]
SMALL = [
    "model.imgsz=[64,64]",
    "budget.rounds=1",
    "budget.batch_size=4",
    "runtime.device=cpu",
    "runtime.num_workers=0",
    "model.init=random",
    "model.init_file_sha256=null",
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sb")
    sub = make_synthetic_subset(tmp / "s", dets=(DET_AIHUB.index(302),))
    imp = import_subset(sub["root"], tmp / "imp")
    run_training(load_config(CFG, SMALL), data_root=imp.root, work=tmp / "w", run_id="p")
    return tmp / "w", imp.root


@pytest.fixture
def work(trained, tmp_path, monkeypatch):
    """검증 규칙: test 도 동결 뒤에만 연다 — 1 실행 격자로 줄여 먼저 동결한다."""
    w = tmp_path / "w"
    shutil.copytree(trained[0], w)
    monkeypatch.setattr(fe, "E01_ARMS", (("pooled", None),))
    fe.freeze_runs(w, ["p"], w / "frozen.json", expect_n=1)
    return w, trained[1]


def test_final_test_publishes_ci_and_evidence_without_extra_calls(work, monkeypatch):
    w, data = work
    calls = {"predict": 0, "open": 0}
    real_predict, real_open = ev_mod.predict, fe.open_eval_set

    def predict(*a, **k):
        calls["predict"] += 1
        return real_predict(*a, **k)

    def open_(*a, **k):
        calls["open"] += 1
        return real_open(*a, **k)

    monkeypatch.setattr(ev_mod, "predict", predict)
    monkeypatch.setattr(fe, "open_eval_set", open_)
    out = fe.final_test(w, "p", data=data, approval=None, device="cpu", frozen=w / "frozen.json")
    assert calls == {
        "predict": 3,
        "open": 1,
    }  # 사이트 3곳 각 1회 추론 · 평가셋 1회 — 증거 · CI 가 더하지 않음
    d = w / "final_eval" / "p"
    main = json.loads(Path(out["file"]).read_text())
    assert not {"ci", "size_source"} & set(main)  # 주 결과 내용은 그대로
    done = next(r for r in ev_mod.read_access_log(fe.access_log_path(w)) if r["event"] == "done")
    assert (
        done["ci"]["file"] == "final_test_ci_v1.json"
        and done["size_source"]["file"] == "final_test_size_source_v1.json"
    )
    for name in ("final_test_ci_v1.json", "final_test_size_source_v1.json"):
        assert (d / (name + ".sha256")).exists() and (d / (name + ".complete.json")).exists()
    ev = json.loads((d / "final_test_size_source_v1.json").read_text())
    assert (
        ev["frame"] == "exif_applied_label_frame(D19)"
        and ev["provenance"]["final_result_sha256"] == out["sha256"]
    )
    assert all(s["reconciliation"]["ok"] for s in ev["sites"].values())
    res = json.loads(sb.run_analysis(w, "p", "test").path.read_bytes())
    # 합성 smoke 는 64×64 입력 — 부록 A2(640 입력 고정)는 적용하지 않는다(검증 규칙)
    assert res["status"] == "not_applicable" and not res["interpretable"], res["errors"]
    assert res["provenance_mismatch"] == [] and ev["provenance"]["input_wh"] == [64, 64]
    im = ev["sites"]["s1"]["images"][0]
    assert im["new_w"] == letterbox_params(im["W"], im["H"], 64, 64).new_w


def test_evidence_failure_is_isolated(work, monkeypatch):
    w, data = work

    def boom(*a, **k):
        raise RuntimeError("증거 실패 모의")

    monkeypatch.setattr(fe, "build_size_source", boom)
    out = fe.final_test(w, "p", data=data, approval=None, device="cpu", frozen=w / "frozen.json")
    assert Path(out["file"]).exists()
    done = next(r for r in ev_mod.read_access_log(fe.access_log_path(w)) if r["event"] == "done")
    assert "증거 실패 모의" in done["size_source_error"] and done["ci"]["file"]
    assert not (w / "final_eval" / "p" / "final_test_size_source_v1.json").exists()


# ---- 검증 규칙: 독립 검토 검토 반례(M1~M4 · m1 · m2) ----------------------------------------------------


def _pooled(rid, seed=0, sites=None, **kw):
    prov = {**PROV, "run_id": rid, "seed": seed, **kw}
    return build(sites or three_sites(), prov)


def test_m1_other_run_ci_with_same_bundles_is_rejected(tmp_path):
    """같은 묶음 · 다른 실행(B)의 유효한 CI 를 A 옆에 두면 해석 불가."""
    sites_b = three_sites()
    sites_b["s1"][0] = (sites_b["s1"][0][0], det())  # 같은 묶음, 다른 예측
    ev_a, fr_a, _ = _pooled("run_A")
    _, _, ci_b = _pooled("run_B", sites=sites_b)
    assert ci_b["sites"]["s1"]["bundle_identity"] == ev_a["sites"]["s1"]["bundle_identity"]
    d = tmp_path / "final_eval" / "run_A"
    write_result(fr_a, d, "final_test.json", exclusive=True)
    write_result(ci_b, d, "final_test_ci_v1.json", exclusive=True)
    write_result(ev_a, d, "final_test_size_source_v1.json", exclusive=True)
    out = json.loads(sb.run_analysis(tmp_path, "run_A", "test").path.read_bytes())
    assert out["status"] == "reconciliation_failed" and not out["interpretable"]
    pm = " | ".join(out["provenance_mismatch"])
    assert "ci.final_result_sha256" in pm and "ci run_id/split" in pm and "점 추정" in pm


def test_m1_provenance_fields_each_checked():
    ev, fr, ci = _pooled("r")
    assert an(ev, fr, ci)["status"] == "ok"
    assert an(ev, fr, ci, run_id="other")["status"] == "reconciliation_failed"  # 요청 run_id
    assert an(ev, fr, ci, split="holdout")["status"] == "reconciliation_failed"
    for k, v in (("seed", 1), ("arm", "fedavg"), ("model_state_sha256", "x" * 64)):
        bad = rt({**fr, k: v})
        out = sb.analyze(ev, bad, ci, final_result_sha256=fsha(bad), run_id="r", split="test")
        assert any(k in e for e in out["provenance_mismatch"]), k
    ev2 = rt(ev)
    ev2["provenance"]["data"] = {"subset_complete_sha256": "e" * 64}
    assert any("data" in e for e in an(ev2, fr, ci)["provenance_mismatch"])
    ci2 = rt(ci)
    ci2["schema"] = "other"
    assert any("스키마" in e for e in an(ev, fr, ci2)["provenance_mismatch"])
    fr2 = rt(fr)
    fr2["scorer"]["contract"]["source_sha256"] = "0" * 64
    out = sb.analyze(ev, fr2, ci, final_result_sha256=fsha(fr2), run_id="r", split="test")
    assert any("채점기" in e for e in out["provenance_mismatch"])


def test_m1_holdout_needs_frozen_sha():
    rows = three_sites()["s1"]
    sites = {"holdout": rows}
    ev, fr, ci = build(sites, {**PROV, "split": "holdout"}, frozen="f" * 64)
    assert an(ev, fr, ci)["status"] == "ok"
    ev0, fr0, ci0 = build(sites, {**PROV, "split": "holdout"}, frozen=None)
    assert any("동결" in e for e in an(ev0, fr0, ci0)["provenance_mismatch"])
    fr1 = rt(fr)
    fr1["frozen"]["sha256"] = "g" * 64
    out = sb.analyze(ev, fr1, ci, final_result_sha256=fsha(fr1), run_id="r", split="holdout")
    assert any("frozen" in e for e in out["provenance_mismatch"])


def test_m4_missing_site_is_not_ok():
    sites = three_sites()
    del sites["s3"]
    ev, fr, ci = build(sites)
    out = an(ev, fr, ci)
    assert out["status"] == "reconciliation_failed"
    assert any("사이트" in e for e in out["provenance_mismatch"])


def _outputs(seeds=(0, 1, 2), arms=(("pooled", None),), sites_fn=three_sites, mutate=None):
    outs = []
    for seed in seeds:
        for arm, silo in arms:
            rid = f"{arm}{silo or ''}-{seed}"
            ev, fr, ci = build(
                sites_fn(), {**PROV, "run_id": rid, "arm": arm, "local_silo": silo, "seed": seed}
            )
            o = an(ev, fr, ci)
            outs.append(mutate(o) if mutate else o)
    return outs


def test_m2_sample_mismatch_blocks_every_summary():
    def mutate(o):
        if o["run"]["seed"] == 1:
            o = rt(o)
            o["bundle_identity"]["s1"]["sorted_bundles_sha256"] = "z" * 64
        return o

    summ = sb.summarize_runs(_outputs(mutate=mutate), "test")
    assert summ["status"] == "sample_mismatch" and not summ["sample_identity"]["ok"]
    arm = summ["arms"]["pooled"]
    for st in [arm["site_mean"], *arm["per_site"].values()]:
        assert st["status"] == "incomplete" and st["bins"] is None and st["by_seed"] is None
    assert "runs" not in summ and set(summ["diagnostic"]) == {"pooled-0", "pooled-1", "pooled-2"}


def test_m3_duplicates_and_mixing_are_refused_and_order_free():
    outs = _outputs()
    with pytest.raises(ValueError, match="run_id 중복"):
        sb.summarize_runs([*outs, outs[0]], "test")
    clash = rt(outs[0])
    clash["run"]["run_id"] = "pooled-0b"
    with pytest.raises(ValueError, match="둘 이상"):
        sb.summarize_runs([*outs, clash], "test")
    mixed = rt(outs[1])
    mixed["run"]["experiment"] = "E02"
    with pytest.raises(ValueError, match="experiment"):
        sb.summarize_runs([outs[0], mixed, outs[2]], "test")
    a = pretty_json_bytes(sb.summarize_runs(outs, "test"))
    b = pretty_json_bytes(sb.summarize_runs(outs[::-1], "test"))
    assert a == b


def test_m3_run_summary_refuses_duplicates_in_ledger(tmp_path):
    for seed in (0, 1, 2):
        _write_inputs(tmp_path, f"p{seed}", three_sites(), {**PROV, "seed": seed})
        sb.run_analysis(tmp_path, f"p{seed}", "test")
    with pytest.raises(ValueError, match="중복"):
        sb.run_summary(tmp_path, "test", ["p0", "p1", "p2", "p0"])
    p1 = sb.run_summary(tmp_path, "test", ["p2", "p0", "p1"])
    p2 = sb.run_summary(tmp_path, "test", ["p0", "p1", "p2"])
    assert p2.reused and p1.sha256 == p2.sha256 and p1.path.name == "size_bins_summary_test_v1.json"
    assert json.loads(p1.path.read_bytes())["status"] == "complete"


def test_m4_seed_rules_preview_and_duplicates(tmp_path):
    one = _outputs(seeds=(0,))
    s = sb.summarize_runs(one, "test", seeds=(0,))
    assert s["preview"] and s["status"] == "preview"
    assert s["arms"]["pooled"]["site_mean"]["status"] == "preview"
    with pytest.raises(ValueError, match="시드 중복"):
        sb.summarize_runs(_outputs(seeds=(0, 1)), "test", seeds=(0, 0, 1))
    part = sb.summarize_runs(_outputs(seeds=(0, 1)), "test")  # 정식 (0,1,2) 에서 시드 2 누락
    assert (
        part["status"] == "incomplete"
        and part["arms"]["pooled"]["site_mean"]["status"] == "incomplete"
    )
    _write_inputs(tmp_path, "q0", three_sites())
    sb.run_analysis(tmp_path, "q0", "test")
    pub = sb.run_summary(tmp_path, "test", ["q0"], seeds=(0,))
    assert pub.path.name == "size_bins_summary_test_v1_preview.json"


def test_m4_summary_missing_site_is_incomplete():
    def two():
        s = three_sites()
        del s["s3"]
        return s

    summ = sb.summarize_runs(_outputs(sites_fn=two), "test")
    assert summ["status"] == "incomplete" and summ["site_errors"]
    assert summ["arms"]["pooled"]["site_mean"]["status"] == "incomplete"


def test_m2_input_wh_mismatch_and_not_applicable():
    ev, fr, ci = build(three_sites(), input_wh=(320, 320))
    out = an(ev, fr, ci)
    assert out["status"] == "not_applicable" and not out["interpretable"]
    ev2 = rt(ev)
    ev2["provenance"]["input_wh"] = [640, 640]  # 레터박스는 320 으로 계산됐는데 기록만 640
    ci2 = rt(ci)
    ci2["provenance"]["input_wh"] = [640, 640]
    out2 = an(ev2, fr, ci2)
    assert out2["status"] == "reconciliation_failed" and any(
        "레터박스" in e for e in out2["errors"]
    )


def test_m4_partial_local_set_is_incomplete():
    outs = _outputs(arms=(("local", "s1"), ("pooled", None)))
    summ = sb.summarize_runs(outs, "test")
    assert summ["arms"]["local_self_site"]["site_mean"]["status"] == "incomplete"
    assert summ["arms"]["pooled"]["site_mean"]["status"] == "complete"
    assert summ["status"] == "incomplete"

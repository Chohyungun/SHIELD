import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from fl.reference import reference_fedavg
from fl.simulate import simulate
from training.checkpoint import read_checkpoint, validate_result
from training.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [str(ROOT / "configs/train/base.yaml"), str(ROOT / "configs/train/smoke_synthetic.yaml")]
FED = ["arm=fedavg"]
ONE_WAY_BYTES = 10_427_104  # YOLO11n nc=8 부동소수 state(test_fl_aggregate 에서 확인)


@pytest.mark.resource_heavy
def test_fedavg_round_failure_then_resume_end_to_end(imported_subset, tmp_path, no_network):
    """T14 종단 smoke + T18 실패 라운드 · 재개 + T9 통신량 + T21 메모리 · 순차 + 참조 루프 대조.

    구현 규약 §5 T14 규칙(실측 60초 또는 RSS 3 GB 초과 → resource_heavy): 이 Mac 실측 합계 26.8초 ·
    드라이버 + Ray RSS 합 최대 3.0 GiB(≈ 3.2 GB, 공유 메모리 중복 계산)라 통합 게이트 전용으로 옮겼다.
    """
    work = tmp_path / "w"
    runs, ckpts = work / "runs/fed", work / "checkpoints/fed"
    t0 = time.perf_counter()
    first = simulate(
        CONFIGS,
        FED,
        data_root=imported_subset.root,
        work=work,
        run_id="fed",
        debug={"fail_partition": 1, "fail_round": 2},
    )
    t_first = time.perf_counter() - t0
    assert first.status == "aborted_round_failure" and first.rounds_done == 1
    fail = json.loads(first.failed_path.read_text())
    assert first.failed_path.name == "round_0002.FAILED.json"
    assert fail["phase"] == "train" and fail["round"] == 2 and "오류 응답" in fail["reasons"][0]
    assert [p.name for p in sorted(runs.glob("metrics_round_????.json"))] == [
        "metrics_round_0001.json"
    ]
    assert [p.name for p in sorted(ckpts.glob("round_*.pt"))] == ["round_0001.pt"]
    assert not (runs / "result.json").exists()

    second = simulate(CONFIGS, FED, data_root=imported_subset.root, work=work, run_id="fed")
    elapsed = time.perf_counter() - t0
    assert (
        second.status == "complete" and second.resumed_from_round == 1 and second.rounds_done == 2
    )
    result = json.loads(second.result_path.read_text())
    validate_result(result)
    assert result["arm"] == "fedavg" and result["fl"]["optimizer_reset_each_round"] is True
    assert result["budget"]["samples_processed"] == 2 * sum(
        result["budget"]["n_k"].values()
    )  # E1 · R2

    per_round = result["communication"]["per_round"]
    assert [c["round"] for c in per_round] == [1, 2]
    for c in per_round:
        assert c["down_bytes_calc"] == c["up_bytes_calc"] == 3 * ONE_WAY_BYTES
        assert c["down_serialized_bytes"] > c["down_bytes_calc"]
    assert "실측 아님" in result["communication"]["note"]

    limit = load_config(CONFIGS, FED).fl.memory_limit_gib * 2**30
    peaks = []
    for r in (1, 2):
        m = json.loads((runs / f"metrics_round_{r:04d}.json").read_text())
        peak = m["peak_memory"]["ray_rss_sum"]["rss_sum_peak_bytes"]
        peaks.append(peak)
        assert 0 < peak <= limit, f"round {r} RSS 합 {peak / 2**30:.2f} GiB > 상한"
        spans = sorted((c["train_start"], c["train_end"]) for c in m["extra"]["clients"])
        assert len(spans) == 3
        assert all(prev_end <= nxt_start for (_, prev_end), (nxt_start, _) in pairwise(spans))

    init_path = work / "checkpoints/init" / result["inputs"]["init"]["state_name"]
    spec = {
        "configs": CONFIGS,
        "overrides": FED,
        "data_root": str(imported_subset.root),
        "debug": {},
    }
    ref = reference_fedavg(spec, str(init_path), result["inputs"]["init_state_sha256"], rounds=2)
    flower = read_checkpoint(ckpts / result["selection"]["last"]["checkpoint"]["name"])[
        "model_state"
    ]
    diff = max(float(np.abs(flower[k].numpy() - v).max()) for k, v in ref.items())
    assert diff <= 1e-5, f"Flower 경로와 참조 루프의 최대 절대 차 {diff}"
    print(
        f"\n[T14/T21] 실패 run {t_first:.1f}s · 합계 {elapsed:.1f}s · RSS 합 peak "
        f"{[round(p / 2**30, 2) for p in peaks]} GiB · 참조 루프 최대 차 {diff:.3g}"
    )


@pytest.mark.resource_heavy
def test_client_waiting_75s_survives(imported_subset, tmp_path):
    """T13: 가상 노드 하트비트 — 클라이언트가 75초 멈춰도 run 이 끝까지 간다(통합 게이트 전용)."""
    out = simulate(
        CONFIGS,
        [*FED, "budget.rounds=1"],
        data_root=imported_subset.root,
        work=tmp_path / "w",
        run_id="hb",
        debug={"client_delay_s": 75},
    )
    assert out.status == "complete" and out.rounds_done == 1

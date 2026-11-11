"""Flower ServerApp — 엄격 FedAvg 라운드 진행 · 라운드 끝 기록 · 재개(구현 규약).

라운드 끝 처리(전역 모델 갱신 → 체크포인트 · 지표 · best)는 `Strategy.start` 의 evaluate_fn 훅에서 한다 —
이 훅은 학습 집계와 연합 평가 집계가 모두 끝난 뒤 불린다(round 0 호출은 건너뛴다).
RoundFailure 면 그 라운드는 집계 · 체크포인트 · 지표를 만들지 않고 `round_<r>.FAILED.json` 만 남긴다.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from fl.strategy import RoundFailure, StrictFedAvg
from training.checkpoint import COUNTERS_SCHEMA, RunRecorder, now_utc
from training.config import config_sha256, load_config
from training.data import data_inputs, n_train_images
from training.device import resolve_device
from training.hashing import pretty_json_bytes, sha256_bytes
from training.model import build_model, float_state, load_float_state
from training.run import _index_and_sets, build_result, prepare_init, progress_mark, val_marks
from training.seed import restore_rng

FAILURE_SCHEMA = "nova508.fl.round_failure/v1"
SUM_KEYS = (
    "samples_processed",
    "samples_updated",
    "optimizer_steps",
    "skipped_steps",
    "train_seconds",
)


def run_server(grid: Grid, spec: dict, outcome: dict, sampler=None) -> None:
    cfg = load_config(spec["configs"], spec["overrides"])
    data_root = Path(spec["data_root"])
    approval = Path(spec["approval"]) if spec.get("approval") else None
    kind, index, _ = _index_and_sets(cfg, data_root, approval)
    silos = cfg.data.silos
    n_k = {pid: n_train_images(index, s) for pid, s in enumerate(silos)}
    E, R = cfg.budget.local_epochs, cfg.budget.rounds

    recorder = RunRecorder(
        cfg,
        work=Path(spec["work"]),
        run_id=spec["run_id"],
        mirror=Path(spec["mirror"]) if spec.get("mirror") else None,
    )
    resume = recorder.begin(data_inputs=data_inputs(index))
    init_file = Path(spec["init_file"]) if spec.get("init_file") else None
    init_data, init_info = prepare_init(cfg, recorder, init_file)
    init_sha = sha256_bytes(init_data)
    init_path = recorder.local.dir("init") / init_info["state_name"]
    inputs = {"config_sha256": config_sha256(cfg), "init_state_sha256": init_sha}

    model = build_model(cfg.model.arch, cfg.model.nc, cfg.loss, E * R)
    model.load_state_dict(torch.load(io.BytesIO(init_data), weights_only=True), strict=True)
    clients_cum: dict[str, dict] = {}
    comm_rounds: list[dict] = []
    r0 = 0
    if resume is not None:
        if resume.payload["inputs"].get("init_state_sha256") != init_sha:
            raise ValueError("체크포인트의 init_state_sha256 이 현재 init 과 다르다")
        model.load_state_dict(resume.payload["model_state"], strict=True)
        clients_cum = resume.payload["counters"]["clients"]
        comm_rounds = list(resume.payload["counters"]["communication"])
        r0 = resume.round
        restore_rng(resume.payload["rng_state"])
    last = min(R, spec["stop_after_round"]) if spec.get("stop_after_round") else R
    outcome.update(
        status="stopped",
        rounds_done=r0,
        resumed_from_round=r0 if resume else None,
        result_path=None,
        failed_path=None,
        last_metrics=resume.history[-1] if resume else None,
    )

    template = float_state(model)
    strategy = StrictFedAvg(expected_n_k=n_k, template=template, round_offset=r0)

    def on_round_end(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        if server_round == 0:
            return None
        r = r0 + server_round
        load_float_state(model, {k: a.numpy() for k, a in arrays.items()})
        tr, ev = strategy.last_train, strategy.last_eval
        wall = time.perf_counter() - strategy.round_started
        for c in tr["clients"]:
            cum = clients_cum.setdefault(
                str(c["partition_id"]),
                {**dict.fromkeys(SUM_KEYS, 0), "counter_schema": COUNTERS_SCHEMA},
            )
            for k in SUM_KEYS:
                cum[k] += c.get(k, 0)
        comm = {
            "round": r,
            **{
                k: tr[k]
                for k in (
                    "down_bytes_calc",
                    "down_serialized_bytes",
                    "up_bytes_calc",
                    "up_serialized_bytes",
                )
            },
        }
        comm_rounds.append(comm)
        per_silo = {silos[pid]: m for pid, m in ev["per_silo"].items()}
        peak = {
            "ray_rss_sum": sampler.take_window() if sampler is not None else None,
            "clients": [
                {
                    "partition_id": c["partition_id"],
                    "host_rss_peak_bytes": c.get("host_rss_peak"),
                    "host_rss_increase_bytes": c.get("host_rss_increase"),
                    "device_allocated_peak_bytes": c.get("device_allocated_peak"),
                }
                for c in tr["clients"]
            ],
        }
        metrics = recorder.end_round(
            r,
            state_dict=model.state_dict(),
            epochs_done=r * E,
            score=ev["score"],
            val={"score": ev["score"], "per_silo": per_silo},
            counters={"clients": clients_cum, "communication": comm_rounds},
            optimizer_state=None,
            peak_memory=peak,
            inputs=inputs,
            extra={"clients": tr["clients"], "communication": comm, "round_wall_seconds": wall},
        )
        steps = sum(c.get("optimizer_steps", 0) for c in tr["clients"])
        samples = sum(c.get("samples_updated", 0) for c in tr["clients"])
        progress_mark(
            "TRAINED", spec["run_id"], r, R, epoch=r * E, steps=steps, samples=samples, wall_s=wall
        )
        progress_mark(
            "VAL", spec["run_id"], r, R, **val_marks({"score": ev["score"], "per_silo": per_silo})
        )
        outcome.update(rounds_done=r, last_metrics=metrics)
        return MetricRecord({"round": r})

    round_cfg = {"round-offset": r0, "init-path": str(init_path), "init-sha256": init_sha}
    try:
        if last > r0:
            strategy.start(
                grid=grid,
                initial_arrays=ArrayRecord({k: Array(v) for k, v in template.items()}),
                num_rounds=last - r0,
                timeout=cfg.fl.round_timeout_s,
                train_config=ConfigRecord(dict(round_cfg)),
                evaluate_config=ConfigRecord(dict(round_cfg)),
                evaluate_fn=on_round_end,
            )
    except RoundFailure as e:
        fail = {
            "schema": FAILURE_SCHEMA,
            "run_id": spec["run_id"],
            "round": e.round,
            "phase": e.phase,
            "reasons": e.reasons,
            "received": e.received,
            "status": "aborted_round_failure",
            "time_utc": now_utc(),
            "segment": recorder.all_segments()[-1],
            "note": "이 라운드의 집계 · 체크포인트 · 지표 없음. 같은 run_id 재개는 마지막 완료 라운드부터",
        }
        pub = recorder.publish("runs", f"round_{e.round:04d}.FAILED.json", pretty_json_bytes(fail))
        recorder.sync()
        outcome.update(status="aborted_round_failure", failed_path=pub.path, failure=fail)
        return
    if last < R:
        return

    totals = {k: sum(c[k] for c in clients_cum.values()) for k in SUM_KEYS}
    budget = {
        "n_k": {silos[pid]: n for pid, n in n_k.items()},
        "samples_processed": int(totals["samples_processed"]),
        "samples_updated": int(totals["samples_updated"]),
        "optimizer_steps": int(totals["optimizer_steps"]),
        "skipped_nonfinite_steps": int(totals["skipped_steps"]),
        "train_seconds": totals["train_seconds"],
        "per_client": {silos[int(pid)]: c for pid, c in clients_cum.items()},
        "round_wall_seconds": [m["extra"]["round_wall_seconds"] for m in recorder.history],
        "note_wall": "순차 시뮬레이션 시간 ≠ 병렬 배치 시간",
    }
    communication = {
        "per_round": comm_rounds,
        "total_down_bytes_calc": sum(c["down_bytes_calc"] for c in comm_rounds),
        "total_up_bytes_calc": sum(c["up_bytes_calc"] for c in comm_rounds),
        "note": "계산값 — 시뮬레이션에는 실제 네트워크가 없다(네트워크 실측 아님)",
    }
    result = build_result(
        cfg,
        run_id=spec["run_id"],
        data_source=kind,
        data_root=data_root,
        index=index,
        inputs={**inputs, "init": init_info, "code_commit": spec.get("code_commit")},
        budget=budget,
        communication=communication,
        recorder=recorder,
        device=resolve_device(cfg.runtime.device),
    )
    result["fl"] = {
        "framework": "flwr",
        "strategy": "StrictFedAvg(B1)",
        "round_timeout_s": cfg.fl.round_timeout_s,
        "clients_per_round": len(silos),
        "optimizer_reset_each_round": True,
    }
    pub = recorder.finish(result)
    outcome.update(status="complete", result_path=pub.path)


def make_server_app(spec: dict, outcome: dict, sampler=None) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        run_server(grid, spec, outcome, sampler)

    return app

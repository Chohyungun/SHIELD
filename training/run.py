"""Local · Pooled 실행(구현 규약 §3-5): Flower 없이 같은 엔진 · 같은 평가 함수.

한 라운드 = E epoch(FedAvg 1 라운드와 같은 노출). 라운드마다 val 평가 → best 갱신 → 체크포인트 · 지표 게시.
`--stop-after-round k` 는 k 라운드를 마치고 멈춘다(Colab 첫 실행 dry-run). 같은 run_id 로 다시 부르면 재개.

    python -m training.run --config configs/train/base.yaml --config <실험>.yaml \
        --data <가져온 서브셋> --work <작업 폴더> [--mirror <Drive 작업 폴더>] --run-id <id>
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from training.checkpoint import COUNTERS_SCHEMA, RESULT_SCHEMA, SCORE_METRIC, RunRecorder
from training.config import TrainConfig, config_sha256, load_config
from training.data import (
    SubsetIndex,
    check_normal_fraction,
    data_inputs,
    load_index,
    n_train_images,
    select,
)
from training.device import PeakMemory, resolve_device
from training.e02_augment import local_cache_dir, train_loader_factory
from training.e02_subset import require_training_subset
from training.engine import Counters, build_optimizer, train_epochs
from training.evaluate import evaluate_items, scorer_info
from training.hashing import sha256_bytes
from training.model import (
    build_model,
    init_state_bytes,
    runtime_info,
    state_bytes,
    transfer_backbone,
)
from training.paths import check_data_source
from training.scoring import EVAL_CONTRACT
from training.seed import configure_determinism, restore_rng

EvaluateRound = Callable[[torch.nn.Module, int], dict]


@dataclass
class RunOutcome:
    status: str  # complete | stopped
    rounds_done: int
    resumed_from_round: int | None
    final_model_state_sha256: str
    result_path: Path | None
    last_metrics: dict | None


def mean_score(per_silo: dict[str, dict]) -> float | None:
    vals = [m["map50_95"] for m in per_silo.values() if m.get("map50_95") is not None]
    return sum(vals) / len(vals) if vals else None


def progress_mark(kind: str, run_id: str, r: int, R: int, **kv) -> None:
    """로그 감시용 한 줄(TRAINED · VAL) — nohup 로그를 grep 으로 본다. 기록의 정본은 라운드 지표 파일."""
    fields = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items())
    print(f"{kind} run={run_id} round={r}/{R} {fields}", flush=True)


def val_marks(val: dict) -> dict:
    out = {"score": val["score"] if val["score"] is not None else "na"}
    for silo, m in val["per_silo"].items():
        out[f"{silo}_map50"] = m["map50"] if m.get("map50") is not None else "na"
    return out


def default_evaluator(
    cfg: TrainConfig, root: Path, val_sets: dict, device: torch.device
) -> EvaluateRound:
    """사일로 val 각각 → mAP50:95 비가중 평균(§3-4)."""

    def evaluate_round(model, r):
        per = {}
        for silo, items in val_sets.items():
            per[silo], _ = evaluate_items(
                model,
                items,
                root=root,
                imgsz=cfg.model.imgsz,
                eval_cfg=cfg.eval,
                device=device,
                batch_size=cfg.budget.batch_size,
                nc=cfg.model.nc,
            )
        return {"score": mean_score(per), "per_silo": per}

    return evaluate_round


def build_result(
    cfg: TrainConfig,
    *,
    run_id: str,
    data_source: str,
    data_root: Path,
    index: SubsetIndex,
    inputs: dict,
    budget: dict,
    communication: dict,
    recorder: RunRecorder,
    device: torch.device,
) -> dict:
    """result.json(`nova508.train.result/v1`) — Local · Pooled · FedAvg 공통 틀."""
    last = recorder.history[-1]
    E, R, B = cfg.budget.local_epochs, cfg.budget.rounds, cfg.budget.batch_size
    report = cfg.eval.report_checkpoint
    reported = (
        last["best"]
        if report == "best"
        else {
            "round": last["round"],
            "score": last["score"],
            "model_state_sha256": last["model_state_sha256"],
            "checkpoint": last["checkpoint"],
        }
    )
    return {
        "schema": RESULT_SCHEMA,
        "run_id": run_id,
        "experiment": cfg.experiment,
        "arm": cfg.arm,
        "local_silo": cfg.local_silo,
        "arch": cfg.model.arch,
        "seed": cfg.seed,
        "status": "complete",
        "data_source": data_source,
        "inputs": {
            **inputs,
            **recorder.data_inputs,
        },
        "budget": {
            "local_epochs": E,
            "rounds": R,
            "batch_size": B,
            "batch": {
                "configured": B,
                "effective": B,
                "grad_accumulation": 1,
                "drop_last": False,
                "note": "마지막 부분 배치도 1 갱신 — 갱신 수는 optimizer_steps",
            },
            **budget,
            "counter_schema": COUNTERS_SCHEMA,
            "peak_memory_by_round": [m["peak_memory"] for m in recorder.history],
            "note": "E×R 은 데이터 노출 규칙이지 계산량 동등성이 아니다",
        },
        "communication": communication,
        "selection": {
            "report": report,
            "reported": reported,
            "rule": f"max {SCORE_METRIC}, 동률 → 이른 라운드, 조기 종료 없음"
            if report == "best"
            else "마지막 라운드(val 선택 없음, 조기 종료 없음) — best 는 참고 기록",
            "best": last["best"],
            "last": {
                "round": last["round"],
                "score": last["score"],
                "model_state_sha256": last["model_state_sha256"],
                "checkpoint": last["checkpoint"],
            },
        },
        "evaluation": {
            "val_per_round": [
                {"round": m["round"], "score": m["score"], "per_silo": m["val"].get("per_silo", {})}
                for m in recorder.history
            ],
            "final_test": None,
        },
        "scorer": scorer_info(cfg.eval),
        "eval_contract": EVAL_CONTRACT,
        "runtime": {**runtime_info(), "device": str(device)},
        "segments": recorder.all_segments(),
        "sync_failures": recorder.sync_failures,
    }


def prepare_init(
    cfg: TrainConfig, recorder: RunRecorder, init_file: Path | None
) -> tuple[bytes, dict]:
    """비교군 공통 초기 state 를 만들어 checkpoints/init/ 에 게시(같은 시드 → 같은 바이트 → 재사용)."""
    m = cfg.model
    base = f"{m.arch}_nc{m.nc}_seed{cfg.seed}"
    if m.init == "random":
        data, info, name = (
            init_state_bytes(m.arch, m.nc, cfg.seed),
            {"mode": "random"},
            f"{base}.pt",
        )
    else:
        if init_file is None:
            raise ValueError("model.init=file 은 --init-file(승인 파일) 경로가 필요하다")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            model = build_model(m.arch, m.nc, cfg.loss, total_epochs=1)
        info = {"mode": "file", **transfer_backbone(model, init_file, m.init_file_sha256)}
        data, name = state_bytes(model.state_dict()), f"{base}_pre{m.init_file_sha256[:12]}.pt"
    pub = recorder.publish("init", name, data, exclusive=True)
    return data, {**info, "state_name": pub.path.name}


def _index_and_sets(cfg: TrainConfig, data_root: Path, approval: Path | None):
    kind = check_data_source(data_root, approval)
    require_training_subset(data_root, cfg, kind)
    if kind != "synthetic" and cfg.model.arch == "yolo26n" and not cfg.model.export_shape_confirmed:
        raise ValueError(
            "yolo26n 은 export 출력 꼴 확정(C 와의 export smoke) 전에는 실데이터 학습 금지 — "
            "게이트 Important 3(model.export_shape_confirmed)"
        )
    index: SubsetIndex = load_index(
        data_root, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude
    )
    if index.class_map.nc != cfg.model.nc:
        raise ValueError(f"클래스 매핑 nc {index.class_map.nc} ≠ model.nc {cfg.model.nc}")
    for silo in cfg.train_silos:
        check_normal_fraction(select(index, "train", (silo,)), cfg.data.max_normal_fraction)
    val_sets = {silo: select(index, "val", (silo,)) for silo in cfg.train_silos}
    return kind, index, val_sets


def run_training(
    cfg: TrainConfig,
    *,
    data_root: Path,
    work: Path,
    run_id: str,
    mirror: Path | None = None,
    approval: Path | None = None,
    stop_after_round: int | None = None,
    code_commit: str | None = None,
    init_file: Path | None = None,
    evaluate_round: EvaluateRound | None = None,
    num_workers: int | None = None,
    cache_images: bool = False,
) -> RunOutcome:
    """num_workers: 설정을 바꾸지 않는 운영용 덮어쓰기(재개 때 로더 worker 수만 바꾼다). worker 수는 표본 순서 ·
    증강 난수에 영향이 없다(표본 키 시드) — 그래서 설정 해시에 넣지 않고 라운드 지표 extra 에 실제 값을 남긴다."""
    if cfg.arm == "fedavg":
        raise ValueError("arm=fedavg 는 fl.simulate 로 돈다")
    data_root = Path(data_root)
    cache = local_cache_dir(work, cache_images)
    if cache is not None and cfg.e02_augment is None:
        raise ValueError("--cache-images requires E02 augmentation")
    kind, index, val_sets = _index_and_sets(cfg, data_root, approval)
    E, R = cfg.budget.local_epochs, cfg.budget.rounds
    total_epochs = E * R
    workers = cfg.runtime.num_workers if num_workers is None else num_workers
    if workers < 0:
        raise ValueError("num_workers 는 0 이상")
    device = resolve_device(cfg.runtime.device)
    prev_det = configure_determinism(cfg.runtime.deterministic)
    try:
        recorder = RunRecorder(cfg, work=work, run_id=run_id, mirror=mirror)
        resume = recorder.begin(data_inputs=data_inputs(index))
        init_data, init_info = prepare_init(cfg, recorder, init_file)
        inputs = {"config_sha256": config_sha256(cfg), "init_state_sha256": sha256_bytes(init_data)}

        model = build_model(cfg.model.arch, cfg.model.nc, cfg.loss, total_epochs)
        counters, timers = Counters(), {"eval_seconds": 0.0}
        if resume is None:
            state, start = torch.load(io.BytesIO(init_data), weights_only=True), 1
        else:
            if resume.payload["inputs"].get("init_state_sha256") != inputs["init_state_sha256"]:
                raise ValueError("체크포인트의 init_state_sha256 이 현재 init 과 다르다")
            state, start = resume.payload["model_state"], resume.round + 1
            counters = Counters(**resume.payload["counters"]["engine"])
            timers = dict(resume.payload["counters"]["timers"])
        model.load_state_dict(state, strict=True)
        model.to(device)
        optimizer = build_optimizer(model, cfg.optim)
        if resume is not None:
            optimizer.load_state_dict(resume.payload["optimizer_state"])
            restore_rng(resume.payload["rng_state"])

        items = select(index, "train", cfg.train_silos)
        stream = cfg.local_silo if cfg.arm == "local" else "pooled"
        epoch_loader = train_loader_factory(cfg, data_root, items, stream, workers, cache)

        evaluate_round = evaluate_round or default_evaluator(cfg, data_root, val_sets, device)
        last = min(R, stop_after_round) if stop_after_round else R
        metrics = resume.history[-1] if resume else None
        for r in range(start, last + 1):
            memory = PeakMemory(device)  # 라운드 창(증가분 · CUDA peak 를 라운드마다 다시 잰다)
            t_round = time.perf_counter()
            steps0, samples0 = counters.optimizer_steps, counters.samples_updated
            epoch_times = {}

            def record_epoch(epoch, seconds, *, times=epoch_times, round_number=r):
                times[str(epoch)] = seconds
                progress_mark("EPOCH", run_id, round_number, R, epoch=epoch, train_seconds=seconds)

            train_epochs(
                model,
                loader_for_epoch=lambda e: epoch_loader(epoch=e),
                epochs=range((r - 1) * E, r * E),
                optimizer=optimizer,
                optim_cfg=cfg.optim,
                total_epochs=total_epochs,
                device=device,
                counters=counters,
                memory=memory,
                nan_patience=cfg.runtime.nan_patience,
                on_epoch=record_epoch if cfg.experiment == "E02" else None,
            )
            progress_mark(
                "TRAINED",
                run_id,
                r,
                R,
                epoch=r * E,
                steps=counters.optimizer_steps - steps0,
                samples=counters.samples_updated - samples0,
                wall_s=time.perf_counter() - t_round,
            )
            t0 = time.perf_counter()
            val = evaluate_round(model, r)
            timers["eval_seconds"] += time.perf_counter() - t0
            progress_mark("VAL", run_id, r, R, **val_marks(val), eval_s=time.perf_counter() - t0)
            metrics = recorder.end_round(
                r,
                state_dict=model.state_dict(),
                epochs_done=r * E,
                score=val["score"],
                val=val,
                counters={"engine": asdict(counters), "timers": dict(timers)},
                optimizer_state=optimizer.state_dict(),
                peak_memory=memory.as_dict(),
                inputs=inputs,
                extra={
                    "round_wall_seconds": time.perf_counter() - t_round,
                    "round_optimizer_steps": counters.optimizer_steps - steps0,
                    "round_samples_updated": counters.samples_updated - samples0,
                    "num_workers": workers,
                    **({"epoch_train_seconds": epoch_times} if epoch_times else {}),
                },
            )

        final_sha = metrics["model_state_sha256"] if metrics else ""
        if last < R:
            return RunOutcome(
                "stopped", last, resume.round if resume else None, final_sha, None, metrics
            )

        n_k = {s: n_train_images(index, s) for s in cfg.train_silos}
        if cfg.arm == "local":
            communication = {"model_bytes": 0, "note": "Local 은 모델 통신 없음"}
        else:
            communication = {
                "raw_image_bytes_reference": sum(
                    (data_root / it.rel_path).stat().st_size for it in items
                ),
                "note": "Pooled 기준선이 원본을 모은다고 볼 때의 참고값(train 이미지 파일 크기 합) — "
                "FL 이 항상 바이트가 적다는 뜻이 아니다",
            }
        budget = {
            "n_k": n_k,
            "samples_processed": counters.samples_processed,
            "samples_updated": counters.samples_updated,
            "optimizer_steps": counters.optimizer_steps,
            "skipped_nonfinite_steps": counters.skipped_nonfinite_steps,
            "train_seconds": counters.train_seconds,
            "eval_seconds": timers["eval_seconds"],
            "round_wall_seconds": [m["extra"].get("round_wall_seconds") for m in recorder.history],
            "round_optimizer_steps": [
                m["extra"].get("round_optimizer_steps") for m in recorder.history
            ],
            "note_wall": "라운드 벽시계 = 학습 + val 평가 + 기록(라운드마다 반복 측정)",
        }
        result = build_result(
            cfg,
            run_id=run_id,
            data_source=kind,
            data_root=data_root,
            index=index,
            inputs={**inputs, "init": init_info, "code_commit": code_commit},
            budget=budget,
            communication=communication,
            recorder=recorder,
            device=device,
        )
        pub = recorder.finish(result)
        return RunOutcome(
            "complete", R, resume.round if resume else None, final_sha, pub.path, metrics
        )
    finally:
        configure_determinism(prev_det)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Local · Pooled 학습")
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--set", action="append", default=[], help="점 표기 덮어쓰기 key=value")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--mirror", type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stop-after-round", type=int)
    ap.add_argument("--code-commit")
    ap.add_argument("--init-file", type=Path)
    ap.add_argument("--cache-images", action="store_true")
    ap.add_argument(
        "--num-workers", type=int, help="로더 worker 수 운영 덮어쓰기(설정 해시 불변, 재개 가능)"
    )
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    out = run_training(
        cfg,
        data_root=a.data,
        work=a.work,
        run_id=a.run_id,
        mirror=a.mirror,
        approval=a.approval,
        stop_after_round=a.stop_after_round,
        code_commit=a.code_commit,
        init_file=a.init_file,
        num_workers=a.num_workers,
        cache_images=a.cache_images,
    )
    print(
        json.dumps(
            {
                "status": out.status,
                "rounds_done": out.rounds_done,
                "final_model_state_sha256": out.final_model_state_sha256,
                "result": str(out.result_path) if out.result_path else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

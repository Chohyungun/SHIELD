"""현재 프로세스에서 `flwr.simulation.run_simulation`을 호출한다.

순차 실행: 클라이언트 자원 요구를 Ray 에 준 자원 전량(CPU 전부, CUDA 면 GPU 1)으로 잡아 동시에 1 클라이언트만 돈다.
드라이버 + 하위 프로세스(Ray) RSS 합을 표본으로 재서 라운드마다 최댓값을 지표에 남긴다.

    python -m fl.simulate --config configs/train/base.yaml --config <실험>.yaml --set arm=fedavg \
        --data <가져온 서브셋> --work <작업 폴더> [--mirror <추가 결과 폴더>] --run-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch
from flwr.simulation import run_simulation

from fl.client_app import make_client_app
from fl.server_app import make_server_app
from training.config import load_config
from training.e02_augment import local_cache_dir


class RssSampler:
    """드라이버 + 모든 자식 프로세스 RSS 합. 공유 메모리(Ray object store 등)를 중복 계산하므로 보수적(큰 쪽)이다."""

    METHOD = "psutil RSS 합(드라이버 + 자식 재귀), 공유 메모리 중복 계산 — 상한 쪽 추정"

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.peak = self.window_peak = self.samples = 0
        self.window_start = self.rss_sum()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def rss_sum() -> int:
        me = psutil.Process()
        total = 0
        for p in (me, *me.children(recursive=True)):
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self.rss_sum()
            with self._lock:
                self.peak, self.window_peak = max(self.peak, v), max(self.window_peak, v)
                self.samples += 1
            self._stop.wait(self.interval_s)

    def start(self) -> RssSampler:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def take_window(self) -> dict:
        with self._lock:
            w = {
                "rss_sum_peak_bytes": self.window_peak,
                "rss_sum_window_start_bytes": self.window_start,
                "rss_sum_increase_bytes": max(self.window_peak - self.window_start, 0),
                "interval_s": self.interval_s,
                "method": self.METHOD,
            }
            self.window_peak = 0
            self.window_start = self.rss_sum()  # 다음 라운드 창의 기준
        return w

    def summary(self) -> dict:
        return {
            "rss_sum_peak_bytes": self.peak,
            "samples": self.samples,
            "interval_s": self.interval_s,
            "method": self.METHOD,
        }


@dataclass
class SimOutcome:
    status: str  # complete | stopped | aborted_round_failure
    rounds_done: int
    resumed_from_round: int | None
    final_model_state_sha256: str
    result_path: Path | None
    failed_path: Path | None
    last_metrics: dict | None
    memory: dict


def backend_config(cfg) -> dict:
    use_cuda = cfg.runtime.device in ("cuda", "auto") and torch.cuda.is_available()
    ncpu = os.cpu_count() or 1
    resources = (
        {"num_cpus": 1, "num_gpus": 1.0} if use_cuda else {"num_cpus": ncpu, "num_gpus": 0.0}
    )
    return {
        "client_resources": resources,
        "init_args": {
            "num_cpus": ncpu,
            "num_gpus": 1 if use_cuda else 0,
            "object_store_memory": cfg.fl.ray_object_store_mb * 2**20,
            "include_dashboard": False,
        },
    }


def simulate(
    configs: list[str],
    overrides: list[str],
    *,
    data_root: Path,
    work: Path,
    run_id: str,
    mirror: Path | None = None,
    approval: Path | None = None,
    stop_after_round: int | None = None,
    init_file: Path | None = None,
    code_commit: str | None = None,
    debug: dict | None = None,
    cache_images: bool = False,
) -> SimOutcome:
    cfg = load_config(configs, overrides)
    if cfg.arm != "fedavg":
        raise ValueError("fl.simulate 는 arm=fedavg 만 돈다")
    cache = local_cache_dir(work, cache_images)
    if cache is not None and cfg.e02_augment is None:
        raise ValueError("--cache-images requires E02 augmentation")
    spec = {
        "configs": [str(c) for c in configs],
        "overrides": list(overrides),
        "data_root": str(data_root),
        "approval": str(approval) if approval else None,
        "work": str(work),
        "run_id": run_id,
        "mirror": str(mirror) if mirror else None,
        "stop_after_round": stop_after_round,
        "init_file": str(init_file) if init_file else None,
        "code_commit": code_commit,
        "debug": debug or {},
        "image_cache": str(cache) if cache else None,
    }
    outcome: dict = {}
    sampler = RssSampler().start()
    try:
        run_simulation(
            server_app=make_server_app(spec, outcome, sampler),
            client_app=make_client_app(spec),
            num_supernodes=len(cfg.data.silos),
            backend_config=backend_config(cfg),
        )
    finally:
        sampler.stop()
    last = outcome.get("last_metrics")
    return SimOutcome(
        outcome["status"],
        outcome["rounds_done"],
        outcome["resumed_from_round"],
        last["model_state_sha256"] if last else "",
        outcome.get("result_path"),
        outcome.get("failed_path"),
        last,
        sampler.summary(),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="FedAvg 시뮬레이션")
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--mirror", type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stop-after-round", type=int)
    ap.add_argument("--init-file", type=Path)
    ap.add_argument("--code-commit")
    ap.add_argument("--cache-images", action="store_true")
    a = ap.parse_args(argv)
    out = simulate(
        a.config,
        a.set,
        data_root=a.data,
        work=a.work,
        run_id=a.run_id,
        mirror=a.mirror,
        approval=a.approval,
        stop_after_round=a.stop_after_round,
        init_file=a.init_file,
        code_commit=a.code_commit,
        cache_images=a.cache_images,
    )
    print(
        json.dumps(
            {
                "status": out.status,
                "rounds_done": out.rounds_done,
                "final_model_state_sha256": out.final_model_state_sha256,
                "result": str(out.result_path) if out.result_path else None,
                "failed": str(out.failed_path) if out.failed_path else None,
                "memory": out.memory,
            },
            ensure_ascii=False,
        )
    )
    if out.status == "aborted_round_failure":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

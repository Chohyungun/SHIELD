"""엄격 FedAvg 전략(구현 규약, 조건 B1).

Flower `FedAvg.aggregate_train` 은 오류 응답을 걸러낸 나머지로 집계하고, `Strategy.start` 는 집계가 None 이어도
이전 가중치로 다음 라운드를 돈다. 여기서는 응답 집합이 기대와 정확히 같지 않으면 `RoundFailure` 를 낸다:
오류 응답 · partition-id 누락 · 중복 · 초과 · n_k 불일치 · 배열 키 · 모양 · dtype 불일치 · 비유한 값.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from fl.aggregate import fedavg, is_integer_at_least, nbytes_calc, serialized_nbytes
from training.checkpoint import COUNTERS_SCHEMA

CLIENT_SUM_KEYS = (
    "samples-processed",
    "samples-updated",
    "optimizer-steps",
    "skipped-steps",
    "train-seconds",
)
TRAIN_METRIC_FIELDS = {
    "samples-processed": "samples_processed",
    "samples-updated": "samples_updated",
    "optimizer-steps": "optimizer_steps",
    "skipped-steps": "skipped_steps",
    "train-seconds": "train_seconds",
    "train-start": "train_start",
    "train-end": "train_end",
    "host-rss-peak": "host_rss_peak",
    "host-rss-increase": "host_rss_increase",
    "device-allocated-peak": "device_allocated_peak",
}
PARTITION_METRIC_FIELDS = {"partition-id", "num-examples"}


class RoundFailure(RuntimeError):
    def __init__(
        self, round_: int, phase: str, reasons: list[str], received: list[dict] | None = None
    ):
        super().__init__(f"round {round_} {phase} 실패: {'; '.join(reasons)}")
        self.round, self.phase, self.reasons = round_, phase, reasons
        self.received = received or []


class StrictFedAvg(FedAvg):
    def __init__(
        self,
        *,
        expected_n_k: Mapping[int, int],
        template: Mapping[str, np.ndarray],
        round_offset: int = 0,
    ):
        if not expected_n_k or any(
            not is_integer_at_least(partition, 0) or not is_integer_at_least(count, 1)
            for partition, count in expected_n_k.items()
        ):
            raise ValueError("기대 partition-id 는 음이 아닌 정수, n_k 는 양의 정수여야 한다")
        k = len(expected_n_k)
        super().__init__(
            fraction_train=1.0,
            fraction_evaluate=1.0,
            min_train_nodes=k,
            min_evaluate_nodes=k,
            min_available_nodes=k,
        )
        self.expected_n_k = dict(expected_n_k)
        self.template = {name: (v.shape, v.dtype) for name, v in template.items()}
        self.round_offset = round_offset
        self.last_train: dict | None = None
        self.last_eval: dict | None = None
        self.last_down: dict | None = None
        self.round_started: float | None = None

    def global_round(self, server_round: int) -> int:
        return self.round_offset + server_round

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        self.round_started = time.perf_counter()
        self.last_train = self.last_eval = None
        msgs = list(super().configure_train(server_round, arrays, config, grid))
        per = sum(a.numpy().nbytes for a in arrays.values())
        self.last_down = {
            "down_bytes_calc": per * len(msgs),
            "down_serialized_bytes": serialized_nbytes(arrays) * len(msgs),
            "n_messages": len(msgs),
        }
        return msgs

    def _partitioned(
        self, server_round: int, replies: Iterable[Message], phase: str
    ) -> dict[int, Message]:
        replies = list(replies)
        reasons, by_pid, received = [], {}, []
        errors = [m for m in replies if m.has_error()]
        if errors:
            reasons.append(f"오류 응답 {len(errors)}개: {[m.error.reason[:200] for m in errors]}")
        for m in replies:
            if m.has_error():
                continue
            if len(m.content.metric_records) != 1:
                reasons.append(f"{phase} MetricRecord 수는 1이어야 한다")
                continue
            metrics = next(iter(m.content.metric_records.values()), None)
            if metrics is None or "partition-id" not in metrics:
                reasons.append("partition-id 없는 응답")
                continue
            allowed = PARTITION_METRIC_FIELDS | (
                set(TRAIN_METRIC_FIELDS) if phase == "train" else set()
            )
            unknown = set(metrics) - allowed
            if unknown:
                reasons.append(f"허용하지 않는 {phase} metric 키: {sorted(unknown)}")
                continue
            partition = metrics["partition-id"]
            if not is_integer_at_least(partition, 0):
                reasons.append(f"partition-id 는 음이 아닌 정수여야 한다: {partition!r}")
                continue
            pid = int(partition)
            received.append({k: v for k, v in metrics.items() if not isinstance(v, list)})
            if pid in by_pid:
                reasons.append(f"partition {pid} 중복 응답")
            by_pid[pid] = m
        expected = set(self.expected_n_k)
        if missing := expected - set(by_pid):
            reasons.append(f"partition 누락: {sorted(missing)}")
        if extra := set(by_pid) - expected:
            reasons.append(f"기대하지 않은 partition: {sorted(extra)}")
        if reasons:
            raise RoundFailure(self.global_round(server_round), phase, reasons, received)
        return by_pid

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        by_pid = self._partitioned(server_round, replies, "train")
        reasons, states, clients = [], [], []
        for pid in sorted(by_pid):
            content = by_pid[pid].content
            metrics = next(iter(content.metric_records.values()))
            count = metrics.get("num-examples")
            if not is_integer_at_least(count, 1):
                reasons.append(f"partition {pid} num-examples 는 양의 정수여야 한다: {count!r}")
                continue
            n = int(count)
            if n != self.expected_n_k[pid]:
                reasons.append(f"partition {pid} n_k {n} ≠ manifest {self.expected_n_k[pid]}")
            details = next(iter(content.config_records.values()), {})
            if details.get("counter-schema") != COUNTERS_SCHEMA:
                reasons.append(f"partition {pid} 계수 정의 판본이 다르다")
            if not is_integer_at_least(metrics.get("samples-updated"), 0):
                reasons.append(f"partition {pid} samples-updated 는 음이 아닌 정수여야 한다")
            if len(content.array_records) != 1:
                reasons.append(f"partition {pid} ArrayRecord 수 {len(content.array_records)}")
                continue
            record = next(iter(content.array_records.values()))
            if list(record.keys()) != list(self.template):
                reasons.append(f"partition {pid} 배열 키가 전역 모델과 다르다")
                continue
            st = {}
            for name, arr in record.items():
                a = arr.numpy()
                shape, dtype = self.template[name]
                if a.shape != shape or a.dtype != dtype:
                    reasons.append(f"partition {pid} {name} shape/dtype {a.shape}/{a.dtype}")
                elif not np.isfinite(a).all():
                    reasons.append(f"partition {pid} {name} 비유한 값")
                st[name] = a
            states.append(st)
            clients.append(
                {
                    "partition_id": pid,
                    "n_k": n,
                    "counter_schema": details.get("counter-schema"),
                    "up_bytes_calc": nbytes_calc(st),
                    "up_serialized_bytes": serialized_nbytes(record),
                    **{
                        target: metrics[source]
                        for source, target in TRAIN_METRIC_FIELDS.items()
                        if source in metrics and not isinstance(metrics[source], list)
                    },
                }
            )
        if reasons:
            raise RoundFailure(
                self.global_round(server_round),
                "train",
                reasons,
                [{"partition_id": c["partition_id"]} for c in clients],
            )
        agg = fedavg(states, [c["n_k"] for c in clients])
        self.last_train = {
            "round": self.global_round(server_round),
            "clients": clients,
            "up_bytes_calc": sum(c["up_bytes_calc"] for c in clients),
            "up_serialized_bytes": sum(c["up_serialized_bytes"] for c in clients),
            **(self.last_down or {}),
        }
        sums = {
            key: float(sum(client.get(TRAIN_METRIC_FIELDS[key], 0) for client in clients))
            for key in CLIENT_SUM_KEYS
        }
        return ArrayRecord({k: Array(v) for k, v in agg.items()}), MetricRecord(sums)

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]) -> MetricRecord:
        by_pid = self._partitioned(server_round, replies, "evaluate")
        per = {}
        for pid in sorted(by_pid):
            details = next(iter(by_pid[pid].content.config_records.values()))
            per[pid] = json.loads(details["metrics-json"])
        vals = [m["map50_95"] for m in per.values() if m.get("map50_95") is not None]
        score = sum(vals) / len(vals) if vals else None
        self.last_eval = {"round": self.global_round(server_round), "score": score, "per_silo": per}
        return MetricRecord({"score": -1.0 if score is None else score})

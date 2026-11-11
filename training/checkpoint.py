"""라운드 끝 기록 · 재개 판정(구현 규약, 조건 B3 · B4).

`RunRecorder` 가 Local · Pooled(training/run.py) 와 FedAvg 서버(fl/server_app.py) 에 공통이다.
- 라운드 r 은 체크포인트 → 라운드 지표 파일 순으로 게시한다. 지표 파일이 가리키는 체크포인트(sha256)
  까지 완료돼야 그 라운드가 완료다 — 그 사이에 끊기면 r−1 부터 다시 돈다.
- 체크포인트 안의 best 는 자기 파일 해시를 담을 수 없으므로 model_state_sha256 으로 식별하고,
  파일 이름 · sha256 은 라운드 지표 파일의 best 에 담는다.
- 재개 원천은 미러(Drive 작업 폴더)에 run 폴더가 있으면 미러, 없으면 로컬.
- 보존 규칙(io.checkpoint_keep_every > 0)이면 지나간 라운드 체크포인트를 지운다. 지우는 것은 이 실행의
  라운드 지표가 가리키는 이름 · sha256 과 같은 파일과 그 sidecar 뿐이다. 재개는 지표 파일로 이력을 잇고,
  체크포인트가 남아 있는 가장 늦은 라운드부터 다시 돈다.
"""

from __future__ import annotations

import io
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from training.config import TrainConfig, config_sha256
from training.hashing import pretty_json_bytes, sha256_bytes
from training.model import state_bytes
from training.seed import capture_rng
from training.store import (
    COMPLETE_SUFFIX,
    SHA_SUFFIX,
    Published,
    find_by_sha,
    find_complete,
    publish_bytes,
    publish_file,
)

CKPT_SCHEMA = "nova508.train.checkpoint/v1"
SIDECARS = (SHA_SUFFIX, COMPLETE_SUFFIX)
COUNTERS_SCHEMA = "nova508.train.counters/v2"
METRICS_SCHEMA = "nova508.train.round_metrics/v1"
RESULT_SCHEMA = "nova508.train.result/v1"
SCORE_METRIC = "val_map50_95_mean"
CONFIG_NAME = "config.json"
RESULT_NAME = "result.json"
RESULT_REQUIRED = (
    "schema",
    "run_id",
    "experiment",
    "arm",
    "arch",
    "seed",
    "status",
    "data_source",
    "inputs",
    "budget",
    "communication",
    "selection",
    "evaluation",
    "scorer",
    "runtime",
    "segments",
    "sync_failures",
)


class RunAlreadyComplete(RuntimeError):
    pass


class ResumeRefused(RuntimeError):
    pass


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def round_ckpt_name(r: int) -> str:
    return f"round_{r:04d}.pt"


def round_metrics_name(r: int) -> str:
    return f"metrics_round_{r:04d}.json"


def checkpoint_bytes(payload: dict) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def read_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def model_state_sha256(state_dict) -> str:
    return sha256_bytes(state_bytes(state_dict))


@dataclass(frozen=True)
class Best:
    metric: str
    score: float
    round: int
    epochs_done: int
    model_state_sha256: str
    tie_break: str = "earliest"

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Best | None:
        if d is None:
            return None
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def better(best: Best | None, cand: Best) -> Best | None:
    """엄격히 클 때만 갱신(동률 → 이른 라운드 유지). score None 은 후보가 되지 못한다."""
    if cand.score is None:
        return best
    if best is None or cand.score > best.score:
        return cand
    return best


def validate_result(obj: dict) -> None:
    missing = [k for k in RESULT_REQUIRED if k not in obj]
    if missing:
        raise ValueError(f"result 필수 키 누락: {missing}")
    if obj["schema"] != RESULT_SCHEMA:
        raise ValueError(f"result 스키마가 다르다: {obj['schema']}")
    if obj["status"] not in ("complete", "aborted_safety", "aborted_budget"):
        raise ValueError(f"모르는 status: {obj['status']}")


@dataclass(frozen=True)
class RunDirs:
    root: Path
    run_id: str

    def dir(self, kind: str) -> Path:
        base = Path(self.root)
        return {
            "runs": base / "runs" / self.run_id,
            "ckpts": base / "checkpoints" / self.run_id,
            "init": base / "checkpoints" / "init",
        }[kind]


@dataclass
class ResumeState:
    round: int
    payload: dict
    best: Best | None
    history: list[dict]
    source: str
    checkpoint_name: str


class RunRecorder:
    def __init__(self, cfg: TrainConfig, *, work: Path, run_id: str, mirror: Path | None = None):
        self.cfg = cfg
        self.cfg_sha = config_sha256(cfg)
        self.run_id = run_id
        self.local = RunDirs(Path(work), run_id)
        self.mirror = RunDirs(Path(mirror), run_id) if mirror is not None else None
        self.publish_kw = {"retries": cfg.io.publish_retries, "backoff_s": cfg.io.publish_backoff_s}
        self.pending: list[tuple[str, Path, str, bool]] = []
        self.sync_failures: list[dict] = []
        self.best: Best | None = None
        self.history: list[dict] = []
        self.segments: list[dict] = []
        self.segment: dict = {}
        self.data_inputs: dict = {}

    # ---- 게시 · 미러 동기화 -------------------------------------------------
    def publish(self, kind: str, name: str, data: bytes, *, exclusive: bool = False) -> Published:
        pub = publish_bytes(
            data, self.local.dir(kind), name, exclusive=exclusive, **self.publish_kw
        )
        if self.mirror is not None:
            self.pending.append((kind, pub.path, name, exclusive))
        return pub

    def sync(self) -> None:
        """미러로 복사. 실패는 기록하고 다음 라운드에 다시 시도한다(학습은 계속)."""
        if self.mirror is None:
            return
        left = []
        for kind, path, name, exclusive in self.pending:
            try:
                publish_file(
                    path, self.mirror.dir(kind), name, exclusive=exclusive, **self.publish_kw
                )
            except FileExistsError:
                raise
            except OSError as e:
                self.sync_failures.append({"time_utc": now_utc(), "file": name, "error": repr(e)})
                left.append((kind, path, name, exclusive))
        self.pending = left

    def source(self) -> tuple[RunDirs, str]:
        if self.mirror is not None and self.mirror.dir("runs").is_dir():
            return self.mirror, "mirror"
        return self.local, "local"

    # ---- 시작 · 재개 ---------------------------------------------------------
    def begin(self, *, data_inputs: dict) -> ResumeState | None:
        self.data_inputs = deepcopy(data_inputs)
        for dirs in (self.local, self.mirror):
            if dirs is not None and find_complete(dirs.dir("runs"), RESULT_NAME) is not None:
                raise RunAlreadyComplete(
                    f"{self.run_id} 는 이미 result.json 이 있다 — 새 run_id 를 써라"
                )
        src, src_name = self.source()
        cfg_bytes = pretty_json_bytes(
            {"config_sha256": self.cfg_sha, "config": self.cfg.model_dump(mode="json")}
        )
        existing = find_complete(src.dir("runs"), CONFIG_NAME)
        if existing is not None and existing.sha256 != sha256_bytes(cfg_bytes):
            raise ResumeRefused("같은 run_id 의 설정 사본과 현재 설정이 다르다 — 새 run_id 를 써라")
        resume = self._load_resume(src, src_name)
        try:
            self.publish("runs", CONFIG_NAME, cfg_bytes, exclusive=True)
        except FileExistsError as e:
            raise ResumeRefused(f"로컬 설정 사본이 현재 설정과 다르다: {e}") from e
        self.segment = {
            "start_utc": now_utc(),
            "end_utc": None,
            "first_round": (resume.round if resume else 0) + 1,
            "last_round": None,
            "resumed_from": None,
        }
        if resume is not None:
            self.best, self.history = resume.best, resume.history
            self.segments = list(resume.payload["segments"])
            self.segment["resumed_from"] = {
                "round": resume.round,
                "checkpoint": resume.checkpoint_name,
                "source": resume.source,
            }
        self.sync()
        return resume

    def _load_resume(self, src: RunDirs, src_name: str) -> ResumeState | None:
        metas: list[dict] = []
        while True:
            m = find_complete(src.dir("runs"), round_metrics_name(len(metas) + 1))
            if m is None:
                break
            metas.append(json.loads(m.path.read_bytes()))
        history: list[tuple[dict, Published]] = []
        for k in range(len(metas), 0, -1):  # 체크포인트가 남은 가장 늦은 라운드
            ck = find_by_sha(
                src.dir("ckpts"), round_ckpt_name(k), metas[k - 1]["checkpoint"]["sha256"]
            )
            if ck is not None:
                history = [(mm, None) for mm in metas[: k - 1]] + [(metas[k - 1], ck)]
                break
        if not history:
            return None
        _, ck = history[-1]
        payload = read_checkpoint(ck.path)
        if payload.get("schema") != CKPT_SCHEMA or payload["config_sha256"] != self.cfg_sha:
            raise ResumeRefused("체크포인트의 스키마 또는 config_sha256 이 다르다")
        recorded_inputs = payload.get("inputs", {})
        mismatches = [
            key
            for key, value in self.data_inputs.items()
            if key not in recorded_inputs or recorded_inputs[key] != value
        ]
        if mismatches:
            raise ResumeRefused(
                f"재개 데이터 식별자 누락 또는 불일치: {mismatches} — 새 run_id 를 써라"
            )
        if "rng_state" not in payload:
            raise ResumeRefused("RNG 상태가 없는 체크포인트(구판) — 새 run_id 를 써라")
        if payload.get("counter_schema") != COUNTERS_SCHEMA:
            raise ResumeRefused("재개 계수 정의가 현재 판본과 다르다 — 새 run_id 를 써라")
        stored_counters = payload.get("counters", {})
        counter_records = (
            list(stored_counters.get("clients", {}).values())
            if self.cfg.arm == "fedavg"
            else [stored_counters.get("engine", {})]
        )
        if not counter_records or any(
            "samples_updated" not in record for record in counter_records
        ):
            raise ResumeRefused("재개 samples_updated 계수가 누락됐다 — 새 run_id 를 써라")
        if (
            payload["round"] != len(history)
            or model_state_sha256(payload["model_state"]) != payload["model_state_sha256"]
        ):
            raise ResumeRefused("체크포인트 라운드 또는 model_state 해시가 맞지 않는다")
        recomputed = None
        for mm, _ in history:
            recomputed = better(
                recomputed,
                Best(
                    mm["score_metric"],
                    mm["score"],
                    mm["round"],
                    mm["epochs_done"],
                    mm["model_state_sha256"],
                ),
            )
        ck_best = Best.from_dict(payload["best"])
        if recomputed != ck_best:
            raise ResumeRefused(
                f"best 불일치: 지표 파일 재계산 {recomputed} ≠ 체크포인트 {ck_best}"
            )
        return ResumeState(
            len(history), payload, ck_best, [mm for mm, _ in history], src_name, ck.path.name
        )

    # ---- 라운드 끝 · 완료 ----------------------------------------------------
    def end_round(
        self,
        r: int,
        *,
        state_dict,
        epochs_done: int,
        score: float | None,
        val: dict,
        counters: dict,
        optimizer_state: dict | None = None,
        peak_memory: dict | None = None,
        inputs: dict | None = None,
        extra: dict | None = None,
    ) -> dict:
        ms_sha = model_state_sha256(state_dict)
        self.best = better(self.best, Best(SCORE_METRIC, score, r, epochs_done, ms_sha))
        self.segment.update(end_utc=now_utc(), last_round=r)
        payload = {
            "schema": CKPT_SCHEMA,
            "run_id": self.run_id,
            "config_sha256": self.cfg_sha,
            "round": r,
            "epochs_done": epochs_done,
            "model_state": {k: v.detach().cpu().clone() for k, v in state_dict.items()},
            "model_state_sha256": ms_sha,
            "optimizer_state": optimizer_state,
            "counters": counters,
            "counter_schema": COUNTERS_SCHEMA,
            "best": self.best.as_dict() if self.best else None,
            "segments": [*self.segments, dict(self.segment)],
            "inputs": {**(inputs or {}), **deepcopy(self.data_inputs)},
            "extra": extra or {},
            "rng_state": capture_rng(),  # 라운드 끝 전역 RNG — 재개 때 되돌린다
        }
        ck = self.publish("ckpts", round_ckpt_name(r), checkpoint_bytes(payload))
        ck_id = {"name": ck.path.name, "sha256": ck.sha256}
        best = None
        if self.best is not None:
            best_ck = (
                ck_id if self.best.round == r else self.history[self.best.round - 1]["checkpoint"]
            )
            best = {**self.best.as_dict(), "checkpoint": best_ck}
        metrics = {
            "schema": METRICS_SCHEMA,
            "run_id": self.run_id,
            "round": r,
            "epochs_done": epochs_done,
            "score_metric": SCORE_METRIC,
            "score": score,
            "val": val,
            "model_state_sha256": ms_sha,
            "checkpoint": ck_id,
            "best": best,
            "counters": counters,
            "counter_schema": COUNTERS_SCHEMA,
            "peak_memory": peak_memory,
            "segment": dict(self.segment),
            "time_utc": now_utc(),
            "extra": extra or {},
        }
        self.publish("runs", round_metrics_name(r), pretty_json_bytes(metrics))
        self.history.append(metrics)
        self.sync()
        self.prune(r)
        return metrics

    def prune(self, r: int) -> list[str]:
        """보존 규칙 밖으로 막 밀려난 라운드(r − keep_last)의 체크포인트를 지운다. 지운 파일 이름을 돌려준다."""
        every, keep_last = self.cfg.io.checkpoint_keep_every, self.cfg.io.checkpoint_keep_last
        q = r - keep_last
        if every == 0 or q < 1 or q % every == 0 or len(self.history) < q:
            return []
        ck = self.history[q - 1]["checkpoint"]
        name, sha = round_ckpt_name(q), ck["sha256"]
        self.pending = [p for p in self.pending if not (p[0] == "ckpts" and p[2] == name)]
        removed = []
        for dirs in (self.local, self.mirror):
            if dirs is None:
                continue
            pub = find_by_sha(dirs.dir("ckpts"), name, sha)
            if pub is None:
                continue
            for f in (pub.path, *(pub.path.with_name(pub.path.name + s) for s in SIDECARS)):
                if f.exists():
                    f.unlink()
                    removed.append(str(f))
        return removed

    def all_segments(self) -> list[dict]:
        return [*self.segments, dict(self.segment)]

    def finish(self, result: dict) -> Published:
        validate_result(result)
        pub = self.publish("runs", RESULT_NAME, pretty_json_bytes(result), exclusive=True)
        self.sync()
        return pub

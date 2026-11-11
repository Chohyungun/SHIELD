"""E01 최종 평가 명령(평가 계약 v1 §4 "선택은 val 만, test 는 실행당 1회", 실행 조건).

학습 · val 선택 경로(training.run · fl)와 분리된 별도 명령이다. 세 하위 명령:

    test     완료된 실행 하나의 사일로 test(s1 · s2 · s3 각각) — 실행당 1회
    freeze   전 비교군(15 실행) 학습이 끝난 뒤 마지막(보고) 체크포인트 해시 목록을 고정 파일로 쓴다(새 파일만)
    holdout  동결 목록의 실행 전부를 공통 보류 평가셋으로 — 실행당 1회, 동결 해시와 다르면 거부

열기 조건(모두 만족): result.json 완료 표지(sidecar 해시 일치) · status complete, 보고 체크포인트 파일 sha256 =
result 기록 = 마지막 라운드 지표 기록(report=last), model_state sha256 일치, 설정 사본 해시 일치, 접근 원장에 같은
run_id · split 이 없음. 원장 줄은 추론 전에 쓴다 — 도중에 끊겨도 그 열람은 1회로 센다(재시도는 검토 책임자 판단).

    python -m training.final_eval test --work W --run-id R --data D --approval A [--device cuda]
    python -m training.final_eval freeze --work W --run-id R1 ... --out F [--expect-n 15]
    python -m training.final_eval holdout --work W --frozen F --data D --approval A [--device cuda]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from training.checkpoint import (
    CONFIG_NAME,
    RESULT_NAME,
    model_state_sha256,
    read_checkpoint,
    round_metrics_name,
    validate_result,
)
from training.config import TrainConfig, config_sha256
from training.data import SubsetIndex, data_inputs, load_index
from training.device import resolve_device
from training.evaluate import (
    EvalAssetDenied,
    append_access_row,
    evaluate_items,
    open_eval_set,
    prediction_rows,
    read_access_log,
    scorer_info,
    write_result,
)
from training.hashing import sha256_bytes, sha256_file
from training.model import build_model
from training.paths import check_data_source
from training.scoring import EVAL_CONTRACT
from training.store import find_complete

FROZEN_SCHEMA = "nova508.final_eval.frozen_runs/v1"
FINAL_SCHEMA = "nova508.final_eval.result/v1"
LOG_NAME = "access_log.jsonl"
E01_ARMS = (("local", "s1"), ("local", "s2"), ("local", "s3"), ("pooled", None), ("fedavg", None))


class RunNotReady(EvalAssetDenied):
    """완료 표지 없음 · 미완료 status."""


class CheckpointMismatch(EvalAssetDenied):
    """체크포인트 · model_state · 설정 해시가 실행 기록과 다름."""


def final_dir(work: Path) -> Path:
    return Path(work) / "final_eval"


def access_log_path(work: Path) -> Path:
    return final_dir(work) / LOG_NAME


@dataclass(frozen=True)
class VerifiedRun:
    run_id: str
    result: dict
    result_sha256: str
    cfg: TrainConfig
    checkpoint_name: str
    checkpoint_sha256: str
    model_state_sha256: str
    model_state: dict

    def frozen_row(self) -> dict:
        r = self.result
        return {
            "run_id": self.run_id,
            "experiment": r["experiment"],
            "arm": r["arm"],
            "local_silo": r.get("local_silo"),
            "seed": r["seed"],
            "round": r["selection"]["reported"]["round"],
            "checkpoint": {"name": self.checkpoint_name, "sha256": self.checkpoint_sha256},
            "model_state_sha256": self.model_state_sha256,
            "result_sha256": self.result_sha256,
        }


def verify_run(
    work: Path, run_id: str, expected_checkpoint_sha256: str | None = None
) -> VerifiedRun:
    """학습이 끝난 실행인지, 보고 체크포인트가 실행 기록과 같은지 확인한다. 하나라도 어긋나면 거부."""
    runs = Path(work) / "runs" / run_id
    pub = find_complete(runs, RESULT_NAME)
    if pub is None:
        raise RunNotReady(f"{run_id}: 완료 표지가 있는 result.json 이 없다(학습 미완료)")
    result = json.loads(pub.path.read_bytes())
    validate_result(result)
    if result["status"] != "complete" or result["run_id"] != run_id:
        raise RunNotReady(f"{run_id}: status {result['status']} — complete 실행만 최종 평가")
    sel = result["selection"]
    rep, last = sel["reported"], sel["last"]
    R = result["budget"]["rounds"]
    if sel["report"] == "last" and (rep["checkpoint"] != last["checkpoint"] or rep["round"] != R):
        raise CheckpointMismatch(
            f"{run_id}: report=last 인데 보고 체크포인트가 마지막 라운드가 아니다"
        )
    if sel["report"] == "last":
        m = find_complete(runs, round_metrics_name(R))
        if m is None:
            raise RunNotReady(f"{run_id}: 마지막 라운드 지표 파일이 없다")
        rec = json.loads(m.path.read_bytes())["checkpoint"]
        if rec != rep["checkpoint"]:
            raise CheckpointMismatch(
                f"{run_id}: 마지막 라운드 지표의 체크포인트와 result 기록이 다르다"
            )
    name, sha = rep["checkpoint"]["name"], rep["checkpoint"]["sha256"]
    if expected_checkpoint_sha256 is not None and sha != expected_checkpoint_sha256:
        raise CheckpointMismatch(f"{run_id}: 실행 기록 체크포인트 sha256 이 동결 목록과 다르다")
    ck = Path(work) / "checkpoints" / run_id / name
    if not ck.is_file():
        raise RunNotReady(f"{run_id}: 보고 체크포인트 파일이 없다: {name}")
    if sha256_file(ck) != sha:
        raise CheckpointMismatch(f"{run_id}: 체크포인트 파일 sha256 이 실행 기록과 다르다: {name}")
    payload = read_checkpoint(ck)
    state = payload["model_state"]
    ms = model_state_sha256(state)
    if ms != rep["model_state_sha256"] or payload.get("run_id") != run_id:
        raise CheckpointMismatch(f"{run_id}: model_state sha256 · run_id 가 실행 기록과 다르다")
    cpub = find_complete(runs, CONFIG_NAME)
    if cpub is None:
        raise RunNotReady(f"{run_id}: 설정 사본(config.json)이 없다")
    cobj = json.loads(cpub.path.read_bytes())
    cfg = TrainConfig.model_validate(cobj["config"])
    want = result["inputs"]["config_sha256"]
    if not (cobj["config_sha256"] == config_sha256(cfg) == payload["config_sha256"] == want):
        raise CheckpointMismatch(f"{run_id}: 설정 해시가 실행 기록과 다르다")
    return VerifiedRun(run_id, result, pub.sha256, cfg, name, sha, ms, state)


DATA_IDENTITY_KEYS = ("subset_complete_sha256", "data_files_sha256", "assignments_sha256")


def _index(run: VerifiedRun, data: Path, approval: Path | None) -> tuple[str, SubsetIndex]:
    """학습 때와 같은 서브셋인지(COMPLETE · 파일 해시 · 분할 배정) 확인한 뒤 연다."""
    kind = check_data_source(data, approval)
    c = run.cfg.data
    index = load_index(data, c.scheme, c.det_classes, c.train_exclude)
    now, then = data_inputs(index), run.result["inputs"]
    for k in DATA_IDENTITY_KEYS:
        if now[k] != then.get(k):
            raise CheckpointMismatch(f"{run.run_id}: 데이터 정체성 {k} 가 학습 때와 다르다")
    return kind, index


def _model(run: VerifiedRun, device: torch.device):
    m = run.cfg.model
    model = build_model(m.arch, m.nc, run.cfg.loss, 1)
    model.load_state_dict(run.model_state, strict=True)
    return model.to(device)


def _score_and_publish(
    run: VerifiedRun,
    split: str,
    sets: dict[str, list],
    *,
    work: Path,
    data: Path,
    data_source: str,
    device: torch.device,
    batch_size: int | None,
    frozen: dict | None = None,
) -> dict:
    model = _model(run, device)
    cfg = run.cfg
    per, preds = {}, []
    for name, items in sets.items():
        per[name], p = evaluate_items(
            model,
            items,
            root=data,
            imgsz=cfg.model.imgsz,
            eval_cfg=cfg.eval,
            device=device,
            batch_size=batch_size or cfg.budget.batch_size,
            nc=cfg.model.nc,
        )
        preds += prediction_rows(items, p)
    out_dir = final_dir(work) / run.run_id
    pred_pub = write_result(
        {"rows": preds}, out_dir, f"final_{split}_predictions.json", exclusive=True
    )
    obj = {
        "schema": FINAL_SCHEMA,
        "run_id": run.run_id,
        "experiment": run.result["experiment"],
        "arm": run.result["arm"],
        "local_silo": run.result.get("local_silo"),
        "seed": run.result["seed"],
        "split": split,
        "data_source": data_source,
        "checkpoint": {"name": run.checkpoint_name, "sha256": run.checkpoint_sha256},
        "model_state_sha256": run.model_state_sha256,
        "result_sha256": run.result_sha256,
        "frozen": frozen,
        "n_images": {k: len(v) for k, v in sets.items()},
        "scores": per,
        "predictions": {"file": pred_pub.path.name, "sha256": pred_pub.sha256},
        "scorer": scorer_info(cfg.eval),
        "eval_contract": EVAL_CONTRACT,
        "device": str(device),
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    pub = write_result(obj, out_dir, f"final_{split}.json", exclusive=True)
    append_access_row(
        access_log_path(work),
        {
            "event": "done",
            "time_utc": obj["time_utc"],
            "run_id": run.run_id,
            "split": split,
            "result_file": str(pub.path.relative_to(Path(work))),
            "result_sha256": pub.sha256,
        },
    )
    return {"run_id": run.run_id, "split": split, "file": str(pub.path), "sha256": pub.sha256}


def final_test(
    work: Path,
    run_id: str,
    *,
    data: Path,
    approval: Path | None,
    device: str = "auto",
    batch_size: int | None = None,
) -> dict:
    """완료 실행 하나의 test(사일로별). 비교군이 같은 test 를 보도록 실행의 학습 사일로가 아니라 data.silos 전부."""
    run = verify_run(work, run_id)
    kind, index = _index(run, data, approval)
    silos = run.cfg.data.silos
    items = open_eval_set(
        index,
        "test",
        silos=silos,
        experiment=run.result["experiment"],
        final=True,
        access_log=access_log_path(work),
        run_id=run_id,
        checkpoint_sha256=run.checkpoint_sha256,
        extra={"model_state_sha256": run.model_state_sha256, "result_sha256": run.result_sha256},
    )
    by_silo = {s: [it for it in items if it.bucket == s] for s in silos}
    return _score_and_publish(
        run,
        "test",
        by_silo,
        work=work,
        data=data,
        data_source=kind,
        device=resolve_device(device),
        batch_size=batch_size,
    )


def _check_grid(runs: list[VerifiedRun], expect_n: int) -> None:
    if len(runs) != expect_n or len({r.run_id for r in runs}) != expect_n:
        raise ValueError(
            f"실행 수 {len(runs)}(중복 제외 {len({r.run_id for r in runs})}) ≠ 기대 {expect_n}"
        )
    exps = {r.result["experiment"] for r in runs}
    if len(exps) != 1:
        raise ValueError(f"실험이 섞였다: {sorted(exps)}")
    cells = Counter((r.result["arm"], r.result.get("local_silo"), r.result["seed"]) for r in runs)
    if any(n > 1 for n in cells.values()):
        raise ValueError("같은 (비교군, 사일로, 시드) 실행이 둘 이상")
    seeds = sorted({s for _, _, s in cells})
    want = {(a, s, seed) for seed in seeds for a, s in E01_ARMS}
    if set(cells) != want:
        raise ValueError(f"비교군 격자가 비었다: 빠짐 {sorted(want - set(cells), key=str)}")
    for seed in seeds:
        inits = {r.result["inputs"]["init_state_sha256"] for r in runs if r.result["seed"] == seed}
        if len(inits) != 1:
            raise ValueError(f"시드 {seed} 의 비교군 초기 가중치가 다르다")


def freeze_runs(work: Path, run_ids: list[str], out: Path, *, expect_n: int = 15) -> dict:
    """전 비교군 완료 확인 뒤 보고 체크포인트 해시 목록을 새 파일로 고정한다(있으면 거부)."""
    runs = [verify_run(work, rid) for rid in run_ids]
    _check_grid(runs, expect_n)
    doc = {
        "schema": FROZEN_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_runs": len(runs),
        "runs": sorted((r.frozen_row() for r in runs), key=lambda d: d["run_id"]),
    }
    data = (json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as f:
        f.write(data)
    sha = sha256_bytes(data)
    append_access_row(
        access_log_path(work),
        {
            "event": "freeze",
            "time_utc": doc["created_utc"],
            "frozen_file": out.name,
            "frozen_sha256": sha,
            "n_runs": len(runs),
        },
    )
    return {"file": str(out), "sha256": sha, "n_runs": len(runs)}


def final_holdout(
    work: Path,
    frozen: Path,
    *,
    data: Path,
    approval: Path | None,
    device: str = "auto",
    batch_size: int | None = None,
) -> list[dict]:
    """동결 목록의 실행 전부를 holdout 으로. 모두 검증 · 미사용 확인을 마친 뒤에야 첫 실행을 연다."""
    raw = Path(frozen).read_bytes()
    fsha = sha256_bytes(raw)
    doc = json.loads(raw)
    if doc.get("schema") != FROZEN_SCHEMA:
        raise EvalAssetDenied("동결 목록 스키마가 다르다")
    if not any(
        r.get("event") == "freeze" and r.get("frozen_sha256") == fsha
        for r in read_access_log(access_log_path(work))
    ):
        raise EvalAssetDenied("이 동결 목록은 freeze 명령으로 원장에 기록된 것이 아니다")
    runs = []
    for row in doc["runs"]:
        v = verify_run(work, row["run_id"], expected_checkpoint_sha256=row["checkpoint"]["sha256"])
        if (
            v.model_state_sha256 != row["model_state_sha256"]
            or v.result_sha256 != row["result_sha256"]
        ):
            raise CheckpointMismatch(f"{row['run_id']}: 동결 목록 뒤에 실행 기록이 바뀌었다")
        runs.append(v)
    _check_grid(runs, doc["n_runs"])
    used = {
        r["run_id"] for r in read_access_log(access_log_path(work)) if r.get("split") == "holdout"
    }
    if used & {r.run_id for r in runs}:
        raise EvalAssetDenied(f"holdout 을 이미 연 실행이 있다: {sorted(used)}")
    dev = resolve_device(device)
    out = []
    for run in runs:
        kind, index = _index(run, data, approval)
        items = open_eval_set(
            index,
            "holdout",
            silos=(),
            experiment=run.result["experiment"],
            final=True,
            access_log=access_log_path(work),
            run_id=run.run_id,
            checkpoint_sha256=run.checkpoint_sha256,
            frozen_manifest_sha256=fsha,
            extra={
                "model_state_sha256": run.model_state_sha256,
                "result_sha256": run.result_sha256,
            },
        )
        out.append(
            _score_and_publish(
                run,
                "holdout",
                {"holdout": items},
                work=work,
                data=data,
                data_source=kind,
                device=dev,
                batch_size=batch_size,
                frozen={"file": Path(frozen).name, "sha256": fsha},
            )
        )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="E01 최종 평가(test 실행당 1회 · 동결 뒤 holdout)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test")
    t.add_argument("--run-id", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--run-id", action="append", required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--expect-n", type=int, default=15)
    h = sub.add_parser("holdout")
    h.add_argument("--frozen", type=Path, required=True)
    for p in (t, f, h):
        p.add_argument("--work", type=Path, required=True)
    for p in (t, h):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--approval", type=Path)
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "test":
        out = final_test(
            a.work,
            a.run_id,
            data=a.data,
            approval=a.approval,
            device=a.device,
            batch_size=a.batch_size,
        )
    elif a.cmd == "freeze":
        out = freeze_runs(a.work, a.run_id, a.out, expect_n=a.expect_n)
    else:
        out = final_holdout(
            a.work,
            a.frozen,
            data=a.data,
            approval=a.approval,
            device=a.device,
            batch_size=a.batch_size,
        )
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""E01 최종 평가 명령(평가 계약 v1 §4 "선택은 val 만, test 는 실행당 1회", 검증 규칙).

학습 · val 선택 경로(training.run · fl)와 분리된 별도 명령이다. 세 하위 명령:

    preflight 15 실행 완료 검증 · 격자 · 원장 사슬/표지 대조 → test 를 열기 전에 동결(없으면 새로, 있으면 대조)
              · 실행별 상태 · 예상 시간(result.json 실측). 미완이면 아무것도 쓰지 않고 종료 코드 1 (검증 규칙)
    test     완료된 실행 하나의 사일로 test(s1 · s2 · s3 각각) — 실행당 1회, --frozen 필수(작업 폴더의 유일한 동결과 대조, 검증 규칙)
    freeze   전 비교군(15 실행) 학습이 끝난 뒤 마지막(보고) 체크포인트 해시 목록을 고정 파일로 쓴다(새 파일만)
    holdout  동결 목록의 실행을 공통 보류 평가셋으로 — 실행당 1회, done 은 건너뛰고 reopened 는 열고,
             interrupted 가 하나라도 있으면 하나도 열지 않는다
    reopen   중단 복구(계약 보충, 검증 규칙): open 1 · done 0 · reopen 0 이고 final_<split>* 파일이 0개일 때만 1회
    status   원장만 읽어 실행별 상태 · reopen 횟수 · 사유 · 결과 sha(지표 출력 0)

열기 조건(모두 만족): result.json 완료 표지(sidecar 해시 일치) · status complete, 보고 체크포인트 파일 sha256 =
result 기록 = 마지막 라운드 지표 기록(report=last), model_state sha256 일치, 설정 사본 해시 일치, 접근 원장에 같은
run_id · split 이 없음. 원장 줄은 추론 전에 쓴다 — 도중에 끊겨도 그 열람은 1회로 센다. 예외는 reopen 1회뿐
(원장 open 1 · done 0, 결과 파일 0개, 체크포인트 · 동결 sha 가 앞선 open 줄과 같음). 두 번째 중단은 재개하지 않는다
("평가 중단 2회" — 사용자 결정). 원장 줄은 해시 사슬(prev_sha256)이고, open · reopen 마다 실행 폴더에
ledger_<split>_<event>_<k>.json 표지를 배타 생성해 줄 수와 대조한다.

    python -m training.final_eval preflight --work W --run-id R1 ... --freeze-out F [--expect-n 15]
    python -m training.final_eval test --work W --run-id R --frozen F --data D --approval A [--device cuda]
    python -m training.final_eval reopen --work W --run-id R --split test --reason "…" [--frozen F]
    python -m training.final_eval status --work W --split test
    python -m training.final_eval freeze --work W --run-id R1 ... --out F [--expect-n 15]
    python -m training.final_eval holdout --work W --frozen F --data D --approval A [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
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
    DuplicateFinalEval,
    EvalAssetDenied,
    FreezeMismatch,
    InterruptedFinalEval,
    LedgerTampered,
    append_access_row,
    check_consistency,
    contract_records,
    evaluate_items,
    open_eval_set,
    prediction_rows,
    published_files,
    read_ledger,
    registered_freeze,
    scorer_info,
    write_marker,
    write_result,
)
from training.hashing import sha256_bytes, sha256_file
from training.model import build_model
from training.paths import check_data_source
from training.postprocess import PostCfg
from training.scoring import EVAL_CONTRACT, SCORER_VERSION, bootstrap, scorer_sha256
from training.size_evidence import build_ci, build_size_source
from training.size_evidence import libs as se_libs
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


def _code_sha256() -> dict:
    import training.evaluate as ev
    import training.postprocess as post
    import training.preprocess as pre
    import training.scoring as sc
    import training.size_evidence as se

    mods = {
        "evaluate.py": ev,
        "final_eval.py": sys.modules[__name__],
        "size_evidence.py": se,
        "preprocess.py": pre,
        "postprocess.py": post,
        "scoring.py": sc,
    }
    return {k: sha256_file(Path(m.__file__)) for k, m in mods.items()}


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def extras_provenance(run: VerifiedRun, split: str, frozen: dict | None, result_sha: str) -> dict:
    inputs = run.result["inputs"]
    data = {
        k: inputs.get(k) for k in (*DATA_IDENTITY_KEYS, "class_map_version", "class_map_digest")
    }
    return {
        "run_id": run.run_id,
        "experiment": run.result["experiment"],
        "arm": run.result["arm"],
        "local_silo": run.result.get("local_silo"),
        "seed": run.result["seed"],
        "split": split,
        "checkpoint": {"name": run.checkpoint_name, "sha256": run.checkpoint_sha256},
        "model_state_sha256": run.model_state_sha256,
        "result_sha256": run.result_sha256,
        "final_result_sha256": result_sha,
        "frozen_manifest_sha256": frozen["sha256"] if frozen else None,
        "data": data,
        "scorer": {"version": SCORER_VERSION, "source_sha256": scorer_sha256()},
        "code_sha256": _code_sha256(),
        "eval_code_commit": _git_head(),
        "post_deploy": PostCfg.deploy_mode(run.cfg.eval).as_dict(),
        "input_wh": list(run.cfg.model.imgsz),
        "libs": se_libs(),
    }


def _publish_extras(run, split, mem, per, out_dir, frozen, result_sha) -> dict:
    """주 지표 CI(final_<split>_ci_v1.json) · 부록 A 증거(final_<split>_size_source_v1.json). 서로 독립 격리."""
    out = {}
    try:
        prov = extras_provenance(run, split, frozen, result_sha)
    except Exception as e:  # noqa: BLE001 — 주 결과 보존이 우선
        return {"ci_error": repr(e), "size_source_error": repr(e)}
    try:
        recs = {s: contract_records(items, pe, pd) for s, (items, pe, pd) in mem.items()}
        pairs = {
            s: [(it.image_key, it.group_id) for it in items] for s, (items, _, _) in mem.items()
        }
        ci = build_ci(recs, pairs, run.cfg.model.nc, prov, bootstrap)
        p = write_result(ci, out_dir, f"final_{split}_ci_v1.json", exclusive=True)
        out["ci"] = {"file": p.path.name, "sha256": p.sha256}
    except Exception as e:  # noqa: BLE001
        out["ci_error"] = repr(e)
    try:
        ev = build_size_source(mem, {s: per[s]["contract"] for s in mem}, prov)
        p = write_result(ev, out_dir, f"final_{split}_size_source_v1.json", exclusive=True)
        out["size_source"] = {"file": p.path.name, "sha256": p.sha256}
    except Exception as e:  # noqa: BLE001
        out["size_source_error"] = repr(e)
    return out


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
    t0 = time.perf_counter()
    model = _model(run, device)
    cfg = run.cfg
    per, preds, mem = {}, [], {}
    for name, items in sets.items():
        per[name], p, p_dep = evaluate_items(
            model,
            items,
            root=data,
            imgsz=cfg.model.imgsz,
            eval_cfg=cfg.eval,
            device=device,
            batch_size=batch_size or cfg.budget.batch_size,
            nc=cfg.model.nc,
            return_deploy=True,
        )
        mem[name] = (items, p, p_dep)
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
    # 주 결과 게시 뒤의 부가 산출(검증 규칙 게이트 결정 2): 실패해도 주 결과 · 실행은 그대로, 원장에 오류만 남긴다.
    extras = _publish_extras(run, split, mem, per, out_dir, frozen, pub.sha256)
    append_access_row(
        access_log_path(work),
        {
            "event": "done",
            "time_utc": obj["time_utc"],
            "run_id": run.run_id,
            "split": split,
            "result_file": str(pub.path.relative_to(Path(work))),
            "result_sha256": pub.sha256,
            "elapsed_s": time.perf_counter() - t0,  # 추론 · 게시 벽시계(전체 예상 재계산용)
            **extras,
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
    frozen: Path,
    batch_size: int | None = None,
) -> dict:
    """완료 실행 하나의 test(사일로별). 비교군이 같은 test 를 보도록 실행의 학습 사일로가 아니라 data.silos 전부.

    frozen(필수, 검증 규칙): preflight 가 test 를 열기 전에 쓴 작업 폴더의 유일한 동결 목록. 매 열람 직전 이
    실행의 체크포인트 · model_state · result 해시가 동결 행과 같아야 열고, 동결 sha 를 원장 open 줄과 주 결과에
    남긴다."""
    if frozen is None:
        raise FreezeMismatch(f"{run_id}: test 는 동결 목록(--frozen)이 있어야 연다")
    fdoc, fsha = load_frozen(work, frozen)
    row = next((r for r in fdoc["runs"] if r["run_id"] == run_id), None)
    if row is None:
        raise CheckpointMismatch(f"{run_id}: 동결 목록에 없는 실행이다")
    run = _verify_against_frozen(work, row)
    fz = {"file": Path(frozen).name, "sha256": fsha}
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
        frozen_manifest_sha256=fz["sha256"],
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
        frozen=fz,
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
    """전 비교군 완료 확인 뒤 보고 체크포인트 해시 목록을 새 파일로 고정한다(있으면 거부).
    동결은 작업 폴더당 하나(검증 규칙): 원장에 freeze 줄이 이미 있으면 다른 경로 · 내용이어도 거부한다."""

    def no_freeze_yet(rows):
        if registered_freeze(rows) is not None:
            raise FreezeMismatch(
                "이 작업 폴더에는 이미 동결이 있다(작업 폴더당 하나 — 바꾸려면 사용자 결정)"
            )

    no_freeze_yet(read_ledger(access_log_path(work)))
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
        no_freeze_yet,
    )
    return {"file": str(out), "sha256": sha, "n_runs": len(runs)}


def load_frozen(work: Path, frozen: Path) -> tuple[dict, str]:
    """동결 목록(스키마 · freeze 원장 기록 확인) → (문서, sha256)."""
    raw = Path(frozen).read_bytes()
    fsha = sha256_bytes(raw)
    doc = json.loads(raw)
    if doc.get("schema") != FROZEN_SCHEMA:
        raise EvalAssetDenied("동결 목록 스키마가 다르다")
    reg = registered_freeze(read_ledger(access_log_path(work)))
    if reg is None or reg != fsha:
        raise FreezeMismatch("이 동결 목록은 원장에 등록된 유일한 동결(첫 freeze 줄)이 아니다")
    return doc, fsha


def _verify_against_frozen(work: Path, row: dict) -> VerifiedRun:
    v = verify_run(work, row["run_id"], expected_checkpoint_sha256=row["checkpoint"]["sha256"])
    if v.model_state_sha256 != row["model_state_sha256"] or v.result_sha256 != row["result_sha256"]:
        raise CheckpointMismatch(f"{row['run_id']}: 동결 목록 뒤에 실행 기록이 바뀌었다")
    return v


def run_state(work: Path, run_id: str, split: str, rows=None) -> dict:
    """원장 사슬 · 표지 · 결과 파일 대조 뒤 상태. 결과 파일이 있는데 done 이 없으면 partial_published."""
    rows = read_ledger(access_log_path(work)) if rows is None else rows
    run_dir = final_dir(work) / run_id
    st = check_consistency(rows, run_dir, run_id, split)
    files = published_files(run_dir, split)
    state = st["state"]
    if files and st["counts"]["done"] == 0:
        state = "partial_published"
    if state == "done":
        done = st["rows"]["done"][-1][0]
        f = Path(work) / done["result_file"]
        if not f.is_file() or sha256_file(f) != done["result_sha256"]:
            raise LedgerTampered(f"{run_id}/{split}: done 줄의 결과 파일 · sha256 이 실제와 다르다")
    return {
        "run_id": run_id,
        "split": split,
        "state": state,
        "counts": st["counts"],
        "reopens": [
            {"reason": r["reason"], "time_utc": r["time_utc"], "line_sha256": h}
            for r, h in st["rows"]["reopen"]
        ],
        "files": files,
        "result_sha256": st["rows"]["done"][-1][0]["result_sha256"] if st["rows"]["done"] else None,
    }


def final_holdout(
    work: Path,
    frozen: Path,
    *,
    data: Path,
    approval: Path | None,
    device: str = "auto",
    batch_size: int | None = None,
) -> list[dict]:
    """동결 목록의 실행을 holdout 으로(이어 하기, 검증 규칙). 모두 검증한 뒤, interrupted · 부분 게시가 하나라도
    있으면 하나도 열지 않는다. done 은 건너뛰고 fresh · reopened 만 동결 목록 순서로 연다."""
    doc, fsha = load_frozen(work, frozen)
    runs = [_verify_against_frozen(work, row) for row in doc["runs"]]
    _check_grid(runs, doc["n_runs"])
    rows = read_ledger(access_log_path(work))
    states = {r.run_id: run_state(work, r.run_id, "holdout", rows) for r in runs}
    bad = {
        k: v["state"] for k, v in states.items() if v["state"] not in ("fresh", "reopened", "done")
    }
    if bad:
        raise InterruptedFinalEval(
            f"holdout 을 열지 않는다 — 중단 · 부분 게시 실행이 있다(reopen 또는 사용자 결정): {bad}"
        )
    dev = resolve_device(device)
    out = []
    for run in runs:
        if states[run.run_id]["state"] == "done":
            out.append({"run_id": run.run_id, "split": "holdout", "skipped": "done"})
            continue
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


def reopen(work: Path, run_id: str, split: str, reason: str, frozen: Path | None = None) -> dict:
    """중단 복구 1회(계약 보충, 검증 규칙). 조건을 하나라도 어기면 쓰지 않고 거부한다."""
    if split not in ("test", "holdout"):
        raise ValueError(f"split {split}")
    if not reason or not reason.strip():
        raise ValueError("reopen 사유가 비었다")
    run_dir = final_dir(work) / run_id
    out = {}

    def check(rows):
        st = check_consistency(rows, run_dir, run_id, split)
        if published_files(run_dir, split):
            raise DuplicateFinalEval(
                f"{run_id}/{split}: 결과 파일이 이미 게시됐다 — 재실행은 어떤 경우에도 거부"
            )
        if st["state"] == "interrupted_twice" or st["counts"]["reopen"] >= 1:
            raise InterruptedFinalEval(
                f"{run_id}/{split}: 평가 중단 2회 — reopen 하지 않는다(사용자 결정)"
            )
        if st["state"] != "interrupted":
            raise DuplicateFinalEval(f"{run_id}/{split}: 상태 {st['state']} — reopen 대상이 아니다")
        ((prev, prev_sha),) = st["rows"]["open"]
        run = verify_run(work, run_id)
        if run.checkpoint_sha256 != prev.get("checkpoint_sha256"):
            raise CheckpointMismatch(f"{run_id}: 체크포인트 sha256 이 앞선 open 줄과 다르다")
        if (run.model_state_sha256, run.result_sha256) != (
            prev.get("model_state_sha256"),
            prev.get("result_sha256"),
        ):
            raise CheckpointMismatch(
                f"{run_id}: model_state · result sha256 이 앞선 open 줄과 다르다"
            )
        want = prev.get("frozen_manifest_sha256")
        if want is not None:
            if frozen is None:
                raise CheckpointMismatch(f"{run_id}: 앞선 open 이 동결 뒤였다 — --frozen 필요")
            fdoc, fsha = load_frozen(work, frozen)
            row = next((r for r in fdoc["runs"] if r["run_id"] == run_id), None)
            if fsha != want or row is None or row["checkpoint"]["sha256"] != run.checkpoint_sha256:
                raise CheckpointMismatch(f"{run_id}: 동결 sha256 이 앞선 open 줄과 다르다")
        elif frozen is not None:
            raise CheckpointMismatch(f"{run_id}: 앞선 open 에 동결 sha 가 없는데 --frozen 을 줬다")
        out["row"] = {
            "event": "reopen",
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "run_id": run_id,
            "split": split,
            "reason": reason.strip(),
            "prev_open_sha256": prev_sha,
            "checkpoint_sha256": run.checkpoint_sha256,
            "frozen_manifest_sha256": want,
            "model_state_sha256": run.model_state_sha256,
            "result_sha256": run.result_sha256,
        }

    row: dict = {}  # 잠금 안의 검사가 채운다 — append_access_row 는 검사 뒤에 이 dict 를 직렬화한다

    def check_fill(rows):
        check(rows)
        row.update(out["row"])

    sha = append_access_row(access_log_path(work), row, check_fill)
    write_marker(run_dir, split, "reopen", 1, row, sha)
    return {"run_id": run_id, "split": split, "reopen_line_sha256": sha, "reason": row["reason"]}


def status(work: Path, split: str, run_ids: list[str] | None = None) -> list[dict]:
    """원장(+ 실행 폴더)만 읽는다. 지표는 출력하지 않는다."""
    rows = read_ledger(access_log_path(work))
    ids = set(run_ids or [])
    if not run_ids:
        ids |= {r["run_id"] for r, _ in rows if r.get("split") == split and r.get("run_id")}
        d = final_dir(work)
        if d.is_dir():
            ids |= {p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith("_")}
    return [run_state(work, rid, split, rows) for rid in sorted(ids)]


def _estimate(run: VerifiedRun) -> dict:
    """result.json 실측(같은 GPU 의 val 1회 평가 시간)만 쓴다. 없으면 null."""
    b = run.result.get("budget", {})
    ev, R = b.get("eval_seconds"), b.get("rounds")
    per = ev / R if isinstance(ev, int | float) and R else None
    return {"val_eval_seconds_per_round": per, "source": "result.json budget.eval_seconds / rounds"}


def preflight(work: Path, run_ids: list[str], freeze_out: Path, *, expect_n: int = 15) -> dict:
    """test 를 열기 전 단계. 미완이면 쓰지 않고 ok=False. 동결은 없으면 새로(원장 freeze 줄), 있으면 대조."""
    report = {"ok": False, "runs": [], "errors": []}
    runs = []
    for rid in run_ids:
        try:
            v = verify_run(work, rid)
            runs.append(v)
            report["runs"].append({"run_id": rid, "verified": True, **_estimate(v)})
        except EvalAssetDenied as e:
            report["runs"].append({"run_id": rid, "verified": False, "error": str(e)})
            report["errors"].append(f"{rid}: {e}")
    if report["errors"]:
        return report
    try:
        _check_grid(runs, expect_n)
        rows = read_ledger(access_log_path(work))
        for r in report["runs"]:
            r["test"] = run_state(work, r["run_id"], "test", rows)["state"]
    except (ValueError, EvalAssetDenied) as e:
        report["errors"].append(str(e))
        return report
    fo = Path(freeze_out)
    if fo.exists():
        try:
            doc, fsha = load_frozen(work, fo)
            want = sorted((r.frozen_row() for r in runs), key=lambda d: d["run_id"])
            if doc["runs"] != want:
                raise CheckpointMismatch("기존 동결 목록이 지금 실행 기록과 다르다")
        except EvalAssetDenied as e:
            report["errors"].append(str(e))
            return report
        report["frozen"] = {"file": str(fo), "sha256": fsha, "created": False}
    else:
        try:
            fr = freeze_runs(work, run_ids, fo, expect_n=expect_n)
        except FreezeMismatch as e:
            report["errors"].append(str(e))
            return report
        report["frozen"] = {"file": fr["file"], "sha256": fr["sha256"], "created": True}
    per = [r["val_eval_seconds_per_round"] for r in report["runs"]]
    todo = [r for r in report["runs"] if r["test"] in ("fresh", "reopened")]
    report["estimate"] = {
        "test_inference_seconds_total": (
            sum(r["val_eval_seconds_per_round"] for r in todo)
            if all(x is not None for x in per)
            else None
        ),
        "n_to_open": len(todo),
        "note": "test 545장 ≈ val 542장 1회 평가 시간(같은 T4). CI · 증거 · 분석 시간은 별도(done 줄 elapsed_s)",
    }
    blocked = [
        r["run_id"] for r in report["runs"] if r["test"] not in ("fresh", "reopened", "done")
    ]
    if blocked:
        report["errors"].append(f"중단 · 부분 게시 실행(reopen 또는 사용자 결정): {blocked}")
        return report
    report["ok"] = True
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="E01 최종 평가(test 실행당 1회 · 동결 뒤 holdout · reopen 1회)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test")
    t.add_argument("--run-id", required=True)
    t.add_argument("--frozen", type=Path, required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--run-id", action="append", required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--expect-n", type=int, default=15)
    h = sub.add_parser("holdout")
    h.add_argument("--frozen", type=Path, required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--run-id", action="append", required=True)
    pf.add_argument("--freeze-out", type=Path, required=True)
    pf.add_argument("--expect-n", type=int, default=15)
    ro = sub.add_parser("reopen")
    ro.add_argument("--run-id", required=True)
    ro.add_argument("--split", choices=("test", "holdout"), required=True)
    ro.add_argument("--reason", required=True)
    ro.add_argument("--frozen", type=Path)
    st = sub.add_parser("status")
    st.add_argument("--split", choices=("test", "holdout"), required=True)
    st.add_argument("--run-id", action="append")
    for p in (t, f, h, pf, ro, st):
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
            frozen=a.frozen,
        )
    elif a.cmd == "freeze":
        out = freeze_runs(a.work, a.run_id, a.out, expect_n=a.expect_n)
    elif a.cmd == "preflight":
        out = preflight(a.work, a.run_id, a.freeze_out, expect_n=a.expect_n)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        if not out["ok"]:
            sys.exit(1)
        return
    elif a.cmd == "reopen":
        out = reopen(a.work, a.run_id, a.split, a.reason, a.frozen)
    elif a.cmd == "status":
        out = status(a.work, a.split, a.run_id)
    else:
        out = final_holdout(
            a.work,
            a.frozen,
            data=a.data,
            approval=a.approval,
            device=a.device,
            batch_size=a.batch_size,
        )
    # 표준 출력은 경로 · sha256 · 상태뿐(지표 0, 게이트 1111c d)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

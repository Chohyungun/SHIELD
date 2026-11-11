"""승인된 16회 진단의 예산·입력·작은 로그 게시 규칙."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import time
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json
from llm.gate_data import cases

GATE = "15d0d20e9ad7eb333996f3905f28c42f6a7084fa4e96e642988b48b81780bc3f"
PATHS = ("A_adapter", "B_merged", "C_F16", "D_Q4")


class DiagnosticStop(GateError):
    pass


def claim_generation(directory: Path, path: str, case_id: str) -> Path:
    if path not in PATHS or case_id not in {c["case_id"] for c in cases("probe")}:
        raise GateError("고정 16회 밖의 생성 요청")
    target = directory / ("CALL-" + path + "-" + case_id + ".json")
    write_new_json(target, {"path": path, "case_id": case_id, "attempt": 1})
    return target


class Budget:
    """GPU 사용 가능 프로세스의 전체 벽시계를 보수적으로 합산한다."""

    def __init__(self, started_unix: float, *, gpu_used=0.0, clock=time.time):
        if started_unix > clock() or gpu_used < 0:
            raise GateError("진단 시작 시각/누적 예산 오류")
        self.started_unix = started_unix
        self.gpu_used = gpu_used
        self.clock = clock

    def allowance(self, maximum: float, *, gpu=False) -> float:
        # 종료·작은 로그 게시 여유를 두어 승인 상한보다 일찍 중단한다.
        wall = self.started_unix + 3570 - self.clock()
        remaining = min(wall, 898 - self.gpu_used) if gpu else wall
        if remaining <= 0:
            raise DiagnosticStop("budget_exhausted")
        return min(maximum, remaining)

    def charge(self, duration: float, *, gpu=False) -> None:
        if duration < 0:
            raise GateError("음수 실행 시간")
        if gpu:
            self.gpu_used += duration
        self.allowance(1)
        if self.gpu_used >= 898:
            raise DiagnosticStop("gpu_budget_exhausted")

    def record(self) -> dict:
        return {"wall_seconds": self.clock() - self.started_unix,
                "gpu_charged_seconds": self.gpu_used,
                "gpu_accounting": "whole_process_wall_for_gpu_capable_stages",
                "gpu_limit_seconds": 900, "wall_limit_seconds": 3600}


def load_inputs(code: Path, params: dict) -> tuple[dict, dict]:
    for name, digest in params["code_files_sha256"].items():
        path = code / name
        if not path.resolve().is_relative_to(code.resolve()) or file_sha256(path) != digest:
            raise GateError("봉인 코드/환경 파일 해시 변경")
    approval = code / "configs/llm/diagnostics/1109a.json"
    reference = code / "configs/llm/diagnostic_reference.json"
    if (file_sha256(approval) != params["diagnostic_approval_sha256"]
            or file_sha256(reference) != params["diagnostic_reference_sha256"]):
        raise GateError("진단 승인/고정 입력 해시 불일치")
    policy, ref = json.loads(approval.read_text()), json.loads(reference.read_text())
    expected = {"approved": True, "gate_sha256": GATE, "gpu": "T4", "gpu_count": 1,
                "gpu_seconds": 900, "wall_seconds": 3600, "total_generations": 16,
                "reproduction_optimizer_steps": 2, "maximum_reproductions": 1,
                "paths": list(PATHS), "probe_count_per_path": 4, "seed": 0,
                "context_tokens": 2048, "maximum_new_tokens": 256, "retry": False,
                "prompt_or_score_changes": False, "mac_model_download": False,
                "drive_checkpoint_save": False, "selected": False}
    if any(policy.get(key) != value for key, value in expected.items()):
        raise GateError("진단 게이트 조건 변경")
    if (params.get("diagnostic_gate_sha256") != GATE or params.get("diagnostic_gpu_seconds") != 900
            or params.get("diagnostic_wall_seconds") != 3600 or params.get("diagnostic_generations") != 16):
        raise GateError("첫 셀 진단 예산/승인 변경")
    if (policy["reference_sha256"] != file_sha256(reference)
            or policy["model_id"] != "Qwen/Qwen3-VL-2B-Instruct"
            or ref["revision"] != policy["model_revision"]
            or ref["approval_sha256"] != policy["model_approval_sha256"]
            or policy["runtime_revision"] != params["runtime_revision"]):
        raise GateError("진단 모델/출처 불일치")
    fixture = hashlib.sha256(json.dumps(cases("train") + cases("probe"),
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if ref["fixture_sha256"] != fixture:
        raise GateError("승인된 합성 fixture 변경")
    if [p["case_id"] for p in ref["probes"]] != [c["case_id"] for c in cases("probe")]:
        raise GateError("진단은 고정 probe 4개만 허용")
    for row in ref["probes"]:
        if hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
            raise GateError("고정 렌더링 프롬프트 변경")
    return policy, ref


def publish_small(source: Path, destination: Path) -> None:
    if (source.is_symlink() or source.suffix not in {".json", ".txt", ".log"}
            or not source.is_file() or source.stat().st_size > 1_000_000):
        raise GateError("Drive에는 작은 로그/provenance만 허용")
    if sum(p.stat().st_size for p in destination.parent.rglob("*") if p.is_file()) + source.stat().st_size > 20_000_000:
        raise GateError("진단 Drive 로그 예산 초과")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as read, destination.open("xb") as write:
        shutil.copyfileobj(read, write)
    if file_sha256(source) != file_sha256(destination):
        raise GateError("진단 로그 Drive 게시 해시 불일치")


def verify_directory(root: Path, files: dict) -> bool:
    if not root.is_dir() or root.is_symlink():
        return False
    entries = list(root.iterdir())
    if any(p.is_symlink() for p in entries) or {p.name for p in entries if p.is_file()} != set(files):
        return False
    return all((root / name).is_file() and Path(name).name == name
               and file_sha256(root / name) == digest for name, digest in files.items())


def native_input_ids(stderr: str) -> list[int]:
    count = re.search(r"number of tokens in prompt = (\d+)", stderr)
    ids = [int(m[1]) for m in re.finditer(r"(?m)^[^\n]*?\s(-?\d+)\s+-> '", stderr)]
    if not count or len(ids) != int(count[1]):
        raise GateError("native 실제 입력 token ID 계측 누락/불일치")
    return ids


def boundary_rows(records: list[dict]) -> list[dict]:
    expected = {(path, case["case_id"]) for path in PATHS for case in cases("probe")}
    if len(records) != 16 or {(r["path"], r["case_id"]) for r in records} != expected:
        raise GateError("고정 16회 기록 누락/중복")
    indexed = {(r["path"], r["case_id"]): r for r in records}
    out = []
    for left, right in itertools.pairwise(PATHS):
        for case in cases("probe"):
            a, b = indexed[left, case["case_id"]], indexed[right, case["case_id"]]
            same_input = a["input_ids"] == b["input_ids"]
            token_divergence = None
            if same_input and a.get("generated_ids") is not None and b.get("generated_ids") is not None:
                aa, bb = a["generated_ids"], b["generated_ids"]
                token_divergence = next((i for i, pair in enumerate(zip(aa, bb)) if pair[0] != pair[1]),
                                        min(len(aa), len(bb)) if len(aa) != len(bb) else None)
            out.append({"boundary": left + "->" + right, "case_id": case["case_id"],
                        "input_ids_match": same_input, "prompt_bytes_match": a["prompt_sha256"] == b["prompt_sha256"],
                        "output_text_match": a["raw"] == b["raw"],
                        "left_score": a["score"], "right_score": b["score"],
                        "first_generated_token_difference": token_divergence,
                        "native_generated_ids": "not_exposed_by_pinned_cli",
                        "isolation": "input_matched_boundary_observation" if same_input else "not_isolatable_input_mismatch"})
    return out

"""진행 로그와 결과 파일을 분리하며 전체 job의 남은 시간으로 하위 프로세스를 제한한다."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from export.e01_common import check_deadline, json_bytes, new_json, strict_json, token

RESULT_SCHEMA = "nova508.e01.stage_result/v1"

# macOS에는 waitid(WNOWAIT)가 없으므로 작은 감독을 그룹 리더로 유지한다.
# 명령의 종료 코드는 전용 pipe로만 전달하고, 감독은 그룹 정리까지 살아 있다.
_SUPERVISOR = """
import json, os, signal, subprocess, sys, traceback
fd = int(sys.argv[1])
os.set_inheritable(fd, False)
signal.signal(signal.SIGTERM, lambda *_: None)
try:
    child = subprocess.Popen(sys.argv[2:])
    result = {'returncode': child.wait(), 'error': None}
except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
    traceback.print_exc()
    result = {'returncode': None, 'error': {
        'type': type(exc).__name__, 'message': str(exc), 'errno': getattr(exc, 'errno', None)}}
data = (json.dumps(result) + '\\n').encode()
while data:
    data = data[os.write(fd, data):]
os.close(fd)
while True:
    signal.pause()
"""


def _exception_record(exc, operation=None):
    return {"type": type(exc).__name__, "message": str(exc),
            "errno": getattr(exc, "errno", None), **({"operation": operation} if operation else {})}


class StageCleanupError(RuntimeError):
    def __init__(self, record, original_exception):
        self.record, self.original_exception = record, original_exception
        super().__init__("stage cleanup failed; original and cleanup outcomes: "
                         + json_bytes(record).decode().strip())


def write_result(path: Path, job_id: str, stage: str, payload: dict) -> None:
    if not isinstance(payload, dict):
        raise TypeError("result payload must be an object")
    obj = {"schema": RESULT_SCHEMA, "status": "complete", "job_id": token(job_id),
           "stage": token(stage), "payload": payload}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    try:
        with temp.open("xb") as f:
            f.write(json_bytes(obj))
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)  # VM 전용: 원자적으로 게시하며 기존 파일을 대체하지 않는다.
    finally:
        temp.unlink(missing_ok=True)


def read_result(path: Path, returncode: int, job_id: str, stage: str) -> dict:
    if returncode != 0:
        raise RuntimeError(f"{stage} failed with exit code {returncode}; see logs")
    obj = strict_json(Path(path).read_bytes())
    if (not isinstance(obj, dict)
            or set(obj) != {"schema", "status", "job_id", "stage", "payload"}
            or obj["schema"] != RESULT_SCHEMA or obj["status"] != "complete"
            or obj["job_id"] != job_id or obj["stage"] != stage
            or not isinstance(obj["payload"], dict)):
        raise ValueError("stage result schema/identity mismatch")
    return obj["payload"]


def _signal_group(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False


def _stop_owned_group(child: subprocess.Popen, deadline: float, grace_s: float = 2.0) -> list:
    # 어떤 wait/poll도 하기 전에 모든 신호를 끝낸다. 종료한 감독도 회수 전 PID를 점유한다.
    pgid = child.pid
    if pgid <= 1 or pgid == os.getpgrp() or child.returncode is not None:
        raise RuntimeError("refusing to signal an unowned process group")
    errors = []
    present = None
    try:
        present = _signal_group(pgid, signal.SIGTERM)
    except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
        errors.append(_exception_record(exc, "group_SIGTERM"))
    if present is not False:
        try:
            time.sleep(min(grace_s, max(0, deadline - time.monotonic())))
        except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
            errors.append(_exception_record(exc, "cleanup_grace"))
        try:
            _signal_group(pgid, signal.SIGKILL)
        except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
            errors.append(_exception_record(exc, "group_SIGKILL"))
            # 그룹 정리에 실패했으므로 성공 반환은 금지. 회수 전 자기 감독만 마지막으로 정리한다.
            try:
                os.kill(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
                errors.append(_exception_record(exc, "supervisor_SIGKILL"))
    # 이 지점 뒤에는 pgid/pid에 신호를 보내는 코드가 없다.
    try:
        child.wait(timeout=2)
    except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
        errors.append(_exception_record(exc, "reap_supervisor"))
    return errors


def _command_returncode(fd: int, command: list[str], deadline: float) -> int:
    data = b""
    budget = max(0, deadline - time.monotonic())
    while b"\n" not in data:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], max(0, remaining))[0]:
            raise subprocess.TimeoutExpired(command, budget)
        chunk = os.read(fd, 4096)
        if not chunk or len(data) + len(chunk) > 65536:
            raise RuntimeError("supervisor exited or sent an invalid command outcome")
        data += chunk
    result = strict_json(data)
    if not isinstance(result, dict) or set(result) != {"returncode", "error"}:
        raise ValueError("invalid supervisor outcome")
    if result["error"] is not None:
        error = result["error"]
        if error.get("errno") is not None:
            raise OSError(error["errno"], error["message"])
        raise RuntimeError(f"command start failed: {error['type']}: {error['message']}")
    if type(result["returncode"]) is not int:
        raise ValueError("invalid command returncode")
    return result["returncode"]


def run_logged(command: list[str], *, cwd: Path, logs: Path,
               stage: str, deadline: float) -> int:
    check_deadline(deadline)
    token(stage)
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "YOLO_OFFLINE": "1", "YOLO_AUTOINSTALL": "0",
           "YOLO_CONFIG_DIR": str(logs / (stage + "-yolo")), "YOLO_VERBOSE": "False",
           "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "2",
           "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
           "TF_NUM_INTEROP_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    with (logs / f"{stage}.stdout.log").open("xb") as out, \
            (logs / f"{stage}.stderr.log").open("xb") as err:
        read_fd, write_fd = os.pipe()
        try:
            try:
                child = subprocess.Popen([sys.executable, "-c", _SUPERVISOR, str(write_fd), *command],
                                         cwd=cwd, env=env, stdout=out, stderr=err,
                                         start_new_session=True, pass_fds=(write_fd,))
            finally:
                os.close(write_fd)
            rc, original_error = None, None
            try:
                rc = _command_returncode(read_fd, command, deadline)
            except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
                original_error = exc
            try:
                cleanup_errors = _stop_owned_group(child, deadline)
            except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
                cleanup_errors = [_exception_record(exc, "cleanup_owner_guard")]
        finally:
            os.close(read_fd)
    deadline_error = None
    try:
        check_deadline(deadline)
    except TimeoutError as exc:
        deadline_error = exc
    record = {"schema": "nova508.e01.process_outcome/v1", "stage": stage,
              "original": {"returncode": rc, "exception": _exception_record(original_error)
                           if original_error else None},
              "cleanup_errors": cleanup_errors, "supervisor_returncode": child.returncode,
              "deadline_error": _exception_record(deadline_error) if deadline_error else None}
    try:
        new_json(logs / f"{stage}.lifecycle.json", record)
    except BaseException as exc:  # noqa: BLE001 - preserve outcome, finish cleanup, then fail
        cleanup_errors.append(_exception_record(exc, "write_lifecycle_log"))
    if cleanup_errors:
        raise StageCleanupError(record, original_error) from original_error
    if original_error is not None:
        raise original_error
    if deadline_error is not None:
        raise deadline_error
    return rc


def run_stage(command: list[str], *, cwd: Path, result: Path, logs: Path,
              job_id: str, stage: str, deadline: float) -> dict:
    if result.exists():
        raise FileExistsError("stale stage result")
    rc = run_logged(command, cwd=cwd, logs=logs, stage=stage, deadline=deadline)
    return read_result(result, rc, job_id, stage)

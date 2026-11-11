"""승인된 에뮬레이터의 새 임시 폴더만 사용하고 원시 실행 기록을 남긴다."""

from __future__ import annotations

import re
import shlex
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path

from llm.approval import GateError, file_sha256
from llm.runtime_io import captured_process


def emulator(adb: Path, serial: str) -> list[str]:
    if not re.fullmatch(r"emulator-\d+", serial):
        raise GateError("기술 gate는 에뮬레이터만 허용")
    command = [str(adb), "-s", serial]
    for query, expected in ((["get-state"], "device"),
                            (["shell", "getprop", "ro.product.cpu.abi"], "arm64-v8a"),
                            (["shell", "getprop", "sys.boot_completed"], "1")):
        value = subprocess.check_output([*command, *query], text=True, timeout=15).strip()
        if value != expected:
            raise GateError("에뮬레이터 연결/ABI/부팅 상태 불일치")
    return command


@contextmanager
def temporary_directory(adb: list[str]):
    remote = "/data/local/tmp/nova508_llm-" + uuid.uuid4().hex
    subprocess.run([*adb, "shell", "mkdir", remote], check=True, timeout=15)
    failed = False
    try:
        yield remote
    except BaseException:
        failed = True
        raise
    finally:
        # 이 호출에서 생성한 UUID 폴더만 정리한다. 로컬 Q4/결과는 보존한다.
        try:
            subprocess.run([*adb, "shell", "rm", "-rf", remote], check=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            if not failed:
                raise


def push_checked(adb: list[str], source: Path, remote: str) -> None:
    subprocess.run([*adb, "push", str(source), remote], capture_output=True, check=True, timeout=180)
    actual = subprocess.check_output([*adb, "shell", "sha256sum", remote], text=True, timeout=120)
    if actual.split()[0] != file_sha256(source):
        raise GateError("에뮬레이터 수신 파일 해시 불일치")


def native(adb: list[str], command: list[str], directory: Path, name: str, *, timeout=180):
    # adb client만 끝나고 원격 추론이 남는 상황을 막는다.
    shell = ["timeout", "-s", "KILL", str(timeout - 5), *command]
    record, stdout, stderr = captured_process([*adb, "shell", shlex.join(shell)], directory,
                                              name, timeout=timeout)
    if record["timed_out"]:
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
    if record["returncode"]:
        raise subprocess.CalledProcessError(record["returncode"], command, output=stdout, stderr=stderr)
    return stdout, stderr

"""요청 시작부터 각 단계까지 monotonic clock으로 잰 경과 시간(ms).

Starlette의 run_in_threadpool은 context를 복사하므로 가변 dict를 ContextVar에 넣어
작업 스레드에서도 같은 기록에 쓴다. 측정 대상이 아닌 요청은 mark를 건너뛴다.
"""

from __future__ import annotations

import time
import uuid
from contextvars import ContextVar

STAGES = ("body_read", "validated", "committed", "report_ready", "notify_logged")
_current: ContextVar[dict | None] = ContextVar("nova508_request_timing", default=None)


def start() -> tuple[dict, object]:
    ctx = {"request_id": str(uuid.uuid4()), "t0": time.monotonic_ns(), "marks": {}}
    return ctx, _current.set(ctx)


def reset(token) -> None:
    _current.reset(token)


def mark(stage: str) -> None:
    ctx = _current.get()
    if ctx is not None:
        ctx["marks"][stage] = time.monotonic_ns()  # 묶음은 마지막 항목 기준(나중 값으로 덮음)


def current_request_id() -> str | None:
    ctx = _current.get()
    return ctx["request_id"] if ctx else None


def elapsed_ms(ctx: dict, stage: str) -> float | None:
    t = ctx["marks"].get(stage)
    return None if t is None else round((t - ctx["t0"]) / 1e6, 3)

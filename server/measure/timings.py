"""요청 단위 서버 단계 시각(서버 monotonic) — 측정 미들웨어가 열고, 수집 경로가 mark 한다.

contextvar 에 가변 dict 를 둔다. starlette 의 run_in_threadpool 은 context 를 복사해 넘기므로
작업 스레드에서 한 mark 도 같은 dict 에 남는다. 측정 대상이 아닌 요청에서는 mark 가 아무 일도 안 한다.
벽시계와 섞지 않는다 — 단계 값은 요청 시작부터의 경과(ms) 로만 내보낸다.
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

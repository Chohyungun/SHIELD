"""장치 선택 · 동기화 · peak memory 기록(구현 규약 계산량 기록)."""

from __future__ import annotations

import resource
import sys

import torch

try:  # ray 의 전이 의존(pyproject 미선언) — 없으면 프로세스 최대 RSS 로 대체
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda 를 요청했지만 쓸 수 없다")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("mps 를 요청했지만 쓸 수 없다")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _host_rss() -> tuple[int, str]:
    if psutil is not None:
        return psutil.Process().memory_info().rss, "psutil_rss_sampled"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (peak if sys.platform == "darwin" else peak * 1024), "ru_maxrss_process_lifetime"


class PeakMemory:
    """step 마다 sample() 로 표본을 잡는다. CUDA 는 드라이버 peak 통계를 쓴다.

    한 창(라운드 · 클라이언트 fit 1회)마다 새로 만든다. 시작 RSS 를 함께 남겨 창 안의 증가분을 보고한다
    (절대 RSS 는 import · 이전 라운드 잔여에 좌우된다 — 027 Important 잔여).
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.host_rss_start, _ = _host_rss()
        self.host_rss_peak = 0
        self.mps_alloc_peak = 0
        self.mps_driver_peak = 0
        self.host_method = ""
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.sample()

    def sample(self) -> None:
        rss, self.host_method = _host_rss()
        self.host_rss_peak = max(self.host_rss_peak, rss)
        if self.device.type == "mps":
            self.mps_alloc_peak = max(self.mps_alloc_peak, torch.mps.current_allocated_memory())
            self.mps_driver_peak = max(self.mps_driver_peak, torch.mps.driver_allocated_memory())

    def as_dict(self) -> dict:
        alloc = reserved = None
        if self.device.type == "cuda":
            alloc = torch.cuda.max_memory_allocated(self.device)
            reserved = torch.cuda.max_memory_reserved(self.device)
        elif self.device.type == "mps":
            alloc, reserved = self.mps_alloc_peak, self.mps_driver_peak
        return {
            "device": str(self.device),
            "host_rss_peak_bytes": self.host_rss_peak,
            "host_rss_start_bytes": self.host_rss_start,
            "host_rss_increase_bytes": max(self.host_rss_peak - self.host_rss_start, 0),
            "host_method": self.host_method,
            "device_allocated_peak_bytes": alloc,
            "device_reserved_peak_bytes": reserved,
            "device_method": {"cuda": "torch.cuda.max_memory_*", "mps": "step_sampled"}.get(
                self.device.type
            ),
        }

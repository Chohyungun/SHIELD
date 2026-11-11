"""모듈(export · mobile) 시험 공용 fixture.

- 네트워크 차단: 모듈 범위 autouse. 같은 모듈의 변환 fixture 가 이 fixture 에 명시적으로 기대어
  차단이 먼저 걸리게 한다. 차단 예외는 OSError 가 아니다 — 라이브러리가 OSError 를 삼켜도
  시도 기록(attempts) 이 남아 teardown 에서 실패한다.
- 유닉스 소켓은 허용한다(로컬 프로세스 간 통신). AF_INET/AF_INET6 은 루프백 포함 전부 막는다.
"""

from __future__ import annotations

import socket

import pytest


class NetworkBlocked(RuntimeError):
    """시험 중 외부 네트워크 시도."""


class _Guard:
    def __init__(self) -> None:
        self.attempts: list[str] = []

    def install(self, mp: pytest.MonkeyPatch) -> None:
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex

        def _block(what: str):
            self.attempts.append(what)
            raise NetworkBlocked(f"network blocked in tests: {what}")

        def getaddrinfo(host, *a, **k):
            _block(f"getaddrinfo({host!r})")

        def create_connection(address, *a, **k):
            _block(f"create_connection({address!r})")

        def connect(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return orig_connect(sock, address)
            _block(f"connect({address!r})")

        def connect_ex(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return orig_connect_ex(sock, address)
            _block(f"connect_ex({address!r})")

        mp.setattr(socket, "getaddrinfo", getaddrinfo)
        mp.setattr(socket, "create_connection", create_connection)
        mp.setattr(socket.socket, "connect", connect)
        mp.setattr(socket.socket, "connect_ex", connect_ex)


@pytest.fixture(scope="module", autouse=True)
def net_guard():
    guard = _Guard()
    with pytest.MonkeyPatch.context() as mp:
        guard.install(mp)
        yield guard
    assert not guard.attempts, f"외부 네트워크 시도 {len(guard.attempts)}건: {guard.attempts[:5]}"

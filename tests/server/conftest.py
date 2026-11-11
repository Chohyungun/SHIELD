"""tests/server 공용 fixture — 임시 상태 디렉터리 · 합성 이벤트 · 외부 연결 차단.

이 파일은 모듈 소관(tests/server/) 이다. 루트 공용 conftest 가 아니다.
"""

from __future__ import annotations

import socket
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from srv_helpers import TOKEN

from server.app import create_app
from server.config import default_config

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _block_external_network(monkeypatch):
    """루프백 밖으로의 TCP 연결을 막는다(외부 호출 0 규칙)."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOOPBACK:
            raise RuntimeError(f"시험 중 외부 연결 차단: {address!r}")

    def connect(self, address):
        _check(self, address)
        return real_connect(self, address)

    def connect_ex(self, address):
        _check(self, address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


@pytest.fixture
def make_config(tmp_path):
    def _make(**overrides):
        base = default_config(state_dir=tmp_path / "state", ingest_token=TOKEN)
        return replace(base, **overrides)

    return _make


@pytest.fixture
def make_client(make_config):
    """같은 설정(같은 state_dir)으로 앱을 여러 번 띄울 수 있게 한다(재기동 시험용)."""
    opened = []

    def _make(config=None, **overrides):
        cfg = config if config is not None else make_config(**overrides)
        c = TestClient(create_app(cfg))
        c.__enter__()
        opened.append(c)
        return c

    yield _make
    for c in reversed(opened):
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()

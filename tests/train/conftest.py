"""모듈 전용 pytest fixture(루트 공용 conftest 아님). 생성기는 train_fixtures.py."""

from __future__ import annotations

import socket

import pytest
from train_fixtures import make_synthetic_subset


@pytest.fixture
def synthetic_subset(tmp_path):
    return make_synthetic_subset(tmp_path / "subset-synth")


@pytest.fixture
def imported_subset(tmp_path, synthetic_subset):
    from training.importer import import_subset

    return import_subset(synthetic_subset["root"], tmp_path / "imported")


@pytest.fixture
def no_network(monkeypatch):
    """루프백 · 유닉스 소켓만 허용(Ray 가 씀). 외부 연결은 즉시 실패."""
    real_connect = socket.socket.connect

    def guarded(self, address):
        if self.family == socket.AF_UNIX:
            return real_connect(self, address)
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost") or str(host).startswith("127."):
            return real_connect(self, address)
        raise RuntimeError(f"외부 네트워크 차단: {address}")

    monkeypatch.setattr(socket.socket, "connect", guarded)

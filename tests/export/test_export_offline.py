"""외부 호출 차단: 시험의 네트워크 차단 자체와 export 환경 변수."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap

import pytest

from export import env


def test_guard_blocks_dns_and_records(net_guard):
    before = len(net_guard.attempts)
    with pytest.raises(RuntimeError):
        socket.getaddrinfo("example.com", 80)
    assert len(net_guard.attempts) == before + 1
    del net_guard.attempts[before:]  # 의도한 시도는 teardown 판정에서 뺀다


def test_guard_blocks_tcp_connect(net_guard):
    before = len(net_guard.attempts)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError):
            s.connect(("127.0.0.1", 9))
    finally:
        s.close()
    del net_guard.attempts[before:]


def test_apply_offline_env_forces_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_OFFLINE", "0")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "1")
    applied = env.apply_offline_env(config_dir=tmp_path)
    assert os.environ["YOLO_OFFLINE"] == "1"
    assert os.environ["YOLO_AUTOINSTALL"] == "0"
    assert os.environ["YOLO_CONFIG_DIR"] == str(tmp_path)
    assert applied["YOLO_OFFLINE"] == "1"


def _ultralytics_import_probe(tmp_path, apply_env: bool) -> str:
    # 이미 import 된 세션과 섞이지 않게 별도 프로세스에서 확인한다.
    script = textwrap.dedent(
        f"""
        import os, socket, sys
        for k in ("YOLO_OFFLINE", "YOLO_AUTOINSTALL"):
            os.environ.pop(k, None)
        os.environ["YOLO_CONFIG_DIR"] = {str(tmp_path)!r}
        attempts = []
        def block(*a, **k):
            attempts.append(a[:1])
            raise RuntimeError("blocked")
        socket.getaddrinfo = block
        socket.create_connection = block
        socket.socket.connect = lambda self, addr: block(addr)
        sys.path.insert(0, {os.getcwd()!r})
        from export import env
        if {apply_env!r}:
            env.apply_offline_env(config_dir={str(tmp_path)!r})
        try:
            import ultralytics.utils as u
            print("ONLINE", u.ONLINE, "ATTEMPTS", len(attempts))
        except RuntimeError:
            print("IMPORT_BLOCKED ATTEMPTS", len(attempts))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=180,
        cwd=os.getcwd(),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def test_ultralytics_import_makes_no_network_call(tmp_path):
    assert "ONLINE False ATTEMPTS 0" in _ultralytics_import_probe(tmp_path, apply_env=True)


def test_ultralytics_import_without_env_is_detected(tmp_path):
    # 대조군: 환경 변수 없이 import 하면 DNS 시도가 생긴다 → 위 시험이 의미 있는 검사임을 보인다.
    out = _ultralytics_import_probe(tmp_path, apply_env=False)
    assert "ATTEMPTS 0" not in out, out

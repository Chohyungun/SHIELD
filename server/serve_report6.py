"""Receive phone bundles on loopback and serve reports on the Mac's Tailscale address."""
from __future__ import annotations

import argparse
import asyncio
import http.client
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import threading
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import uvicorn
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert

from server import db
from server.app import create_app
from server.config import ConfigError, load_config, validate_config
from server.notify.bundles import promote_approved
from server.notify.worker import OutboxWorker


def verify_tailscale_ip(config):
    binary = shutil.which("tailscale") or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    try:
        result = subprocess.run([binary, "ip"], check=True, capture_output=True,
                                text=True, timeout=5)
        addresses = {ipaddress.ip_address(line.strip()) for line in result.stdout.splitlines()
                     if line.strip()}
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ConfigError("Tailscale에서 이 Mac의 주소를 확인할 수 없다") from None
    if ipaddress.ip_address(config.tailscale_ip) not in addresses:
        raise ConfigError("설정된 Tailscale 주소가 이 Mac에 할당되어 있지 않다")


def bind_listeners(config, stack):
    verify_tailscale_ip(config)
    sockets = []
    for host in ("127.0.0.1", config.tailscale_ip):
        family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
        sock = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind((host, config.listen_port))
            sock.listen(128)
            sock.setblocking(False)
            sockets.append(sock)
        except OSError:
            raise ConfigError("Report6의 루프백 포트와 Tailscale 포트를 모두 열 수 없다") from None
    return sockets


def _health(host, port):
    conn = http.client.HTTPConnection(host, port, timeout=2)
    try:
        conn.request("GET", "/healthz")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("health status")
        return json.loads(response.read(8192))
    finally:
        conn.close()


def verify_health(config, instance=None, *, ready):
    try:
        mac = _health("127.0.0.1", config.listen_port)
        tailnet = _health(config.tailscale_ip, config.listen_port)
        if (not mac.get("instance") or mac["instance"] != tailnet.get("instance")
                or (instance is not None and instance != mac["instance"])
                or mac.get("ready") is not ready or tailnet.get("ready") is not ready):
            raise ValueError("listener mismatch")
        return mac["instance"]
    except (OSError, ValueError, http.client.HTTPException):
        raise ConfigError("Mac과 Tailscale 주소에서 같은 보고서 서버를 확인하지 못했다") from None


async def _run_server(config, sockets):
    ready = threading.Event()
    instance = uuid4().hex
    app = create_app(config, report6_ready=ready, report6_instance=instance)
    server = uvicorn.Server(uvicorn.Config(app, proxy_headers=False, access_log=False,
                                           loop="asyncio", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=sockets))
    try:
        async with asyncio.timeout(10):
            while not server.started and not task.done():
                await asyncio.sleep(0.05)
            if not server.started:
                raise ConfigError("보고서 서버가 시작되지 않았다")
            await asyncio.to_thread(verify_health, config, instance, ready=False)
        with app.state.services.engine.begin() as conn:
            conn.execute(insert(db.meta).values(key="report6_listener", value=instance)
                         .on_conflict_do_update(index_elements=["key"], set_={"value": instance}))
        ready.set()
        print("Mac·사설망 묶음 리스너 준비 완료", flush=True)
        await task
    except TimeoutError:
        raise ConfigError("보고서 서버 기동 확인 시간이 초과됐다") from None
    finally:
        ready.clear()
        if not task.done():
            server.should_exit = True
            await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="Local Report6 YAML. Defaults to configs/local/server.yaml if present.")
    parser.add_argument("--dispatch-approved", action="store_true",
                        help="Check both listeners, then send summaries for approved handheld captures.")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        config = load_config(args.config)
        validate_config(config)
        if not config.report6_enabled:
            raise ConfigError("묶음 서버 설정에서 report6_enabled를 켜야 한다")
        if args.dispatch_approved:
            if config.effective_notify_mode != "live":
                raise ConfigError("실전송 모드와 묶음 승인이 필요하다")
            verify_tailscale_ip(config)
            instance = verify_health(config, ready=True)
            if not config.db_path.is_file():
                raise ConfigError("묶음 서버 DB가 없다")
            engine = db.make_engine(config.db_path)
            try:
                with engine.begin() as conn:
                    listener = conn.execute(select(db.meta.c.value).where(
                        db.meta.c.key == "report6_listener")).scalar_one_or_none()
                    if listener != instance:
                        raise ConfigError("실전송 DB가 실행 중인 보고서 서버와 일치하지 않는다")
                    promote_approved(conn, config.report6_live_bundle_ids)
                worker = OutboxWorker(engine, config)
                processed = worker.run_once()
                print(f"승인된 요약 작업 {processed}건 처리", flush=True)
            finally:
                engine.dispose()
        else:
            with ExitStack() as stack:
                asyncio.run(_run_server(config, bind_listeners(config, stack)))
    except ConfigError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

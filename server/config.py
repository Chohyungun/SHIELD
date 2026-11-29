"""서버 설정과 fail-closed 검사.

설정 원천: 기본값 → (있으면) configs/local/server.yaml(미추적) → 환경변수 NOVA508_INGEST_TOKEN
(없으면 저장소 루트 .env.local 의 같은 키). 검사에 걸리면 서버를 띄우지 않는다.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from urllib.parse import urlsplit

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_CMAP_PATH = Path(__file__).resolve().parent / "class_maps" / "synth-cmap-0.yaml"
E01_CMAP_PATH = Path(__file__).resolve().parent / "class_maps" / "e01-scratch-nc1-v1.yaml"
# 데이터 모듈 소유 클래스 매핑(공통 결정 X1). main 에 들어오면 기본 등록 목록에 자동으로 붙는다.
A_CMAP_PATH = REPO_ROOT / "data" / "class_map_v0.yaml"
DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "report" / "kb" / "knowledge_v0.yaml"
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "local" / "server.yaml"
TOKEN_ENV = "NOVA508_INGEST_TOKEN"
MIN_TOKEN_LEN = 16


class ConfigError(RuntimeError):
    """설정이 불변조건(fail-closed) 에 맞지 않는다."""


@dataclass(frozen=True)
class ServerConfig:
    state_dir: Path
    ingest_token: str | None = field(repr=False)
    class_map_paths: tuple[Path, ...]
    knowledge_path: Path
    real_data_approved_root: Path | None = None
    accepted_sites: tuple[str, ...] | None = None
    public_base_url: str = field(default="http://127.0.0.1:8000", repr=False)
    list_refresh_seconds: int = 5
    notify_mode: str = "dry_run"
    notify_adapter: str = "webhook"
    discord_webhook_url: str | None = field(default=None, repr=False)
    discord_bot_token: str | None = field(default=None, repr=False)
    notify_allowed_origins: tuple[str, ...] = ("synthetic",)
    notify_allow_attachments: bool = False

    @property
    def notify_warnings(self) -> tuple[str, ...]:
        if self.notify_mode == "dry_run":
            return ()
        reasons = []
        if self.notify_mode != "live":
            reasons.append("알림 모드가 올바르지 않다")
        if self.notify_adapter != "webhook":
            reasons.append("현재는 webhook 어댑터만 사용할 수 있다")
        if not valid_webhook_url(self.discord_webhook_url):
            reasons.append("webhook 자격증명이 없거나 형식이 올바르지 않다")
        if self.notify_allowed_origins != ("synthetic",):
            reasons.append("이번 단계의 전송 허용 출처는 합성만이다")
        if self.notify_allow_attachments is not False:
            reasons.append("이번 단계는 첨부를 허용하지 않는다")
        if not valid_internal_base_url(self.public_base_url):
            reasons.append("내부 접근 주소가 설정되지 않았다")
        return tuple(reasons)

    @property
    def effective_notify_mode(self) -> str:
        return "live" if self.notify_mode == "live" and not self.notify_warnings else "dry_run"
    report_generator: str = "template_v1"
    max_event_bytes: int = 256 * 1024
    max_blob_bytes: int = 16 * 1024 * 1024
    max_batch_events: int = 50
    notify_window_minutes: int = 10  # provisional — 평가 계약(C5) 이 정하면 바꾼다

    @property
    def db_path(self) -> Path:
        return self.state_dir / "nova508.sqlite3"

    @property
    def blob_dir(self) -> Path:
        return self.state_dir / "blobs"

    @property
    def notify_log_path(self) -> Path:
        return self.state_dir / "notify" / "dryrun.jsonl"

    @property
    def real_data_allowed(self) -> bool:
        return self.real_data_approved_root is not None


def default_class_map_paths() -> tuple[Path, ...]:
    paths = [SYNTH_CMAP_PATH, E01_CMAP_PATH]
    if A_CMAP_PATH.exists():
        paths.append(A_CMAP_PATH)
    return tuple(paths)


def default_config(state_dir: Path | None = None, ingest_token: str | None = None) -> ServerConfig:
    return ServerConfig(
        state_dir=Path(state_dir) if state_dir else REPO_ROOT / ".scratch" / "server",
        ingest_token=ingest_token,
        class_map_paths=default_class_map_paths(),
        knowledge_path=DEFAULT_KNOWLEDGE_PATH,
    )


def _on_cloud_storage(path: Path) -> bool:
    return any(p == "CloudStorage" or p.startswith("GoogleDrive") for p in path.parts)


def valid_webhook_url(value: str | None) -> bool:
    if not isinstance(value, str):
        return False
    try:
        p = urlsplit(value)
        return (p.scheme == "https" and p.netloc == "discord.com"
                and not p.query and not p.fragment
                and re.fullmatch(r"/api/webhooks/[0-9]+/[A-Za-z0-9_-]+", p.path) is not None)
    except ValueError:
        return False


def valid_internal_base_url(value: str) -> bool:
    """값을 출력하거나 DNS 조회하지 않고 Tailscale 주소 범위만 검사한다."""
    try:
        p = urlsplit(value)
        addr = ipaddress.ip_address(p.hostname or "")
        tailscale = (ipaddress.ip_network("100.64.0.0/10"),
                     ipaddress.ip_network("fd7a:115c:a1e0::/48"))
        return (p.scheme in ("http", "https") and p.username is None and p.password is None
                and p.path in ("", "/") and not p.query and not p.fragment
                and (p.port is None or 1 <= p.port <= 65535)
                and any(addr in net for net in tailscale))
    except (ValueError, TypeError):
        return False


def validate_config(cfg: ServerConfig) -> None:
    if cfg.report_generator != "template_v1":
        raise ConfigError(
            f"report.generator={cfg.report_generator!r}: 1단계는 template_v1 만 허용한다"
        )
    if cfg.ingest_token is not None and len(cfg.ingest_token) < MIN_TOKEN_LEN:
        raise ConfigError(f"수집 토큰은 {MIN_TOKEN_LEN}자 이상이어야 한다")
    for name in ("max_event_bytes", "max_blob_bytes", "max_batch_events"):
        if getattr(cfg, name) <= 0:
            raise ConfigError(f"{name} 는 양수여야 한다")
    if cfg.notify_window_minutes < 0:
        raise ConfigError("notify_window_minutes 는 0(억제 끔) 이상이어야 한다")
    if cfg.list_refresh_seconds < 0:
        raise ConfigError("list_refresh_seconds 는 0(끔) 이상이어야 한다")
    state = cfg.state_dir.resolve()
    if _on_cloud_storage(state):
        raise ConfigError(f"state_dir 가 CloudStorage(Drive) 마운트 위에 있다: {state}")
    if cfg.real_data_approved_root is not None:
        root = cfg.real_data_approved_root
        if not root.is_dir():
            raise ConfigError(f"real_data.approved_root 가 없다: {root}")
        try:
            state.relative_to(root.resolve())
        except ValueError:
            raise ConfigError("실데이터 승인 시 state_dir 는 approved_root 안이어야 한다") from None
    if not cfg.class_map_paths:
        raise ConfigError("등록할 클래스 맵이 없다")


_YAML_KEYS = {
    "state_dir", "class_map_paths", "knowledge_path", "real_data_approved_root",
    "accepted_sites", "public_base_url", "list_refresh_seconds", "notify_mode",
    "report_generator", "max_event_bytes", "max_blob_bytes", "max_batch_events",
    "notify_window_minutes",
    "notify_adapter", "notify_allowed_origins", "notify_allow_attachments",
    "discord_webhook_url", "discord_bot_token",
}
_PATH_KEYS = {"state_dir", "knowledge_path", "real_data_approved_root"}


def _read_env_local(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> ServerConfig:
    """설정을 읽는다. 토큰 같은 비밀값은 파일이 아니라 환경변수 · .env.local 에서만 받는다."""
    if env is None:
        env = {**_read_env_local(REPO_ROOT / ".env.local"), **os.environ}
    cfg = default_config(ingest_token=env.get(TOKEN_ENV) or None)
    if path is None and LOCAL_CONFIG_PATH.exists():
        path = LOCAL_CONFIG_PATH
    if path is not None:
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, OSError, UnicodeError):
            # YAML 오류는 문제 행(비밀값 포함)을 원문 그대로 출력하므로 원인 연결도 숨긴다.
            raise ConfigError("서버 로컬 설정을 읽을 수 없다: 파일과 YAML 형식을 확인한다") from None
        if not isinstance(raw, Mapping):
            raise ConfigError("서버 로컬 설정은 키와 값의 매핑이어야 한다")
        unknown = set(raw) - _YAML_KEYS
        if unknown:
            raise ConfigError(f"모르는 설정 키: {sorted(unknown)}")
        if "public_base_url" in raw:
            raise ConfigError("내부 접근 주소는 .env.local 또는 환경변수에서만 읽는다")
        if ({"discord_webhook_url", "discord_bot_token"} & set(raw)
                and Path(path).resolve().parent != LOCAL_CONFIG_PATH.parent.resolve()):
            raise ConfigError("알림 자격증명은 미추적 로컬 설정에서만 읽는다")
        kw = {}
        for k, v in raw.items():
            if k in _PATH_KEYS:
                v = Path(v).expanduser() if v is not None else None
            elif k == "class_map_paths":
                v = tuple(Path(p).expanduser() for p in v)
            elif k == "notify_allowed_origins":
                v = tuple(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else ()
            elif k == "accepted_sites":
                v = tuple(v) if v is not None else None
            kw[k] = v
        known = {f.name for f in fields(ServerConfig)}
        cfg = replace(cfg, **{k: v for k, v in kw.items() if k in known})
    private_env = {
        "NOVA508_DISCORD_WEBHOOK_URL": "discord_webhook_url",
        "NOVA508_DISCORD_BOT_TOKEN": "discord_bot_token",
        "NOVA508_PUBLIC_BASE_URL": "public_base_url",
        "NOVA508_NOTIFY_MODE": "notify_mode",
    }
    cfg = replace(cfg, **{target: env[key] for key, target in private_env.items() if key in env})
    return cfg

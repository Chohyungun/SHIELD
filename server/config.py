"""서버 설정을 읽고 기동 조건을 검사한다.

기본값 위에 configs/local/server.yaml의 값을 적용한다. 수집 토큰은
NOVA508_INGEST_TOKEN 환경변수에서 읽고, 없으면 .env.local의 같은 키를 읽는다.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_CMAP_PATH = Path(__file__).resolve().parent / "class_maps" / "synth-cmap-0.yaml"
E01_CMAP_PATH = Path(__file__).resolve().parent / "class_maps" / "e01-scratch-nc1-v1.yaml"
E02_CMAP_PATH = E01_CMAP_PATH.with_name("e02-scratch-flaking-nc2-v1.yaml")
A_CMAP_PATH = REPO_ROOT / "data" / "class_map_v0.yaml"
DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "report" / "kb" / "knowledge_v0.yaml"
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "local" / "server.yaml"
TOKEN_ENV = "NOVA508_INGEST_TOKEN"
MIN_TOKEN_LEN = 16
LIVE_ORIGINS = frozenset({"synthetic", "own_capture"})


class ConfigError(RuntimeError):
    """서버를 기동할 수 없는 설정."""


@dataclass(frozen=True)
class GradCamModel:
    checkpoint: Path
    checkpoint_sha256: str
    input_size: tuple[int, int]


def _gradcam_models(value) -> dict[str, GradCamModel]:
    if not isinstance(value, Mapping):
        raise ConfigError("gradcam_models는 TFLite SHA-256별 설정이다")
    models = {}
    for model_sha, row in value.items():
        if not isinstance(row, Mapping) or set(row) != {
            "checkpoint", "checkpoint_sha256", "input_size",
        }:
            raise ConfigError("Grad-CAM 대응표에는 checkpoint, checkpoint_sha256, input_size가 필요하다")
        checkpoint, digest, size = row["checkpoint"], row["checkpoint_sha256"], row["input_size"]
        if (any(not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                for sha in (model_sha, digest))
                or not isinstance(checkpoint, str) or not checkpoint.strip()
                or not isinstance(size, list) or len(size) != 2
                or any(type(n) is not int or n <= 0 or n % 32 for n in size)):
            raise ConfigError("Grad-CAM 대응표의 지문, 경로 또는 입력 크기를 확인해야 한다")
        models[model_sha] = GradCamModel(Path(checkpoint).expanduser(), digest, tuple(size))
    return models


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
        origins = self.notify_allowed_origins
        if (not origins or any(origin not in LIVE_ORIGINS for origin in origins)
                or ("own_capture" in origins and not self.real_data_allowed)):
            reasons.append("합성 또는 승인 폴더를 지정한 직접 촬영만 전송할 수 있다")
        if self.notify_allow_attachments is not False:
            reasons.append("이번 단계는 첨부를 허용하지 않는다")
        if not valid_internal_base_url(self.public_base_url):
            reasons.append("내부 접근 주소가 설정되지 않았다")
        return tuple(reasons)

    @property
    def own_camera_live(self) -> bool:
        return self.notify_mode == "live" and self.notify_allowed_origins == ("own_capture",)

    @property
    def effective_notify_mode(self) -> str:
        return "live" if self.notify_mode == "live" and not self.notify_warnings else "dry_run"
    report_generator: str = "template_v1"
    max_event_bytes: int = 256 * 1024
    max_blob_bytes: int = 16 * 1024 * 1024
    max_batch_events: int = 50
    notify_window_minutes: int = 10  # 잠정값
    report6_enabled: bool = False
    listen_port: int = 8000
    tailscale_ip: str | None = None
    gradcam_checkpoint: Path | None = None
    gradcam_models: Mapping[str, GradCamModel] = field(default_factory=dict)
    gradcam_backend: str = "cpu"
    report6_live_bundle_ids: tuple[str, ...] = ()

    @property
    def report6_base_url(self) -> str:
        try:
            ip = ipaddress.ip_address(self.tailscale_ip or "")
        except ValueError:
            raise ConfigError("이 Mac의 Tailscale IP를 설정해야 한다") from None
        host = f"[{ip}]" if ip.version == 6 else str(ip)
        base = f"http://{host}:{self.listen_port}"
        if not valid_internal_base_url(base):
            raise ConfigError("Tailscale 주소 또는 포트가 유효하지 않다")
        return base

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
    if cfg.report6_enabled:
        if not cfg.real_data_allowed or not cfg.ingest_token:
            raise ConfigError("Report6에는 승인된 로컬 저장소와 수집 토큰(NOVA508_INGEST_TOKEN)이 필요하다")
        if type(cfg.listen_port) is not int or not 1 <= cfg.listen_port <= 65535:
            raise ConfigError("묶음 수신 포트가 유효하지 않다")
        base = cfg.report6_base_url
        if cfg.public_base_url.rstrip("/") != base:
            raise ConfigError("Discord 링크 주소가 묶음 리스너와 일치해야 한다")
        if cfg.gradcam_backend not in ("cpu", "mps"):
            raise ConfigError("Grad-CAM 백엔드는 cpu 또는 mps를 지정한다")
        if cfg.gradcam_checkpoint and cfg.gradcam_models:
            raise ConfigError("Grad-CAM은 대응표 또는 기존 단일 경로 중 하나를 지정한다")
        try:
            ids = tuple(str(UUID(value)) for value in cfg.report6_live_bundle_ids)
        except (TypeError, ValueError, AttributeError):
            raise ConfigError("실전송 대상 묶음 ID가 유효하지 않다") from None
        if ids != cfg.report6_live_bundle_ids or len(set(ids)) != len(ids):
            raise ConfigError("실전송 대상 묶음 ID는 중복 없이 정규화해야 한다")
        if cfg.notify_mode == "live" and (not cfg.own_camera_live or cfg.notify_warnings or not ids):
            raise ConfigError("묶음 알림 실전송에는 직접 촬영 전용 설정과 승인 묶음 ID가 필요하다")


_YAML_KEYS = {
    "state_dir", "class_map_paths", "knowledge_path", "real_data_approved_root",
    "accepted_sites", "public_base_url", "list_refresh_seconds", "notify_mode",
    "report_generator", "max_event_bytes", "max_blob_bytes", "max_batch_events",
    "notify_window_minutes",
    "notify_adapter", "notify_allowed_origins", "notify_allow_attachments",
    "discord_webhook_url", "discord_bot_token",
    "report6_enabled", "listen_port", "tailscale_ip", "gradcam_checkpoint", "gradcam_backend",
    "report6_live_bundle_ids", "gradcam_models",
}
_PATH_KEYS = {"state_dir", "knowledge_path", "real_data_approved_root", "gradcam_checkpoint"}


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
    """수집 토큰은 환경변수 또는 .env.local에서만 읽는다."""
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
            elif k == "gradcam_models":
                v = _gradcam_models(v)
            elif k == "class_map_paths":
                v = tuple(Path(p).expanduser() for p in v)
            elif k in {"notify_allowed_origins", "report6_live_bundle_ids"}:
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
    if cfg.report6_enabled:
        if cfg.class_map_paths == default_class_map_paths():
            cfg = replace(cfg, class_map_paths=(*cfg.class_map_paths, E02_CMAP_PATH))
        if "NOVA508_PUBLIC_BASE_URL" not in env:
            cfg = replace(cfg, public_base_url=cfg.report6_base_url)
    return cfg

"""오프라인 모델 생성과 가중치 입출력.

ultralytics 는 `DetectionModel` 과 `model.loss` 만 쓰고 trainer 는 쓰지 않는다. import 전에 오프라인을
강제한다 — `ultralytics.utils` 는 import 때 `is_online()` 으로 외부 연결을 시도한다. 이미 온라인 상태로
import 됐으면 멈추고(fail-closed), AMP 사전검사(`check_amp`, 검사용 가중치를 내려받는다)는 내려받기 없는
판정으로 바꾼다. 환경변수 설정에 더해 Ultralytics의 온라인 상태도 검사한다.
"""

from __future__ import annotations

import io
import os
import sys
from collections.abc import Mapping
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "1"

import numpy as np
import torch
import ultralytics
import ultralytics.utils as _uu
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import checks as _checks

from training.config import LossCfg
from training.hashing import sha256_bytes
from training.pretrained import APPROVED_PRETRAINED  # 승인 해시와 같을 때만 신뢰 로드

ULTRALYTICS_VERSION = "8.4.184"
ARCH_YAML = {arch: f"{arch}.yaml" for arch in ("yolo11n", "yolo11s", "yolo11m", "yolo26n")}


class UltralyticsVersionError(RuntimeError):
    pass


class OfflineError(RuntimeError):
    pass


def amp_without_download(model) -> bool:
    """`check_amp` 대체: 검사용 가중치를 내려받지 않고 CUDA 면 AMP 허용(CUDA AMP 자체는 끄지 않는다)."""
    return next(model.parameters()).device.type == "cuda"


def enforce_offline() -> None:
    if os.environ.get("YOLO_OFFLINE") != "1" or _uu.ONLINE:
        raise OfflineError("ultralytics 가 YOLO_OFFLINE=1 전에 온라인 상태로 import 됐다")
    _checks.check_amp = amp_without_download
    trainer = sys.modules.get("ultralytics.engine.trainer")  # 이미 올라와 있으면 그쪽 이름도 바꾼다
    if trainer is not None:
        trainer.check_amp = amp_without_download


enforce_offline()


def runtime_info() -> dict:
    import ultralytics.utils as uu

    return {
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "yolo_offline_env": os.environ.get("YOLO_OFFLINE"),
        "ultralytics_online_flag": bool(uu.ONLINE),
        "check_amp_offline": _checks.check_amp is amp_without_download,
    }


def build_model(arch: str, nc: int, loss_cfg: LossCfg, total_epochs: int) -> DetectionModel:
    """랜덤 초기화 모델. 가중치를 정하려면 호출 전에 시드를 고정하거나 `load_init_state` 를 쓴다."""
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise UltralyticsVersionError(
            f"ultralytics {ultralytics.__version__} — {ULTRALYTICS_VERSION} 로 고정돼 있다(손실 · 출력 꼴 의존)"
        )
    if arch not in ARCH_YAML:
        raise ValueError(f"모르는 arch: {arch}")
    model = DetectionModel(ARCH_YAML[arch], nc=nc, verbose=False)
    model.args = get_cfg(
        overrides={
            "box": loss_cfg.box,
            "cls": loss_cfg.cls,
            "dfl": loss_cfg.dfl,
            "epochs": total_epochs,
        }
    )
    return model


def _criterion_device(crit) -> torch.device | None:
    dev = getattr(crit, "device", None)
    if dev is None:
        dev = getattr(getattr(crit, "one2many", None), "device", None)
    return dev


def ensure_criterion(model: DetectionModel):
    """손실 객체는 생성 시점의 장치를 붙잡는다 — 모델 장치와 다르면 새로 만든다."""
    device = next(model.parameters()).device
    crit = getattr(model, "criterion", None)
    if crit is None or _criterion_device(crit) != device:
        model.criterion = crit = model.init_criterion()
    return crit


def set_loss_epoch(model: DetectionModel, epoch: int, total_epochs: int) -> None:
    """YOLO26 E2E 손실의 o2m/o2o 비중을 전역 epoch 로 정한다(trainer 의 epoch 끝 update 와 같은 값).

    상태를 state_dict 밖에 두지 않으려고 매 epoch 시작에 직접 설정한다 — 재개 · 연합 라운드에서도 같은 값.
    """
    model.args.epochs = total_epochs
    crit = ensure_criterion(model)
    if hasattr(crit, "decay"):
        crit.updates = epoch
        crit.o2m = crit.decay(epoch)
        crit.o2o = max(crit.total - crit.o2m, 0)


def float_state(model: torch.nn.Module) -> dict[str, np.ndarray]:
    """전송 대상: 부동소수 state 전부(BN running 통계 포함). 정수 버퍼(num_batches_tracked)는 제외."""
    return {
        k: v.detach().cpu().numpy().astype(np.float32, copy=True)
        for k, v in model.state_dict().items()
        if v.is_floating_point()
    }


def load_float_state(model: torch.nn.Module, state: Mapping[str, np.ndarray]) -> None:
    """키 집합 · shape · 유한값을 전부 확인한 뒤에만 덮어쓴다(부분 적용 없음)."""
    sd = model.state_dict()
    expected = [k for k, v in sd.items() if v.is_floating_point()]
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    if missing or extra:
        raise ValueError(f"state 키 불일치: 누락 {len(missing)} · 초과 {len(extra)}")
    arrays = {}
    for k in expected:
        a = np.asarray(state[k], dtype=np.float32)
        if a.shape != tuple(sd[k].shape):
            raise ValueError(f"shape 불일치: {k} {a.shape} ≠ {tuple(sd[k].shape)}")
        if not np.isfinite(a).all():
            raise ValueError(f"유한하지 않은 값: {k}")
        arrays[k] = a
    with torch.no_grad():
        for k, a in arrays.items():
            sd[k].copy_(torch.from_numpy(np.ascontiguousarray(a)))


def state_bytes(state_dict: Mapping[str, torch.Tensor]) -> bytes:
    """파일 이름과 무관한 직렬화(BytesIO — zip 안 경로가 'archive/' 로 고정)."""
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu().contiguous().clone() for k, v in state_dict.items()}, buf)
    return buf.getvalue()


def init_state_bytes(arch: str, nc: int, seed: int) -> bytes:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = build_model(arch, nc, LossCfg(), total_epochs=1)
    return state_bytes(model.state_dict())


def save_init_state(arch: str, nc: int, seed: int, path: Path) -> str:
    """비교군 공통 초기 가중치 파일을 배타 생성하고 sha256 을 돌려준다."""
    data = init_state_bytes(arch, nc, seed)
    with open(path, "xb") as f:
        f.write(data)
    return sha256_bytes(data)


def _pretrained_state(data: bytes, arch: str) -> dict[str, torch.Tensor]:
    """승인 해시가 확인된 ultralytics 체크포인트만 pickle 로 읽어 부동소수 state_dict 로 바꾼다."""
    ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt.get("model")) if isinstance(ckpt, Mapping) else None
    if not isinstance(model, DetectionModel):
        raise TypeError("승인 체크포인트에 DetectionModel 이 없다")
    if Path(str(model.yaml.get("yaml_file", ""))).stem != arch:
        raise ValueError(f"승인 체크포인트의 arch 가 {arch} 가 아니다")
    return {
        k: v.detach().float() if v.is_floating_point() else v.detach()
        for k, v in model.state_dict().items()
    }


def load_state_file(
    path: Path, expected_sha256: str, *, approved_asset: tuple[str, int] | None = None
) -> dict[str, torch.Tensor]:
    data = Path(path).read_bytes()
    if sha256_bytes(data) != expected_sha256:
        raise ValueError(f"init 파일 해시 불일치: {Path(path).name}")
    pin = APPROVED_PRETRAINED.get(expected_sha256, approved_asset)
    if pin is not None:
        arch, size = pin
        if len(data) != size:
            raise ValueError("승인 체크포인트 바이트 수 불일치")
        return _pretrained_state(data, arch)
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not all(
        isinstance(v, torch.Tensor) for v in state.values()
    ):
        raise ValueError("init 파일은 텐서 state_dict 여야 한다")
    return dict(state)


def load_init_state(model: torch.nn.Module, path: Path, expected_sha256: str) -> None:
    """공통 시작 state(같은 arch · nc) 를 엄격하게 읽는다."""
    model.load_state_dict(load_state_file(path, expected_sha256), strict=True)


def transfer_backbone(
    model: DetectionModel,
    path: Path,
    expected_sha256: str,
    *,
    approved_asset: tuple[str, int] | None = None,
) -> dict:
    """사전학습 state 에서 백본 · 넥만 이식하고 head 는 현재(시드 고정) 초기값을 유지한다(B-Q1).

    expected_sha256 이 승인 목록에 있으면 원본 ultralytics 체크포인트를 메모리에서 변환한다 — 설정에는
    원본 해시를 고정하고, 이식 결과는 init state 해시(init_state_sha256)로 남는다.
    """
    src = load_state_file(path, expected_sha256, approved_asset=approved_asset)
    sd = model.state_dict()
    head = f"model.{len(model.model) - 1}."
    body = [k for k in sd if not k.startswith(head)]
    missing = [k for k in body if k not in src]
    mismatch = [k for k in body if k in src and tuple(src[k].shape) != tuple(sd[k].shape)]
    if missing or mismatch:
        raise ValueError(
            f"백본 · 넥 키가 맞지 않는다: 누락 {len(missing)} · shape 불일치 {len(mismatch)}"
        )
    with torch.no_grad():
        for k in body:
            sd[k].copy_(src[k].to(sd[k].dtype))
    return {
        "file_sha256": expected_sha256,
        "source_format": "ultralytics_checkpoint"
        if expected_sha256 in APPROVED_PRETRAINED or approved_asset is not None
        else "state_dict",
        "head_prefix": head,
        "transferred": len(body),
        "total": len(sd),
        "head_reinitialized": len(sd) - len(body),
    }

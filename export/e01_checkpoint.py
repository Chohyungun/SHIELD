"""E01 보고 체크포인트 전용 로더. 학습 · 다운로드 · 키 이름 보정 없음."""

from __future__ import annotations

import copy
import io
from dataclasses import dataclass
from pathlib import Path

from export.e01_common import digest, strict_json, verified_published


@dataclass(frozen=True)
class Target:
    run_id: str
    arm: str
    round: int
    file_sha256: str
    state_sha256: str

    @property
    def filename(self):
        return f"round_{self.round:04d}.pt"


TARGETS = (
    Target("e01-074-20261107-fedavg-seed0", "fedavg", 20,
           "f9f83a1ef5879e745beec6fc12ce173e7327d739e3c74bb8ff536179aff83a13",
           "73c785f0a6f0438a450f36df90428b5c4ddee08d196184138e067f320dc55fa7"),
    Target("e01-074-20261107-pooled-seed0", "pooled", 100,
           "5d1cfa36b7447b69440cc4ea7fffea6a4dfab7d77835a38e7be7f86751e451a9",
           "af3ae283a53e86bd9bf35f4de324d46cba5618c604d0994419440d9edb1aaea0"),
)


def load_config(path: Path, target: Target):
    from training.config import TrainConfig, config_sha256

    doc = strict_json(verified_published(path))
    cfg = TrainConfig.model_validate(doc["config"])
    if doc["config_sha256"] != config_sha256(cfg):
        raise ValueError("training config SHA mismatch")
    if (cfg.experiment != "E01" or cfg.arm != target.arm or cfg.seed != 0
            or cfg.model.arch != "yolo11n" or cfg.model.nc != 1
            or cfg.model.imgsz != (640, 640) or cfg.data.det_classes != (302,)
            or tuple(cfg.data.silos) != ("s1", "s2", "s3")
            or cfg.budget.rounds != target.round or cfg.eval.report_checkpoint != "last"
            or (cfg.eval.conf_eval, cfg.eval.conf_deploy, cfg.eval.nms_iou,
                cfg.eval.max_det_eval, cfg.eval.max_det_deploy, cfg.eval.match_iou)
            != (0.001, 0.25, 0.7, 300, 300, 0.5)):
        raise ValueError("config does not match the frozen E01 target/profile")
    return cfg, doc["config_sha256"]


def load_checkpoint(path: Path, config_path: Path, target: Target):
    """검증된 원본 모델과 출처 반환. export용 융합은 export_copy만 수행한다."""
    import torch
    from training.checkpoint import CKPT_SCHEMA, model_state_sha256
    from training.model import build_model

    if Path(path).name != target.filename:
        raise ValueError("unexpected checkpoint filename")
    data = verified_published(path, target.file_sha256)
    cfg, config_sha = load_config(config_path, target)
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("schema") != CKPT_SCHEMA
            or payload.get("run_id") != target.run_id or payload.get("round") != target.round
            or payload.get("config_sha256") != config_sha
            or payload.get("model_state_sha256") != target.state_sha256):
        raise ValueError("checkpoint identity/state SHA mismatch")
    state = payload.get("model_state")
    if (not isinstance(state, dict) or not state
            or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                       for k, v in state.items())):
        raise ValueError("model_state must be a tensor state dict")
    if model_state_sha256(state) != target.state_sha256:
        raise ValueError("checkpoint model_state content SHA mismatch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = build_model(cfg.model.arch, cfg.model.nc, cfg.loss,
                            cfg.budget.rounds * cfg.budget.local_epochs)
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("state dict keys mismatch (including integer buffers)")
    for key, value in state.items():
        ref = expected[key]
        if (value.shape != ref.shape or value.dtype != ref.dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"state tensor shape/dtype/finite mismatch: {key}")
    model.load_state_dict(state, strict=True)
    loaded = model.state_dict()
    if model_state_sha256({k: loaded[k] for k in state}) != target.state_sha256:
        raise ValueError("loaded model state SHA mismatch")
    return model.cpu().eval(), cfg, {
        "run_id": target.run_id, "round": target.round, "checkpoint_file": target.filename,
        "checkpoint_sha256": digest(data), "model_state_sha256": target.state_sha256,
        "config_sha256": config_sha, "inputs": payload.get("inputs", {}),
    }


def export_copy(model, *, imgsz=(640, 640)):
    from export.standin import export_form

    return export_form(copy.deepcopy(model), normalize_coords=True, imgsz=imgsz)

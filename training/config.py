"""학습 설정: OmegaConf 로 합치고 pydantic 으로 검증한다(모르는 키 거부)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from training.hashing import canonical_json, sha256_bytes


class _Strict(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}


class ModelCfg(_Strict):
    arch: Literal["yolo11n", "yolo11s", "yolo11m", "yolo26n"] = "yolo11n"
    nc: int = Field(8, ge=1)
    imgsz: tuple[int, int] = (640, 640)  # (W, H)
    init: Literal["random", "file"] = "random"
    init_file_sha256: str | None = None
    # 실데이터 YOLO26n 학습 전에 변환 시험에서 출력 모양을 확인해야 한다.
    export_shape_confirmed: bool = False

    @field_validator("imgsz")
    @classmethod
    def _stride_multiple(cls, v: tuple[int, int]) -> tuple[int, int]:
        if any(x < 32 or x % 32 for x in v):
            raise ValueError("imgsz 는 32 이상의 32 배수여야 한다")
        return v

    @model_validator(mode="after")
    def _init_hash(self) -> ModelCfg:
        if self.init == "file":
            h = self.init_file_sha256 or ""
            if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
                raise ValueError("init=file 은 init_file_sha256(소문자 hex 64자)이 필요하다")
        return self


class BudgetCfg(_Strict):
    local_epochs: int = Field(ge=1)
    rounds: int = Field(ge=1)
    batch_size: int = Field(ge=1)


class OptimCfg(_Strict):
    lr0: float = Field(0.01, gt=0)
    lrf: float = Field(0.01, gt=0, le=1)
    momentum: float = Field(0.937, ge=0, lt=1)
    nesterov: bool = True
    weight_decay: float = Field(5e-4, ge=0)
    warmup_epochs: float = Field(1.0, ge=0)
    warmup_start_factor: float = Field(0.1, gt=0, le=1)
    grad_clip: float = Field(10.0, gt=0)


class LossCfg(_Strict):
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5


class AugmentCfg(_Strict):
    hflip: float = Field(0.5, ge=0, le=1)
    hsv_h: float = Field(0.015, ge=0)
    hsv_s: float = Field(0.7, ge=0)
    hsv_v: float = Field(0.4, ge=0)
    scale_min: float = Field(0.75, gt=0)
    scale_max: float = Field(1.25, gt=0)

    @model_validator(mode="after")
    def _scale_order(self) -> AugmentCfg:
        if self.scale_min > self.scale_max:
            raise ValueError("scale_min ≤ scale_max 여야 한다")
        return self


class EvalCfg(_Strict):
    every_rounds: int = Field(1, ge=1)
    conf_eval: float = Field(0.001, ge=0, le=1)
    nms_iou: float = Field(0.7, gt=0, le=1)
    max_det_eval: int = Field(300, ge=1)
    conf_deploy: float = Field(0.25, ge=0, le=1)
    max_det_deploy: int = Field(100, ge=1)
    match_iou: float = Field(0.5, gt=0, le=1)
    # best는 val 점수가 가장 높은 라운드다(동점이면 이른 라운드).
    # E01의 보고용 모델은 마지막 라운드다. val 점수는 학습 상태를 살피는 데만 쓴다.
    report_checkpoint: Literal["best", "last"] = "best"


class DataCfg(_Strict):
    scheme: Literal["iid", "noniid"] = "noniid"
    silos: tuple[str, ...] = ("s1", "s2", "s3")
    max_normal_fraction: float = Field(0.30, ge=0, le=1)
    # 학습할 검출 클래스(AI Hub id, 순서 = 새 det_index). None 이면 서브셋 클래스 매핑 그대로.
    # 다른 결함 클래스 상자가 있는 이미지는 통째로 뺀다(정상 101 은 유지).
    det_classes: tuple[int, ...] | None = None
    # train 에서만 뺄 image_key(사일로 정상 비율 상한 맞춤 등, 결정 근거와 함께 미추적 설정으로 준다).
    # 모두 train 항목이어야 한다 — 없거나 val · test 이면 load_index 가 거부한다.
    train_exclude: tuple[str, ...] = ()

    @field_validator("det_classes")
    @classmethod
    def _unique_classes(cls, v: tuple[int, ...] | None) -> tuple[int, ...] | None:
        if v is not None and (not v or len(set(v)) != len(v) or 101 in v):
            raise ValueError("det_classes 는 비어 있지 않고 중복 · 정상(101) 없는 AI Hub id 목록")
        return v


class FLCfg(_Strict):
    round_timeout_s: float = Field(86400, gt=0)
    ray_object_store_mb: int = Field(256, ge=80)
    memory_limit_gib: float = Field(4.0, gt=0)


class IOCfg(_Strict):
    checkpoint_every_rounds: int = Field(1, ge=1)
    # 0이면 모든 라운드를 보존한다. k > 0이면 k의 배수와 최근 checkpoint_keep_last개를 보존한다.
    # 나머지는 라운드 완료 뒤 지운다. 로컬과 미러에서 이 실행이 만든 파일만 정리한다(training.checkpoint).
    checkpoint_keep_every: int = Field(0, ge=0)
    checkpoint_keep_last: int = Field(2, ge=1)
    publish_retries: int = Field(5, ge=0)
    publish_backoff_s: float = Field(2.0, ge=0)


class RuntimeCfg(_Strict):
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    amp: bool = False
    num_workers: int = Field(0, ge=0)
    deterministic: bool = True
    nan_patience: int = Field(3, ge=1)


class TrainConfig(_Strict):
    schema_version: Literal[1] = 1
    experiment: str
    arm: Literal["local", "pooled", "fedavg"]
    local_silo: str | None = None
    seed: int = Field(ge=0)
    model: ModelCfg
    budget: BudgetCfg
    optim: OptimCfg
    loss: LossCfg
    augment: AugmentCfg
    eval: EvalCfg
    data: DataCfg
    fl: FLCfg
    io: IOCfg
    runtime: RuntimeCfg

    @model_validator(mode="after")
    def _arm_silo(self) -> TrainConfig:
        if self.arm == "local":
            if self.local_silo not in self.data.silos:
                raise ValueError("arm=local 은 data.silos 안의 local_silo 가 필요하다")
        elif self.local_silo is not None:
            raise ValueError("local_silo 는 arm=local 에서만 쓴다")
        if self.data.det_classes is not None and len(self.data.det_classes) != self.model.nc:
            raise ValueError("data.det_classes 의 개수와 model.nc 가 다르다")
        return self

    @property
    def train_silos(self) -> tuple[str, ...]:
        return (self.local_silo,) if self.arm == "local" else self.data.silos

    e02_augment: E02AugmentCfg | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, serialize):
        data = serialize(self)
        if self.e02_augment is None:
            data.pop("e02_augment", None)
        elif self.e02_augment.mosaic_off_scope == "run" and "e02_augment" in data:
            data["e02_augment"].pop("mosaic_off_scope", None)
        return data


class E02AugmentCfg(_Strict):
    mosaic: float = Field(ge=0, le=1)
    mosaic_off_epochs: int = Field(ge=0, le=200)
    vflip: float = Field(ge=0, le=1)
    mosaic_translate: float = Field(ge=0, lt=0.5)
    min_box_px: float = Field(gt=0)
    min_visible_fraction: float = Field(ge=0, le=1)
    mosaic_off_scope: Literal["run", "stage"] = "run"

    @model_validator(mode="after")
    def _mosaic_off_limit(self) -> E02AugmentCfg:
        if self.mosaic_off_scope == "stage" and self.mosaic_off_epochs > 100:
            raise ValueError("Per-stage mosaic-off epochs must be in [0, 100]")
        return self


TrainConfig.model_rebuild()


def load_config(paths: Sequence[Path | str], overrides: Sequence[str] = ()) -> TrainConfig:
    merged = OmegaConf.merge(*(OmegaConf.load(str(p)) for p in paths))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    return TrainConfig.model_validate(OmegaConf.to_container(merged, resolve=True))


def config_sha256(cfg: TrainConfig) -> str:
    return sha256_bytes(canonical_json(cfg.model_dump(mode="json")).encode("utf-8"))


def config_to_yaml(cfg: TrainConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.create(cfg.model_dump(mode="json")))

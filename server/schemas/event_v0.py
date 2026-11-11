"""검사 이벤트 스키마 v0 (nova508.inspection_event.v0) — 구현 규약 의 기계 판독본.

검증은 JSON 원문에 strict 모드로 한다: 문자열 숫자 · "true" 같은 문자열 bool · NaN/Inf ·
모르는 필드 · 오프셋 없는 시각을 거부한다. 클래스 맵과의 대조(class_index ↔ category_id) 는
서버에 등록된 맵이 필요하므로 여기서가 아니라 server.ingest 에서 한다.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "nova508.inspection_event.v0"
BBOX_TOLERANCE_PX = 0.5
# 수의 상한(1024d M6): 큰 수가 정규화 · SQLite INTEGER 에서 500 이 되지 않게 스키마 단계에서 422 로 거른다
MAX_INT32 = 2**31 - 1
MAX_PX = 100_000
MAX_MS = 1e9
MAX_DET = 100_000

Ident = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,64}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=128)]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]
Xywh = tuple[float, float, float, float]
Policy = Literal["full", "roi", "metadata"]
DataOrigin = Literal["synthetic", "aihub_71447", "own_capture"]
HoldReason = Literal["blur", "occlusion", "low_light", "low_confidence", "stream_lost", "other"]
ContentType = Literal["image/jpeg", "image/png", "image/webp"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Site(_Strict):
    site_id: Ident
    kind: Literal["virtual", "real"] = "virtual"


class Device(_Strict):
    device_id: Ident
    model: ShortText | None = None
    app_version: ShortText | None = None


class Capture(_Strict):
    captured_at: AwareDatetime
    # 1024b: 폰을 드론에 탑재해 비행 중 촬영(airborne) · 손에 들고 지상 촬영(handheld).
    # phone_camera · drone_stream 은 v0 호환으로 남긴다(지상 폰 수신 경로 없음 — v1 제거 제안).
    source: Literal["phone_camera_airborne", "phone_camera_handheld", "file_replay", "synthetic",
                    "phone_camera", "drone_stream"]
    project_id: Ident | None = None
    block_id: Ident | None = None
    zone_id: Ident
    frame_index: Annotated[int, Field(ge=0, le=MAX_INT32)] | None = None
    media_ref: ShortText | None = None
    source_ref: ShortText | None = None


class ImageRef(_Strict):
    sha256: Sha256Hex
    width: Annotated[int, Field(gt=0, le=MAX_PX)]
    height: Annotated[int, Field(gt=0, le=MAX_PX)]
    content_type: ContentType
    bytes: Annotated[int, Field(gt=0, le=MAX_INT32)]


class ModelRef(_Strict):
    model_id: ShortText
    model_version: ShortText
    artifact_sha256: Sha256Hex
    precision: Literal["fp32", "fp16", "int8"]
    input_size: tuple[Annotated[int, Field(gt=0, le=MAX_PX)], Annotated[int, Field(gt=0, le=MAX_PX)]]
    runtime: ShortText
    delegate: Literal["nnapi", "gpu", "cpu", "other"]
    class_map_version: ShortText


class Postprocess(_Strict):
    score_threshold: Unit
    nms_iou: Unit
    max_det: Annotated[int, Field(ge=1, le=MAX_DET)]


class Detection(_Strict):
    class_index: Annotated[int, Field(ge=0, le=MAX_DET)]
    category_id: Annotated[int, Field(ge=0, le=MAX_INT32)]
    score: Unit
    bbox_xywh: Xywh


class Hold(_Strict):
    flag: bool
    reasons: list[HoldReason] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reasons_match_flag(self):
        if not self.flag and self.reasons:
            raise ValueError("hold.flag=false 이면 reasons 는 비어 있어야 한다")
        if self.flag and not self.reasons:
            raise ValueError("hold.flag=true 이면 reasons 가 1개 이상이어야 한다")
        if len(set(self.reasons)) != len(self.reasons):
            raise ValueError("hold.reasons 에 중복이 있다")
        return self


class Upload(_Strict):
    role: Literal["full", "roi"]
    sha256: Sha256Hex
    bytes: Annotated[int, Field(gt=0, le=MAX_INT32)]
    detection_index: Annotated[int, Field(ge=0, le=MAX_DET)] | None = None
    crop_xywh: Xywh | None = None


class Transfer(_Strict):
    policy: Policy
    uploads: list[Upload] = Field(default_factory=list)


class DeviceTimings(_Strict):
    decode: Annotated[float, Field(ge=0, le=MAX_MS)] | None = None
    preprocess: Annotated[float, Field(ge=0, le=MAX_MS)] | None = None
    model: Annotated[float, Field(ge=0, le=MAX_MS)] | None = None
    postprocess: Annotated[float, Field(ge=0, le=MAX_MS)] | None = None


class Measurement(_Strict):
    session_id: Ident
    condition: Policy
    repeat: Annotated[int, Field(ge=1, le=10_000)]


class Delivery(_Strict):
    attempt: Annotated[int, Field(ge=1, le=MAX_INT32)]
    sent_at: AwareDatetime | None = None
    # 1024b: 셀룰러 실시간 전송 / 착륙 뒤 동기화. 시도마다 다를 수 있어 해시에서 뺀다(delivery 블록)
    mode: Literal["realtime", "post_landing_sync"] | None = None


def _check_box(box: Xywh, w: int, h: int, what: str) -> None:
    x, y, bw, bh = box
    t = BBOX_TOLERANCE_PX
    if bw <= 0 or bh <= 0:
        raise ValueError(f"{what}: 폭 · 높이는 0 보다 커야 한다")
    if x < -t or y < -t or x + bw > w + t or y + bh > h + t:
        raise ValueError(f"{what}: 이미지 경계({w}×{h}) 밖이다")


class InspectionEvent(_Strict):
    schema_version: Literal["nova508.inspection_event.v0"]
    event_id: str
    data_origin: DataOrigin
    site: Site
    device: Device
    capture: Capture
    image: ImageRef
    model: ModelRef
    postprocess: Postprocess
    detections: list[Detection]
    hold: Hold
    transfer: Transfer
    device_timings_ms: DeviceTimings | None = None
    measurement: Measurement | None = None
    delivery: Delivery

    @field_validator("event_id")
    @classmethod
    def _canonical_uuid(cls, v: str) -> str:
        try:
            canonical = str(uuid.UUID(v))
        except ValueError:
            raise ValueError("event_id 는 UUID 여야 한다") from None
        if canonical != v:
            raise ValueError("event_id 는 소문자 · 하이픈 정규형 UUID 여야 한다")
        return v

    @model_validator(mode="after")
    def _cross_field_rules(self):
        w, h = self.image.width, self.image.height
        if len(self.detections) > self.postprocess.max_det:
            raise ValueError("검출 수가 postprocess.max_det 를 넘는다")
        for i, d in enumerate(self.detections):
            _check_box(d.bbox_xywh, w, h, f"detections[{i}].bbox_xywh")
        ups = self.transfer.uploads
        policy = self.transfer.policy
        if policy == "metadata":
            if ups:
                raise ValueError("metadata 정책에는 uploads 가 없어야 한다")
        elif policy == "full":
            if len(ups) != 1 or ups[0].role != "full":
                raise ValueError("full 정책에는 role=full 업로드 1개만 있어야 한다")
            if ups[0].sha256 != self.image.sha256:
                raise ValueError("full 업로드의 sha256 은 image.sha256 과 같아야 한다")
        else:  # roi
            if any(u.role != "roi" for u in ups):
                raise ValueError("roi 정책에는 role=roi 업로드만 있어야 한다")
            idx = [u.detection_index for u in ups]
            if None in idx or sorted(idx) != list(range(len(self.detections))):
                raise ValueError("roi 정책에는 검출마다 detection_index 가 맞는 업로드 1개가 필요하다")
            for u in ups:
                if u.crop_xywh is not None:
                    _check_box(u.crop_xywh, w, h, f"uploads[{u.detection_index}].crop_xywh")
        if self.measurement is not None and self.measurement.condition != policy:
            raise ValueError("measurement.condition 은 transfer.policy 와 같아야 한다")
        return self


def parse_event(raw: bytes | str) -> InspectionEvent:
    """JSON 원문을 strict 모드로 검증한다. 실패하면 pydantic.ValidationError."""
    return InspectionEvent.model_validate_json(raw)

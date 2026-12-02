"""Approved v1 wire contract for inspection bundles and phone explanations."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from server.canonical import canonical_json

Category = Literal[302, 303]
CLASSES = ("302", "303")
BUNDLE_NAMESPACE = uuid5(NAMESPACE_URL, "urn:nova508:inspection-bundle:v1")
RFC3339 = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Short = Annotated[str, Field(min_length=1, max_length=256)]
Text = Annotated[str, Field(max_length=16000)]
Count = Annotated[int, Field(strict=True, ge=0, le=30_000_000)]
Score = Annotated[FiniteFloat, Field(strict=True, ge=0, le=1)]


def _uuid_text(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("UUID는 소문자 표준 문자열이어야 한다")
    return value


def _time_text(value):
    if not isinstance(value, str) or not RFC3339.fullmatch(value):
        raise ValueError("시각은 오프셋이 있는 RFC 3339 문자열이어야 한다")
    return value


UuidText = Annotated[UUID, BeforeValidator(_uuid_text)]
WallTime = Annotated[AwareDatetime, BeforeValidator(_time_text)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Box(Model):
    category: Category = Field(alias="class")
    score: Score
    xyxy_norm: tuple[Score, Score, Score, Score]

    @model_validator(mode="after")
    def positive_area(self) -> Self:
        x1, y1, x2, y2 = self.xyxy_norm
        if x1 >= x2 or y1 >= y2:
            raise ValueError("상자 넓이는 양수여야 한다")
        return self


class Frame(Model):
    event_id: UuidText
    frame_index: Annotated[int, Field(strict=True, ge=0)]
    frame_sha256: Sha
    wall: WallTime
    width: Annotated[int, Field(strict=True, gt=0, le=16384)]
    height: Annotated[int, Field(strict=True, gt=0, le=16384)]
    bytes: Annotated[int, Field(strict=True, gt=0)]
    boxes: list[Box] = Field(min_length=1, max_length=300)


class Quality(Model):
    end_reason: Short
    held_detection_frames: Count
    missing_photos: Count
    invalid_photos: Count
    photo_issue: Short | None


class Bundle(Model):
    schema_version: Literal["nova508.inspection_bundle.v1"]
    bundle_id: UuidText
    session_id: Annotated[str, Field(pattern=r"^\d{8}-\d{6}-[a-f0-9]{8}$")]
    start_wall: WallTime
    end_wall: WallTime
    time_basis: Literal["camera_pts_us", "elapsed_realtime_ns"]
    event_ids: list[UuidText] = Field(min_length=1, max_length=50_000)
    max_boxes_per_frame_by_class: dict[Literal["302", "303"], Count]
    cumulative_detections_by_class: dict[Literal["302", "303"], Count]
    detection_frames: Count
    max_score_by_class: dict[Literal["302", "303"], Score | None]
    representative_frames: list[Frame] = Field(max_length=3)
    capture_source: Literal["phone_camera_handheld", "phone_camera_airborne"]
    data_origin: Literal["own_capture"]
    model_id: Short
    model_sha: Sha
    class_map_version: Literal["e02-scratch-flaking-nc2-v1"]
    quality: Quality

    @model_validator(mode="after")
    def consistent(self) -> Self:
        event_order = {event_id: index for index, event_id in enumerate(self.event_ids)}
        if (len(event_order) != len(self.event_ids) or self.detection_frames != len(event_order)
                or self.bundle_id != uuid5(BUNDLE_NAMESPACE, f"{self.session_id}/{self.event_ids[0]}")):
            raise ValueError("묶음 ID 또는 검출 프레임 수가 일치하지 않는다")
        if self.quality.held_detection_frames > self.detection_frames:
            raise ValueError("판독 보류 프레임 수가 검출 프레임 수를 넘는다")
        frames = self.representative_frames
        positions = [event_order.get(frame.event_id, -1) for frame in frames]
        if (positions != sorted(set(positions)) or -1 in positions
                or len({frame.frame_sha256 for frame in frames}) != len(frames)
                or bool(frames) == bool(self.quality.photo_issue)):
            raise ValueError("대표 사진의 참조·순서 또는 누락 사유가 일치하지 않는다")
        counts, cumulative, scores = (self.max_boxes_per_frame_by_class,
                                      self.cumulative_detections_by_class, self.max_score_by_class)
        if any(set(values) != set(CLASSES) for values in (counts, cumulative, scores)):
            raise ValueError("개수와 최고 점수에는 302·303 키가 모두 필요하다")
        for category in CLASSES:
            peak, total, score = counts[category], cumulative[category], scores[category]
            frame_scores = [[b.score for b in frame.boxes if str(b.category) == category]
                            for frame in frames]
            if (not peak <= total <= peak * self.detection_frames or peak > 300
                    or (peak == 0) != (score is None)
                    or any(len(values) > peak or (values and max(values) > score)
                           for values in frame_scores)
                    or sum(map(len, frame_scores)) > total):
                raise ValueError("클래스별 개수·최고 점수와 대표 상자가 일치하지 않는다")
        if sum(cumulative.values()) < self.detection_frames:
            raise ValueError("검출 프레임마다 하나 이상의 상자가 필요하다")
        return self


class ReplaySource(Model):
    media: Literal["phone_dcim_mp4", "phone_dcim_jpeg"]
    original_path: Annotated[str, Field(max_length=4096)]
    original_sha256: Sha
    original_bytes: Annotated[int, Field(strict=True, gt=0)]
    captured_at: Short | None
    device_model: Short | None
    replayed_sha256: Sha
    transform: Literal["none", "exif_rotate+fit_long1280_even+2s_4fps_h264"]

    @field_validator("captured_at")
    @classmethod
    def capture_timestamp(cls, value: str | None) -> str | None:
        if value is not None:
            if re.fullmatch(r"\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}", value):
                datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
            elif RFC3339.fullmatch(value) or re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?", value
            ):
                datetime.fromisoformat(value)
            else:
                raise ValueError("촬영 시각의 형식이 올바르지 않다")
        return value

    @model_validator(mode="after")
    def consistent(self) -> Self:
        prefix = "/sdcard/DCIM/"
        path = self.original_path
        if (not path.startswith(prefix) or any(part in {"", ".", ".."} for part in
                                               path[len(prefix):].split("/"))
                or any(ord(ch) < 32 or ch == "\\" for ch in path)):
            raise ValueError("원본 경로는 /sdcard/DCIM 아래의 파일이어야 한다")
        suffix = PurePosixPath(path).suffix.lower()
        if self.media == "phone_dcim_mp4":
            if (suffix != ".mp4" or self.transform != "none"
                    or self.original_sha256 != self.replayed_sha256):
                raise ValueError("MP4 재생의 경로·변환·지문이 원본과 일치해야 한다")
        elif (suffix not in {".jpg", ".jpeg"} or not self.device_model
              or self.transform != "exif_rotate+fit_long1280_even+2s_4fps_h264"
              or self.original_sha256 == self.replayed_sha256):
            raise ValueError("JPEG 원본 모델·변환·지문을 확인해야 한다")
        return self


class ReplayBundle(Bundle):
    schema_version: Literal["nova508.inspection_bundle.v1.1"]
    capture_source: Literal["phone_dcim_replay"]
    time_basis: Literal["video_pts_us"]
    session_device_model: Short
    replay_source: ReplaySource

    @model_validator(mode="after")
    def replay_consistency(self) -> Self:
        source = self.replay_source
        if (not self.session_device_model.strip()
                or source.device_model is not None and source.device_model != self.session_device_model):
            raise ValueError("원본과 재분석 세션의 기기 모델이 다르다")
        if source.media == "phone_dcim_jpeg" and len(self.representative_frames) != 1:
            raise ValueError("JPEG 재분석 대표 사진은 한 장이어야 한다")
        return self


class Generator(Model):
    model_id: Short
    gguf_sha256: Sha
    sft_run_id: Short | None
    prompt_template_sha: Sha


class Citation(Model):
    entry_id: Sha
    doc_id: Short
    page: Short
    section: Short | None = None


class Candidate(Model):
    text: Text
    entry_id: Sha


class Explanation(Model):
    schema_version: Literal["nova508.bundle_explanation.v1"] = "nova508.bundle_explanation.v1"
    bundle_id: UuidText
    generator: Generator | None
    retrieved: list[Citation] = Field(max_length=64)
    text_summary: Text
    text_rationale: Text
    causes: list[Candidate] = Field(max_length=64)
    actions: list[Candidate] = Field(max_length=64)
    generated_at: WallTime
    latency_ms: Annotated[int, Field(strict=True, ge=0)]
    status: Literal["ok", "no_kb_hit", "failed"]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ids = {hit.entry_id for hit in self.retrieved}
        if len(ids) != len(self.retrieved) or any(
            candidate.entry_id not in ids for candidate in self.causes + self.actions
        ):
            raise ValueError("설명 후보의 검색 참조가 일치하지 않는다")
        if self.status == "ok" and (self.generator is None or not (self.causes or self.actions)):
            raise ValueError("완성된 설명의 생성 정보와 후보가 필요하다")
        if self.status != "ok" and (self.causes or self.actions):
            raise ValueError("설명 상태와 후보가 일치하지 않는다")
        if self.status == "no_kb_hit" and (ids or self.generator is None):
            raise ValueError("검색 결과 없음 상태와 검색 또는 생성 정보가 일치하지 않는다")
        return self


class Submission(Model):
    bundle: Bundle | ReplayBundle
    explanation: Explanation | None = None
    explanation_missing_reason: Short | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.explanation and self.explanation.bundle_id != self.bundle.bundle_id:
            raise ValueError("설명과 묶음의 ID가 일치하지 않는다")
        if bool(self.explanation) == bool(self.explanation_missing_reason):
            raise ValueError("설명 또는 설명 미완료 사유 하나가 필요하다")
        return self


class Commit(Model):
    manifest_sha256: Sha


def parse_submission(raw: bytes) -> Submission:
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("중복 JSON 키가 있다")
            out[key] = value
        return out

    body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    canonical_json(body)  # Check finite JSON numbers and UTF-8 scalar values.
    return Submission.model_validate(body)

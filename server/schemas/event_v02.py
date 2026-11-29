"""신규 사건 v0.2. 기존 v0 모델과 검증 의미는 수정하지 않는다."""
from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from server.schemas.event_v0 import Capture, Delivery, Hold, InspectionEvent

SCHEMA_VERSION = 'nova508.inspection_event.v0.2'
TIME_BASIS = {
    'phone_camera_handheld': 'camera_frame_received',
    'phone_camera_airborne': 'camera_frame_received',
    'file_replay': 'replay_frame_read',
    'synthetic': 'synthetic',
}


class CaptureV02(Capture):
    model_config = ConfigDict(json_schema_extra={'allOf': [
        {'if': {'properties': {'source': {'const': source}}, 'required': ['source']},
         'then': {'properties': {'time_basis': {'const': basis}}}}
        for source, basis in TIME_BASIS.items()]})
    source: Literal['phone_camera_handheld', 'phone_camera_airborne', 'file_replay', 'synthetic']
    time_basis: Literal['camera_frame_received', 'replay_frame_read', 'synthetic']

    @model_validator(mode='after')
    def _source_matches_time_basis(self):
        if self.time_basis != TIME_BASIS[self.source]:
            raise ValueError('capture.source 와 time_basis 가 일치하지 않는다')
        return self


class HoldV02(Hold):
    model_config = ConfigDict(json_schema_extra={
        'if': {'properties': {'flag': {'const': True}}, 'required': ['flag']},
        'then': {'required': ['reasons'], 'properties': {'reasons': {'minItems': 1}}},
        'else': {'properties': {'reasons': {'maxItems': 0}}},
    })
    reasons: list[Literal['blur', 'occlusion', 'low_light', 'low_confidence', 'stream_lost',
                          'other', 'overexposed', 'camera_error']] = Field(
                              default_factory=list, json_schema_extra={'uniqueItems': True})


class DeliveryV02(Delivery):
    mode: Literal['realtime', 'post_landing_sync']


class InspectionEventV02(InspectionEvent):
    schema_version: Literal['nova508.inspection_event.v0.2']
    capture: CaptureV02
    hold: HoldV02
    delivery: DeliveryV02

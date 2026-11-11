"""검사 이벤트 스키마 v0 — 유효 · 무효 예제와 JSON Schema 내보내기 일치."""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from server.schemas import export
from server.schemas.event_v0 import SCHEMA_VERSION, parse_event
from server.tools.synth_events import make_event


def _raw(ev: dict) -> bytes:
    return json.dumps(ev).encode()


@pytest.mark.parametrize("policy", ["full", "roi", "metadata"])
@pytest.mark.parametrize("n_det", [0, 1, 3])
def test_synthetic_events_are_valid(policy, n_det):
    ev = make_event(seed=1, index=n_det, policy=policy, n_det=n_det).event
    parsed = parse_event(_raw(ev))
    assert parsed.schema_version == SCHEMA_VERSION
    assert len(parsed.detections) == n_det


def test_hold_event_is_valid():
    ev = make_event(seed=1, policy="metadata", n_det=1, hold=True).event
    assert parse_event(_raw(ev)).hold.flag is True


@pytest.mark.parametrize("source", ["phone_camera_airborne", "phone_camera_handheld",
                                    "file_replay", "synthetic"])
def test_capture_sources_1024b(source):
    """1024b: 드론 탑재 폰 촬영 · 손에 든 지상 촬영을 구분한다."""
    ev = copy.deepcopy(make_event(seed=1, policy="metadata", n_det=0).event)
    ev["capture"]["source"] = source
    assert parse_event(_raw(ev)).capture.source == source


@pytest.mark.parametrize("mode", ["realtime", "post_landing_sync", None])
def test_delivery_mode_values(mode):
    ev = copy.deepcopy(make_event(seed=1, policy="metadata", n_det=0).event)
    ev["delivery"]["mode"] = mode
    assert parse_event(_raw(ev)).delivery.mode == mode


def _set(path: str, value):
    def mutate(ev):
        cur = ev
        keys = path.split(".")
        for k in keys[:-1]:
            cur = cur[int(k)] if k.isdigit() else cur[k]
        last = keys[-1]
        if last.isdigit():
            cur[int(last)] = value
        else:
            cur[last] = value
        return ev

    return mutate


def _drop(path: str):
    def mutate(ev):
        cur = ev
        keys = path.split(".")
        for k in keys[:-1]:
            cur = cur[k]
        del cur[keys[-1]]
        return ev

    return mutate


INVALID = {
    "schema_version": _set("schema_version", "nova508.inspection_event.v1"),
    "event_id_upper": lambda ev: _set("event_id", ev["event_id"].upper())(ev),
    "event_id_not_uuid": _set("event_id", "not-a-uuid"),
    "unknown_top_field": _set("extra_field", 1),
    "naive_captured_at": _set("capture.captured_at", "2026-11-20T14:03:12.481"),
    "bad_source": _set("capture.source", "satellite"),
    "zone_missing": _drop("capture.zone_id"),
    "site_id_chars": _set("site.site_id", "silo 1"),
    "score_gt_1": _set("detections.0.score", 1.5),
    "score_string": _set("detections.0.score", "0.5"),
    "bbox_zero_w": _set("detections.0.bbox_xywh", [10.0, 10.0, 0.0, 5.0]),
    "bbox_out_of_image": _set("detections.0.bbox_xywh", [300.0, 10.0, 100.0, 5.0]),
    "bbox_negative_x": _set("detections.0.bbox_xywh", [-3.0, 10.0, 5.0, 5.0]),
    "bbox_len_3": _set("detections.0.bbox_xywh", [1.0, 1.0, 1.0]),
    "hold_reasons_without_flag": _set("hold", {"flag": False, "reasons": ["blur"]}),
    "hold_flag_without_reason": _set("hold", {"flag": True, "reasons": []}),
    "hold_flag_not_bool": _set("hold", {"flag": "true", "reasons": ["blur"]}),
    "metadata_with_upload": _set(
        "transfer.uploads", [{"role": "full", "sha256": "0" * 64, "bytes": 10}]
    ),
    "measurement_condition_mismatch": _set(
        "measurement", {"session_id": "s1", "condition": "full", "repeat": 1}
    ),
    "max_det_exceeded": _set("postprocess.max_det", 1),
    "delivery_missing": _drop("delivery"),
    "attempt_zero": _set("delivery.attempt", 0),
    "delivery_mode_unknown": _set("delivery.mode", "wifi"),
    "class_map_version_int": _set("model.class_map_version", 0),
}


@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_examples_rejected(name):
    ev = copy.deepcopy(make_event(seed=2, policy="metadata", n_det=2).event)
    INVALID[name](ev)
    with pytest.raises(ValidationError):
        parse_event(_raw(ev))


def test_nan_rejected():
    ev = copy.deepcopy(make_event(seed=2, policy="metadata", n_det=1).event)
    ev["detections"][0]["score"] = float("nan")
    raw = json.dumps(ev).encode()  # 파이썬 json 은 NaN 토큰을 그대로 쓴다
    assert b"NaN" in raw
    with pytest.raises(ValidationError):
        parse_event(raw)


def test_full_policy_rules():
    ev = make_event(seed=3, policy="full", n_det=1).event
    bad = copy.deepcopy(ev)
    bad["transfer"]["uploads"] = []
    with pytest.raises(ValidationError):
        parse_event(_raw(bad))
    bad = copy.deepcopy(ev)
    bad["transfer"]["uploads"][0]["sha256"] = "f" * 64  # 원본 지문과 다름
    with pytest.raises(ValidationError):
        parse_event(_raw(bad))


def test_roi_policy_rules():
    ev = make_event(seed=4, policy="roi", n_det=2).event
    assert [u["detection_index"] for u in ev["transfer"]["uploads"]] == [0, 1]
    missing = copy.deepcopy(ev)
    missing["transfer"]["uploads"] = missing["transfer"]["uploads"][:1]
    with pytest.raises(ValidationError):
        parse_event(_raw(missing))
    with_full = copy.deepcopy(ev)
    with_full["transfer"]["uploads"].append(
        {"role": "full", "sha256": ev["image"]["sha256"], "bytes": ev["image"]["bytes"]}
    )
    with pytest.raises(ValidationError):
        parse_event(_raw(with_full))
    dup = copy.deepcopy(ev)
    dup["transfer"]["uploads"][1]["detection_index"] = 0
    with pytest.raises(ValidationError):
        parse_event(_raw(dup))


def test_exported_json_schema_is_current():
    """저장소의 JSON Schema 파일(모바일 검토용 계약 사본) 이 Pydantic 모델과 같아야 한다."""
    assert export.SCHEMA_PATH.read_text(encoding="utf-8") == export.schema_json_text()


@pytest.mark.parametrize("path,value", [
    ("device_timings_ms", {"decode": None, "preprocess": None, "model": 1e30, "postprocess": None}),
    ("image.width", 10**9),
    ("detections.0.category_id", 10**30),
    ("detections.0.class_index", 10**12),
    ("delivery.attempt", 10**30),
    ("postprocess.max_det", 10**9),
    ("capture.frame_index", 10**30),
])
def test_out_of_range_numbers_rejected(path, value):
    """1024d M6: 스키마가 허용한 큰 수가 정규화(Decimal) · SQLite INTEGER 에서 500 이 되지 않게 범위를 둔다."""
    ev = copy.deepcopy(make_event(seed=5, policy="metadata", n_det=1).event)
    _set(path, value)(ev)
    with pytest.raises(ValidationError):
        parse_event(_raw(ev))

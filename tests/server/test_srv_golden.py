"""골든 이벤트(X1) — 학습 의 golden_detections 를 담은 이벤트가 식별자 4요소 · 검출을 보존하는지."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from srv_helpers import AUTH

from server.canonical import body_digest
from server.config import SYNTH_CMAP_PATH
from server.schemas.event_v0 import parse_event
from server.tools import golden

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_stand_in_builds_committed_golden_event_bytes():
    built = golden.golden_event_text(golden.load_detections(golden.STAND_IN_PATH))
    assert built == golden.GOLDEN_EVENT_PATH.read_text(encoding="utf-8")


def test_golden_event_validates_and_preserves_identity():
    dets = golden.load_detections(golden.STAND_IN_PATH)
    ev = parse_event(golden.GOLDEN_EVENT_PATH.read_bytes())
    m = ev.model
    assert (m.model_id, m.model_version, m.artifact_sha256, m.class_map_version) == (
        dets["model"]["model_id"], dets["model"]["model_version"],
        dets["model"]["artifact_sha256"], dets["model"]["class_map_version"])
    norm, _ = body_digest(ev)
    assert norm["detections"] == dets["detections"]
    assert ev.image.width == dets["image"]["width"] and ev.image.height == dets["image"]["height"]


def test_golden_event_hash_is_recorded():
    meta = json.loads(golden.GOLDEN_META_PATH.read_text(encoding="utf-8"))
    _, sha = body_digest(parse_event(golden.GOLDEN_EVENT_PATH.read_bytes()))
    assert meta["body_sha256"] == sha
    assert meta["source"] == "stand_in"


def test_b_golden_round_trip(make_client):
    """1026a: 학습 의 실제 golden(cases[].expected_record) 을 모든 case 순회해 이벤트로 담고 서버에 넣은 뒤
    저장된 검출이 expected_record 와 같은지(precision 별 허용오차) 확인한다. 클래스 맵은 데이터 형식의 합성
    사본 fixture(golden-cmap-v0) — 데이터 의 실제 맵 병합 여부와 상관없이 실행된다."""
    b_path = golden.find_b_golden()
    if b_path is None:
        pytest.skip("학습 모듈 golden_detections_v0.json 없음")
    cases = golden.load_cases(b_path)
    assert len(cases) >= 1 and any(not c["detections"] for c in cases)  # 빈 case 포함
    c = make_client(class_map_paths=(SYNTH_CMAP_PATH, FIXTURES / "golden_cmap_v0.yaml"))
    for case in cases:
        ev = golden.build_golden_event(case)
        r = c.post("/api/v1/events", content=json.dumps(ev).encode(), headers=AUTH)
        assert r.status_code == 201, (case["name"], r.text)
        stored = c.get(f"/api/v1/events/{ev['event_id']}").json()["event"]
        m = stored["model"]
        assert (m["model_id"], m["model_version"], m["artifact_sha256"], m["class_map_version"],
                m["precision"]) == tuple(case["model"][k] for k in (
                    "model_id", "model_version", "artifact_sha256", "class_map_version", "precision"))
        assert [stored["image"]["width"], stored["image"]["height"]] == case["image_wh"]
        golden.assert_detections_match(case["detections"], stored["detections"],
                                       case["model"]["precision"])


def test_b_format_inconsistency_reported(tmp_path):
    """case 의 식별자와 expected_record 가 어긋나면 학습 파일을 고치지 않고 오류로 보고한다."""
    doc = {"model_io_version": "nova508.model_io/v0", "cases": [{
        "name": "x", "image_wh": [100, 50], "input_wh": [64, 64],
        "identifiers": {"model_id": "m", "model_version": "v", "artifact_sha256": "a" * 64},
        "class_map_version": "golden-cmap-v0", "precision": "fp32",
        "postprocess": {"mode": "deploy", "conf": 0.25, "iou": 0.7, "max_det": 100},
        "expected_record": {"model_id": "m", "model_version": "OTHER", "artifact_sha256": "a" * 64,
                            "class_map_version": "golden-cmap-v0", "precision": "fp32",
                            "image_wh": [100, 50], "input_wh": [64, 64],
                            "postprocess": {"mode": "deploy", "conf": 0.25, "iou": 0.7,
                                            "max_det": 100},
                            "detections": []}}]}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="model_version"):
        golden.load_cases(p)


@pytest.mark.parametrize("precision,delta,ok", [
    ("fp32", 0.0, True), ("fp32", 0.002, False),
    ("fp16", 0.5, True), ("fp16", 20.0, False),
    ("int8", 15.0, True), ("int8", 200.0, False),
])
def test_precision_tolerance(precision, delta, ok):
    exp = [{"class_index": 0, "category_id": 202, "score": 0.9,
            "bbox_xywh": [1000.0, 500.0, 200.0, 100.0]}]
    got = [{**exp[0], "bbox_xywh": [1000.0 + delta, 500.0, 200.0, 100.0]}]
    if ok:
        golden.assert_detections_match(exp, got, precision)
    else:
        with pytest.raises(AssertionError):
            golden.assert_detections_match(exp, got, precision)

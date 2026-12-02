from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing

import pytest
from test_srv_report_bundles import (
    AUTH,
    bundle_paths,
    client_for,
    report6_config,
    fixture_bundle,
    raw_manifest,
    replay_fixture,
)

from server.tools.report_field_check import FIELDS, check, main

HANDHELD = "phone_camera_handheld"
AIRBORNE = "phone_camera_airborne"


def _receive(config, payload, photo, sha, monkeypatch):
    client, _ = client_for(config, start=True)
    service = client.app.state.services.bundles
    monkeypatch.setattr(service, "start", lambda: None)
    uri, report_uri = bundle_paths(payload)
    with client:
        staged = client.put(uri + "/manifest", content=raw_manifest(payload), headers=AUTH)
        assert staged.status_code == 201, staged.text
        assert client.put(f"{uri}/frames/{sha}", content=photo,
                          headers={**AUTH, "content-type": "image/jpeg"}).status_code == 201
        assert client.post(uri + "/commit", headers=AUTH, json={
            "manifest_sha256": staged.json()["manifest_sha256"],
        }).status_code == 200
        service.run_once()
        page = client.get(report_uri)
        assert page.status_code == 200
        assert "한 화면 최대 2개" in page.text and sha in page.text
        return page.text


def _phone_snapshot(root, bundle, photo, sha, *, scenario):
    sid = bundle["session_id"]
    session = root / "sessions" / sid
    (session / "frames").mkdir(parents=True)
    source = AIRBORNE if scenario == "source" else bundle["capture_source"]
    capture = {"kind": "camera", "capture_source": source}
    if source == "phone_dcim_replay":
        source = "file_replay"
        replay = bundle["replay_source"]
        capture = {"kind": "own_camera_video", "capture_source": source,
                   "source_media": replay["media"], "replay_source": replay}
    header = {"session_id": sid, "config": {"data_origin": "own_capture", "detector": "model"},
              "device": {"is_emulator": False}, "input": capture}
    if scenario == "synthetic":
        header["config"]["data_origin"] = "synthetic"
    if scenario == "test":
        header["is_test"] = True
    (session / "header.json").write_text(json.dumps(header), encoding="utf-8")
    (session / "frames" / f"{sha}.jpg").write_bytes(photo)
    # The drawing log is deliberately empty. The queue has the original detections.
    (session / "frames.jsonl").write_text(
        "".join(json.dumps({"i": i, "src": {"w": 32, "h": 24}, "dets": []}) + "\n"
                for i in (0, 50)), encoding="utf-8",
    )
    first, second = [302, 302, 303], [302, 303]
    if scenario == "types":
        first, second = [302, 302], [302]
    if scenario == "counts":
        first.append(302)
    with closing(sqlite3.connect(root / "event_queue.db")) as conn, conn:
        conn.execute("CREATE TABLE events(event_id TEXT PRIMARY KEY, session_id TEXT, body TEXT)")
        for eid, index, digest, categories in zip(
            bundle["event_ids"], (0, 50), ("a" * 64, sha), (first, second), strict=True,
        ):
            body = {
                "schema_version": "nova508.inspection_event.v0.2",
                "event_id": eid, "data_origin": "own_capture",
                "capture": {"frame_index": index, "media_ref": sid, "source": source},
                "image": {"sha256": digest, "width": 32, "height": 24},
                "detections": [{"category_id": category, "class_index": category - 302}
                               for category in categories],
            }
            conn.execute("INSERT INTO events VALUES (?, ?, ?)", (eid, sid, json.dumps(body)))
    if scenario == "replay":
        with closing(sqlite3.connect(root / "event_queue.db")) as conn:
            export = "\n".join(body for body, in conn.execute("SELECT body FROM events"))
        (session / "events.jsonl").write_text(export + "\n", encoding="utf-8")
        (root / "event_queue.db").unlink()
    return session


@pytest.mark.parametrize(("scenario", "expected"), [
    ("match", set()),
    ("types", {"defect_types", "max_boxes_per_frame"}),
    ("counts", {"max_boxes_per_frame"}),
    ("photo", {"photos"}),
    ("phone_photo", {"photos"}),
    ("source", {"source"}),
    ("airborne", set()),
    ("replay", set()),
])
def test_report_field_check(make_config, tmp_path, monkeypatch, scenario, expected):
    cfg = report6_config(make_config, tmp_path)
    payload, photo, sha = replay_fixture("jpeg") if scenario == "replay" else fixture_bundle()
    bundle = payload["bundle"]
    if scenario == "airborne":
        bundle["capture_source"] = AIRBORNE
    page = _receive(cfg, payload, photo, sha, monkeypatch)
    labels = {HANDHELD: "손에 든 폰으로 촬영", AIRBORNE: "드론에 단 폰으로 촬영",
              "phone_dcim_replay": "사진을 폰 앱에서 다시 분석"}
    assert labels[bundle["capture_source"]] in page
    root = tmp_path / "phone"
    session = _phone_snapshot(root, bundle, photo, sha, scenario=scenario)
    if scenario == "photo":
        (cfg.state_dir / "report6" / bundle["bundle_id"] / f"{sha}.jpg").write_bytes(b"swapped")
    if scenario == "phone_photo":
        (session / "frames" / f"{sha}.jpg").write_bytes(b"swapped")
    result = check([cfg.state_dir], [root])
    item, = result["bundles"]
    assert item["bundle_id"] == bundle["bundle_id"]
    assert {field for field, value in item["fields"].items() if value["status"] == "mismatch"} == expected
    assert item["match"] == (not expected)
    assert result["excluded"] == result["input_errors"] == []
    assert result["summary"]["field_mismatches"] == {field: int(field in expected) for field in FIELDS}
    assert result["summary"]["accuracy"] == int(not expected)
    assert result["summary"]["target_met"] is (not expected)


@pytest.mark.parametrize(("scenario", "reason"), [
    ("synthetic", "phone_marked_synthetic"), ("test", "phone_marked_test"),
])
def test_report_field_check_excludes_explicit_phone_marks(
    make_config, tmp_path, monkeypatch, scenario, reason,
):
    cfg = report6_config(make_config, tmp_path)
    payload, photo, sha = fixture_bundle()
    _receive(cfg, payload, photo, sha, monkeypatch)
    root = tmp_path / "phone"
    _phone_snapshot(root, payload["bundle"], photo, sha, scenario=scenario)
    result = check([cfg.state_dir], [root])
    assert result["bundles"] == []
    assert result["excluded"] == [
        {"store": 1, "bundle_id": payload["bundle"]["bundle_id"], "reason": reason},
    ]
    assert result["summary"]["checked"] == 0
    assert result["summary"]["accuracy"] is result["summary"]["target_met"] is None


def test_missing_evidence_does_not_remove_receipt(make_config, tmp_path, monkeypatch, capsys):
    cfg = report6_config(make_config, tmp_path)
    payload, photo, sha = fixture_bundle()
    _receive(cfg, payload, photo, sha, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["report_field_check", "--state", str(cfg.state_dir)])
    assert main() == 1
    output = capsys.readouterr().out
    result = json.loads(output)
    assert str(tmp_path) not in output and sha not in output
    assert result["summary"]["checked"] == 1
    assert result["summary"]["complete"] is False
    assert result["summary"]["accuracy"] is result["summary"]["target_met"] is None
    assert result["summary"]["field_unverifiable"] == dict.fromkeys(FIELDS, 1)
    assert result["excluded"] == []

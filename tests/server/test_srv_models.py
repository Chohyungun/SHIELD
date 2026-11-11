"""모델 등록 · 현재 배포 모델 지정(장면 ⑤ 의 서버 쪽 바탕)."""

from __future__ import annotations

import copy
import hashlib

from srv_helpers import AUTH, post_event

from server.tools.synth_events import SYNTH_MODEL, make_event

NEW_MODEL = {**SYNTH_MODEL, "model_version": "0.0.1-fedavg-r20",
             "artifact_sha256": hashlib.sha256(b"det-synth/0.0.1").hexdigest()}


def _register(client, m, **extra):
    return client.post("/api/v1/models", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "class_map_version": m["class_map_version"],
        "precision": m["precision"], **extra})


def _deploy(client, m, set_by="운영자"):
    return client.put("/api/v1/models/current", headers=AUTH, json={
        "model_id": m["model_id"], "model_version": m["model_version"],
        "artifact_sha256": m["artifact_sha256"], "set_by": set_by, "note": "검증 뒤 교체"})


def test_register_and_list(client):
    assert _register(client, SYNTH_MODEL).status_code == 201
    assert _register(client, SYNTH_MODEL).status_code == 200
    items = client.get("/api/v1/models").json()["models"]
    assert len(items) == 1 and items[0]["model_version"] == "0.0.0-rand"


def test_current_none_then_set(client):
    r = client.get("/api/v1/models/current")
    assert r.status_code == 404 and r.json()["status"] == "none"
    r = _deploy(client, SYNTH_MODEL)
    assert r.status_code == 422 and r.json()["error"]["code"] == "model_not_registered"
    _register(client, SYNTH_MODEL)
    r = _deploy(client, SYNTH_MODEL)
    assert r.status_code == 200
    cur = client.get("/api/v1/models/current").json()["current"]
    assert cur["model_version"] == "0.0.0-rand" and cur["set_by"] == "운영자"


def test_model_status_after_switch(client):
    """장면 ⑤: 모델 교체 전 이벤트는 stale, 뒤 이벤트는 current."""
    _register(client, SYNTH_MODEL)
    _register(client, NEW_MODEL)
    _deploy(client, SYNTH_MODEL)
    old = make_event(seed=110, policy="metadata", n_det=1).event
    post_event(client, old)
    _deploy(client, NEW_MODEL)
    new = copy.deepcopy(make_event(seed=110, index=1, policy="metadata", n_det=1).event)
    new["model"] = dict(NEW_MODEL)
    post_event(client, new)
    by_id = {x["event_id"]: x for x in client.get("/api/v1/events").json()["items"]}
    assert by_id[old["event_id"]]["model_status"] == "stale"
    assert by_id[new["event_id"]]["model_status"] == "current"
    stale = client.get("/api/v1/events", params={"model_status": "stale"}).json()["items"]
    assert [x["event_id"] for x in stale] == [old["event_id"]]
    hist = client.get("/api/v1/models").json()["deployments"]
    assert [d["model_version"] for d in hist] == ["0.0.0-rand", "0.0.1-fedavg-r20"]
    counts = {m["model_version"]: m["event_count"] for m in client.get("/api/v1/models").json()["models"]}
    assert counts == {"0.0.0-rand": 1, "0.0.1-fedavg-r20": 1}


def test_model_write_needs_token(client):
    r = client.post("/api/v1/models", json={"model_id": "x"})
    assert r.status_code == 401
    r = client.put("/api/v1/models/current", json={})
    assert r.status_code == 401


def test_model_validation_422(client):
    r = client.post("/api/v1/models", headers=AUTH, json={"model_id": "x", "model_version": "y",
                    "artifact_sha256": "not-hex", "class_map_version": "synth-cmap-0"})
    assert r.status_code == 422

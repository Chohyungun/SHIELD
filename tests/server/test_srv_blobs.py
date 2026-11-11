"""blob(이미지 · ROI) 내용 주소 저장 — 해시 검증, origin fail-closed, 이벤트와의 순서."""

from __future__ import annotations

import hashlib

from sqlalchemy import select
from srv_helpers import AUTH, post_event, put_blob

from server import db
from server.tools.synth_events import make_event


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _blob_status(client, event_id):
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        return conn.execute(
            select(db.events.c.blob_status).where(db.events.c.event_id == event_id)
        ).scalar_one()


def test_put_head_get_roundtrip(client):
    data = b"\x89PNG fake bytes for test"
    sha = _sha(data)
    assert client.head(f"/api/v1/blobs/{sha}").status_code == 404
    r = put_blob(client, sha, data)
    assert r.status_code == 201 and r.json() == {"status": "created", "sha256": sha,
                                                 "bytes": len(data)}
    assert client.head(f"/api/v1/blobs/{sha}").status_code == 200
    g = client.get(f"/api/v1/blobs/{sha}")
    assert g.status_code == 200 and g.content == data
    assert g.headers["content-type"] == "image/png"
    assert g.headers["x-content-type-options"] == "nosniff"
    stored = client.app.state.services.config.state_dir / "blobs" / sha[:2] / sha
    assert stored.read_bytes() == data


def test_put_existing_reads_and_records_bytes(client):
    data = b"same image bytes" * 10
    sha = _sha(data)
    assert put_blob(client, sha, data).status_code == 201
    r = put_blob(client, sha, data)
    assert r.status_code == 200 and r.json()["status"] == "exists"
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        rows = conn.execute(
            select(db.ingest_requests).where(db.ingest_requests.c.blob_sha256 == sha)
        ).all()
    assert [x.logical_payload_bytes for x in rows] == [len(data), len(data)]


def test_hash_mismatch_422(client):
    data = b"abc"
    r = put_blob(client, "0" * 64, data)
    assert r.status_code == 422 and r.json()["error"]["code"] == "hash_mismatch"
    assert client.head(f"/api/v1/blobs/{'0' * 64}").status_code == 404


def test_bad_sha_path_422(client):
    r = client.put("/api/v1/blobs/../../etc", content=b"x", headers=AUTH)
    assert r.status_code in (404, 422)
    r = put_blob(client, "A" * 64, b"x")
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_sha256"


def test_origin_header_fail_closed(client):
    data = b"img"
    sha = _sha(data)
    r = client.put(f"/api/v1/blobs/{sha}", content=data,
                   headers={**AUTH, "Content-Type": "image/png"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "real_data_not_approved"
    r = put_blob(client, sha, data, headers={"X-Nova508-Data-Origin": "aihub_71447"})
    assert r.status_code == 403


def test_content_type_415_and_size_413(make_client):
    c = make_client(max_blob_bytes=8)
    data = b"12345"
    r = put_blob(c, _sha(data), data, content_type="text/plain")
    assert r.status_code == 415
    big = b"123456789"
    r = put_blob(c, _sha(big), big)
    assert r.status_code == 413


def test_put_requires_token(client):
    data = b"img"
    r = client.put(f"/api/v1/blobs/{_sha(data)}", content=data,
                   headers={"Content-Type": "image/png", "X-Nova508-Data-Origin": "synthetic"})
    assert r.status_code == 401


def test_event_first_then_blob_completes(client):
    se = make_event(seed=50, policy="full", n_det=1)
    assert post_event(client, se.event).status_code == 201
    assert _blob_status(client, se.event["event_id"]) == "pending"
    for sha, (data, ctype) in se.blobs.items():
        assert put_blob(client, sha, data, content_type=ctype).status_code == 201
    assert _blob_status(client, se.event["event_id"]) == "complete"


def test_roi_partial_then_complete(client):
    se = make_event(seed=51, policy="roi", n_det=2)
    assert len(se.blobs) == 2
    assert post_event(client, se.event).status_code == 201
    items = list(se.blobs.items())
    put_blob(client, items[0][0], items[0][1][0], content_type=items[0][1][1])
    assert _blob_status(client, se.event["event_id"]) == "pending"
    put_blob(client, items[1][0], items[1][1][0], content_type=items[1][1][1])
    assert _blob_status(client, se.event["event_id"]) == "complete"


def test_blob_first_then_event_complete_and_metadata_none(client):
    se = make_event(seed=52, policy="full", n_det=0)
    for sha, (data, ctype) in se.blobs.items():
        put_blob(client, sha, data, content_type=ctype)
    post_event(client, se.event)
    assert _blob_status(client, se.event["event_id"]) == "complete"
    meta = make_event(seed=52, index=1, policy="metadata", n_det=1)
    assert meta.blobs == {}
    post_event(client, meta.event)
    assert _blob_status(client, meta.event["event_id"]) == "none"

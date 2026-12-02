"""서버 시험의 공용 요청 도우미."""

from __future__ import annotations

import json

TOKEN = "test-ingest-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SYNTH = {"X-Nova508-Data-Origin": "synthetic"}
ORIGIN = {"Origin": "http://testserver"}


def body(event: dict) -> bytes:
    return json.dumps(event, ensure_ascii=False).encode("utf-8")


def post_event(client, event: dict, headers=None):
    return client.post(
        "/api/v1/events",
        content=body(event),
        headers={**AUTH, "Content-Type": "application/json", **(headers or {})},
    )


def put_blob(client, sha: str, data: bytes, content_type="image/png", headers=None):
    return client.put(
        f"/api/v1/blobs/{sha}",
        content=data,
        headers={**AUTH, **SYNTH, "Content-Type": content_type, **(headers or {})},
    )

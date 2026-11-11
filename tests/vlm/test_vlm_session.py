import json

import pytest
from vlm_fakes import FakeResponse, FakeSession, rate_403

from vlm.errors import error_details, full_traceback
from vlm.session import ReadOnlySession, classify

URL = "https://www.googleapis.com/drive/v3/files"


def test_request_get_is_allowed_and_recorded():
    raw = FakeSession(lambda m, u, k: FakeResponse(200, b"{}"))
    ro = ReadOnlySession(raw)
    assert ro.request("get", URL + "/abc", params={"fields": "id"}).status_code == 200
    assert ro.get(URL, params={"q": "x"}).status_code == 200
    assert [c[0] for c in raw.calls] == ["GET", "GET"]
    assert ro.recorder.summary()["status"] == {"list:200": 1, "meta:200": 1}


@pytest.mark.parametrize("verb", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_write_verbs_refused_before_network(verb):
    raw = FakeSession()
    ro = ReadOnlySession(raw)
    with pytest.raises(PermissionError):
        ro.request(verb, URL)
    with pytest.raises(PermissionError):
        getattr(ro, verb.lower())(URL)
    assert raw.calls == []


def test_rate_limit_retried_with_backoff_then_success():
    replies = [FakeResponse(429), rate_403(), FakeResponse(200, b"ok")]
    sleeps = []
    ro = ReadOnlySession(FakeSession(lambda m, u, k: replies.pop(0)), sleep=sleeps.append)
    assert ro.get(URL + "/x", params={"alt": "media"}).content == b"ok"
    assert sleeps == [2.0, 4.0]
    s = ro.recorder.summary()
    assert s["rate_retries"] == 2 and s["rate_limited"] == {"media:http_429": 1, "media:userRateLimitExceeded": 1}


def test_permission_403_not_retried_and_body_still_readable():
    body = json.dumps({"error": {"errors": [{"reason": "insufficientFilePermissions"}]}}).encode()
    raw = FakeSession(lambda m, u, k: FakeResponse(403, body))
    ro = ReadOnlySession(raw, sleep=lambda s: pytest.fail("no sleep"))
    response = ro.get(URL + "/x")
    assert response.status_code == 403 and b"insufficient" in b"".join(response.iter_content())
    assert len(raw.calls) == 1


def test_rate_limit_retries_are_bounded():
    raw = FakeSession(lambda m, u, k: FakeResponse(429))
    ro = ReadOnlySession(raw, sleep=lambda s: None, max_rate_retries=3)
    assert ro.get(URL).status_code == 429
    assert len(raw.calls) == 4


def test_classify():
    assert classify(URL) == "list"
    assert classify(URL + "/id", {"alt": "media"}) == "media"
    assert classify(URL + "/id") == "meta"
    assert classify("https://example.org/") == "other"


def test_error_details_hide_message_after_key():
    secret = "sk-test-secret-value"
    try:
        raise RuntimeError("boom " + secret)
    except RuntimeError as error:
        before = error_details(error, key_present=False, secrets=(secret,))
        after = error_details(error, key_present=True, category="provider_or_transport_no_retry")
        tb_after = full_traceback(error, key_present=True)
    assert before["error_message"] == "boom [redacted]" and before["error_frame"].startswith("test_vlm_session.py:")
    assert secret not in json.dumps(before)
    assert after == {"error_type": "RuntimeError", "error_category": "provider_or_transport_no_retry"}
    assert tb_after is None


def test_identity_encoding_added_only_when_absent():
    raw = FakeSession(lambda m, u, k: FakeResponse(200, b"{}"))
    ro = ReadOnlySession(raw, identity_encoding=True)
    ro.get(URL + "/x", params={"alt": "media"})
    ro.get(URL + "/x", headers={"Range": "bytes=0-1", "accept-encoding": "gzip"})
    assert raw.calls[0][2]["headers"] == {"Accept-Encoding": "identity"}
    assert raw.calls[1][2]["headers"] == {"Range": "bytes=0-1", "accept-encoding": "gzip"}
    plain = ReadOnlySession(raw)
    plain.get(URL)
    assert "headers" not in raw.calls[2][2]

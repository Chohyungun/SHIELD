"""Shared fakes for tests/vlm (no network, no real data)."""
import json


class FakeResponse:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.closed = False

    @property
    def content(self):
        return self._body

    def json(self):
        return json.loads(self._body)

    def iter_content(self, size=65536):
        for i in range(0, len(self._body), size):
            yield self._body[i:i + size]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeSession:
    """Records every call; ``handler(method, url, kwargs) -> FakeResponse``."""

    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or (lambda m, u, k: FakeResponse(200, b"{}"))

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, *a, **k):
        raise AssertionError("POST must never reach the underlying session")


def rate_403():
    return FakeResponse(403, json.dumps({"error": {"errors": [{"reason": "userRateLimitExceeded"}]}}).encode())


class FakeRaw:
    def __init__(self, body):
        import io
        self._buf = io.BytesIO(body)

    def read(self, n=-1):
        return self._buf.read(n)

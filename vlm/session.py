"""Read-only HTTP session wrapper for Drive (fixes 072b H1).

072b's ``ReadOnly`` exposed only ``get``/``post``; the pinned restorer hands the same
object to ``collect_from_index.HttpDrive`` which calls ``session.request(...)`` and
therefore failed with AttributeError. ``ReadOnlySession`` exposes ``request`` but
allows only GET/HEAD. Every other verb raises ``PermissionError``.

``identity_encoding=True`` adds ``Accept-Encoding: identity`` to every request that does
not set it. The pinned ``old607_launcher._control`` reads ``response.raw`` without that
header; with the requests default (``gzip, deflate``) Drive may return compressed bytes,
so its byte/SHA pin fails (C4 r2: "Control payload or stable metadata pin differs").

Non-paid Drive reads that hit a rate limit (429, or 403 with a rate-limit reason) are
retried with exponential backoff, at most ``max_rate_retries`` times. Nothing here
ever writes, and there is no retry for any other status.
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter
from urllib.parse import urlsplit

READ_METHODS = frozenset({"GET", "HEAD"})
RATE_LIMIT_REASONS = frozenset({"userRateLimitExceeded", "rateLimitExceeded"})
_REASON_BODY_LIMIT = 64 * 1024


def classify(url: str, params=None) -> str:
    path = urlsplit(url).path.rstrip("/")
    params = params or {}
    if path.endswith("/drive/v3/files"):
        return "list"
    if "/drive/v3/files/" in path:
        return "media" if params.get("alt") == "media" else "meta"
    return "other"


def rate_limit_reason(response) -> str | None:
    """Return the rate-limit reason, or None when the response is not a rate limit."""
    if response.status_code == 429:
        return "http_429"
    if response.status_code != 403:
        return None
    try:
        body = response.content[:_REASON_BODY_LIMIT]
        error = json.loads(body).get("error", {})
        reasons = {e.get("reason") for e in (error.get("errors") or []) if isinstance(e, dict)}
    except Exception:  # noqa: BLE001 - unknown 403 body is not a rate limit
        return None
    hit = reasons & RATE_LIMIT_REASONS
    return sorted(hit)[0] if hit else None


class RequestLog:
    """Thread-safe request statistics. Never stores URLs' query strings or bodies."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.status = Counter()
        self.rate_limited = Counter()
        self.retries = 0
        self.transport_errors = Counter()
        self.first = {}
        self.last = {}
        self.elapsed = Counter()

    def record(self, kind, status, seconds):
        now = self.clock()
        with self.lock:
            self.status[f"{kind}:{status}"] += 1
            self.first.setdefault(kind, now)
            self.last[kind] = now
            self.elapsed[kind] += seconds

    def summary(self):
        with self.lock:
            return {
                "requests": sum(self.status.values()),
                "status": dict(sorted(self.status.items())),
                "rate_limited": dict(self.rate_limited),
                "rate_retries": self.retries,
                "transport_errors": dict(self.transport_errors),
                "seconds_by_kind": {k: round(v, 3) for k, v in sorted(self.elapsed.items())},
                "span_by_kind": {k: round(self.last[k] - self.first[k], 3) for k in sorted(self.first)},
            }


class ReadOnlySession:
    def __init__(self, session, *, recorder: RequestLog | None = None, sleep=time.sleep,
                 clock=time.monotonic, max_rate_retries=3, base_delay=2.0, identity_encoding=False):
        self._session = session
        self.recorder = recorder or RequestLog(clock)
        self._sleep, self._clock = sleep, clock
        self.max_rate_retries, self.base_delay = max_rate_retries, base_delay
        self.identity_encoding = identity_encoding

    # --- allowed -------------------------------------------------------------
    def request(self, method, url, **kwargs):
        verb = str(method).upper()
        if verb not in READ_METHODS:
            raise PermissionError(f"Read-only session refuses {verb}")
        kind = classify(url, kwargs.get("params"))
        if self.identity_encoding:
            headers = dict(kwargs.get("headers") or {})
            if not any(k.lower() == "accept-encoding" for k in headers):
                headers["Accept-Encoding"] = "identity"
            kwargs["headers"] = headers
        for attempt in range(self.max_rate_retries + 1):
            start = self._clock()
            try:
                response = self._session.request(verb, url, **kwargs)
            except Exception as error:
                self.recorder.transport_errors[f"{kind}:{type(error).__name__}"] += 1
                raise
            self.recorder.record(kind, response.status_code, self._clock() - start)
            reason = rate_limit_reason(response)
            if reason is None:
                return response
            self.recorder.rate_limited[f"{kind}:{reason}"] += 1
            if attempt == self.max_rate_retries:
                return response
            response.close()
            self.recorder.retries += 1
            self._sleep(self.base_delay * 2 ** attempt)
        raise AssertionError("unreachable")

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def head(self, url, **kwargs):
        return self.request("HEAD", url, **kwargs)

    # --- refused -------------------------------------------------------------
    def _refuse(self, *args, **kwargs):
        raise PermissionError("Read-only session: write verbs are not implemented")

    post = put = patch = delete = options = _refuse

    def close(self):
        return None

"""Kotlin 공용 fixture 가 Python 참조 구현과 같은지(두 구현 일치 확인의 Python 쪽)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mobile.tools import fixtures


@pytest.mark.parametrize("name", sorted(fixtures.FIXTURES))
def test_committed_fixture_is_current(name):
    path = fixtures.RES / name
    assert path.exists(), "regenerate: python -m mobile.tools.fixtures --write"
    assert json.loads(path.read_text(encoding="utf-8")) == fixtures.FIXTURES[name]()


def test_percentile_cases_cover_edges():
    fx = fixtures.percentile_cases()
    assert any(len(c["values"]) == 1 for c in fx["cases"])
    assert {0.0, 100.0, 95.0} <= set(fx["qs"])
    for c in fx["cases"]:
        assert c["expected"] == [float(np.percentile(c["values"], q)) for q in fx["qs"]]


def test_sidecar_cases_carry_identity():
    for c in fixtures.sidecar_identity_cases()["cases"]:
        keys = ("model_id", "model_version", "artifact_sha256", "class_map_version")
        side, header, event = c["sidecar"], c["expected_header"], c["expected_event"]
        assert [side[k] for k in keys] == [header[k] for k in keys] == [event[k] for k in keys]
        assert event["input_size"] == [side["input"]["w"], side["input"]["h"]]

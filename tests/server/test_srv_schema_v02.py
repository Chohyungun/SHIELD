"""실제 버전 parser를 선고정한 원문·정규 기대값과 대조한다."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from test_srv_golden_v02 import CONTRACT, VECTORS

from server.canonical import body_digest
from server.schemas import export_v02
from server.schemas.dispatch import EventParseError, decode_batch, parse_event

SINGLE = [(case['case_id'] + f'-{i}', step) for case in CONTRACT['cases']
          for i, step in enumerate(case['steps']) if step['parse_ok'] is not None]


@pytest.mark.parametrize('case_id,step', SINGLE, ids=[i for i, _ in SINGLE])
def test_actual_parser_matches_frozen_contract(case_id, step):
    raw = (VECTORS / step['file']).read_bytes()
    if not step['parse_ok']:
        with pytest.raises((ValidationError, EventParseError)):
            parse_event(raw)
    else:
        parsed = parse_event(raw)
        if 'normalized' in step:
            norm, sha = body_digest(parsed)
            assert norm == step['normalized'], case_id
            assert sha == step['body_sha256'], case_id


def test_export_is_current_and_new_required_fields_are_explicit():
    assert export_v02.SCHEMA_PATH.read_text() == export_v02.schema_json_text()
    schema = json.loads(export_v02.schema_json_text())
    assert 'time_basis' in schema['$defs']['CaptureV02']['required']
    assert 'mode' in schema['$defs']['DeliveryV02']['required']
    capture = schema['$defs']['CaptureV02']
    assert len(capture['allOf']) == 4
    assert capture['additionalProperties'] is False
    assert schema['$defs']['HoldV02']['properties']['reasons']['uniqueItems'] is True


def test_mixed_batch_retains_duplicate_error_before_dict_conversion():
    case = next(c for c in CONTRACT['cases'] if c['name'] == 'duplicate_v02_in_mixed_batch')
    items = decode_batch((VECTORS / case['steps'][0]['file']).read_bytes())
    assert items[0].error is None
    assert items[1].error.code == 'duplicate_key'


def test_v02_cannot_hide_in_earlier_duplicated_events_key():
    case = next(c for c in CONTRACT['cases'] if c['name'] == 'duplicate_batch_envelope')
    with pytest.raises(EventParseError, match='중복'):
        decode_batch((VECTORS / case['steps'][0]['file']).read_bytes())

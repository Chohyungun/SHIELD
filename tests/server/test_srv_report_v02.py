"""새 시각·보류 사유 표시와 기존 v0 서식, 수정 이력의 보존."""
from __future__ import annotations

import json

import pytest
from srv_helpers import AUTH, post_event
from test_srv_golden_v02 import CONTRACT, VECTORS

from server.report.template_v02 import TIME_BASIS_KO
from server.tools.synth_events import make_event


def _case(name):
    return next(case for case in CONTRACT['cases'] if case['name'] == name)


def _store(client, name):
    step = _case(name)['steps'][0]
    raw = (VECTORS / step['file']).read_bytes()
    assert client.post('/api/v1/events', content=raw, headers=AUTH).status_code == 201
    ev = json.loads(raw)
    return ev, client.get('/api/v1/events/' + ev['event_id'] + '/report').json()


@pytest.mark.parametrize('name,reason', [('overexposed_hold', '과노출'),
                                        ('camera_error_with_valid_frame', '카메라 오류')])
def test_new_hold_reason_has_stored_and_web_rendering(client, name, reason):
    ev, report = _store(client, name)
    assert report['status'] == 'draft' and report['head_revision'] == 1
    assert report['revision']['generator'] == 'template_v02'
    assert report['revision']['template_version'] == 'report_template/v0.2'
    assert reason in report['revision']['sections']['observations']
    page = client.get('/events/' + ev['event_id'] + '/report')
    assert page.status_code == 200 and reason in page.text


@pytest.mark.parametrize('name,basis', [
    ('handheld_camera_frame_received', 'camera_frame_received'),
    ('file_replay_replay_frame_read', 'replay_frame_read'),
    ('synthetic_synthetic', 'synthetic'),
])
def test_time_basis_is_not_presented_as_camera_exposure(client, name, basis):
    ev, report = _store(client, name)
    header = report['revision']['header_md']
    assert TIME_BASIS_KO[basis] in header and basis in header
    assert '2026-11-11T18:00:00.123+09:00' in header
    assert '촬영 시각(폰 시계)' not in header
    for suffix in ('', '/report', '/report?mode=review', '/report?mode=evidence', '/report?mode=analysis'):
        response = client.get('/events/' + ev['event_id'] + suffix)
        assert response.status_code == 200
        assert TIME_BASIS_KO[basis] in response.text


def test_v0_still_uses_original_report_generator_and_time_label(client):
    ev = make_event(seed=1114, n_det=0).event
    assert post_event(client, ev).status_code == 201
    report = client.get('/api/v1/events/' + ev['event_id'] + '/report').json()
    assert report['revision']['generator'] == 'template_v1'
    assert report['revision']['template_version'] == 'report_template/v1'
    assert '- 촬영 시각(폰 시계):' in report['revision']['header_md']
    assert 'time_basis' not in report['revision']['header_md']
    assert '촬영(폰 시계)' in client.get('/').text


def test_mixed_list_and_fragment_distinguish_time_meaning_without_v0_api_changes(client):
    old = make_event(seed=1115, n_det=0).event
    assert post_event(client, old).status_code == 201
    ev, _ = _store(client, 'file_replay_replay_frame_read')
    items = client.get('/api/v1/events').json()['items']
    old_item = next(item for item in items if item['event_id'] == old['event_id'])
    new_item = next(item for item in items if item['event_id'] == ev['event_id'])
    assert 'schema_version' not in old_item and 'time_basis' not in old_item
    assert new_item['time_basis'] == 'replay_frame_read'
    for path in ('/', '/fragments/events-table'):
        response = client.get(path)
        assert response.status_code == 200
        assert '입력 시각(폰 시계)' in response.text and '기존 v0 시각' in response.text
        assert '파일 프레임 읽기 시각(폰 시계)' in response.text


def test_edit_and_history_preserve_v02_time_and_first_revision_provenance(client):
    ev, first = _store(client, 'nc1_one_detection')
    rid = first['report_id']
    response = client.post('/api/v1/reports/' + str(rid) + '/revisions', headers=AUTH,
                           json={'base_revision': 1, 'sections': {'checks': '- 추가 확인 기록'},
                                 'editor': 'test-reviewer', 'note': '합성 시험'})
    assert response.status_code == 201
    history = client.get('/api/v1/reports/' + str(rid) + '/revisions').json()
    assert history['revisions'][0] == first['revision']
    assert history['revisions'][1]['header_md'] == first['revision']['header_md']
    page = client.get('/events/' + ev['event_id'] + '/report')
    assert page.status_code == 200 and '추가 확인 기록' in page.text
    assert '사진·개별 검출 위치 보기' in page.text
    assert '프레임 수신 시각(폰 시계)' in page.text

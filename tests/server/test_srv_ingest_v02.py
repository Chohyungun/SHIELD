"""실제 수집 API·생성·저장을 선고정 기대값과 대조한다. DB는 매번 tmp_path다."""
from __future__ import annotations

import json

import pytest
from sqlalchemy import select
from srv_helpers import AUTH, post_event
from test_srv_golden_v02 import CONTRACT

from server import db
from server.tools.synth_events import make_event
from server.tools.verify_event_v02_goldens import run_case


@pytest.mark.parametrize('case', CONTRACT['cases'], ids=[c['case_id'] for c in CONTRACT['cases']])
def test_in_process_api_matches_frozen_expectation(client, case):
    run_case(client, case)


def test_v0_rows_and_database_schema_survive_v02_and_reopen(make_config, make_client):
    from server.tools.verify_event_v02_goldens import VECTORS

    cfg = make_config()
    client = make_client(config=cfg)
    old = make_event(seed=1113, n_det=1).event
    assert post_event(client, old).status_code == 201
    engine = client.app.state.services.engine

    def snapshot():
        with engine.connect() as conn:
            schema = conn.exec_driver_sql(
                "SELECT type,name,sql FROM sqlite_master ORDER BY type,name").all()
            event = conn.execute(select(db.events).where(
                db.events.c.event_id == old['event_id'])).one()
            revision = conn.execute(select(db.report_revisions).join(
                db.reports, db.reports.c.report_id == db.report_revisions.c.report_id).where(
                    db.reports.c.event_id == old['event_id'])).one()
            meta = conn.execute(select(db.meta).where(db.meta.c.key == 'schema_version')).one()
        return schema, event, revision, meta

    before = snapshot()
    step = CONTRACT['cases'][0]['steps'][0]
    assert client.post('/api/v1/events', content=(VECTORS / step['file']).read_bytes(),
                       headers=AUTH).status_code == 201
    assert snapshot() == before
    reopened = make_client(config=cfg)
    assert reopened.get('/api/v1/events/' + old['event_id']).status_code == 200
    assert snapshot() == before


@pytest.mark.parametrize('batch', [False, True])
def test_v02_requires_utf8_for_single_and_batch(client, batch):
    from server.tools.verify_event_v02_goldens import VECTORS

    value = json.loads((VECTORS / CONTRACT['cases'][0]['steps'][0]['file']).read_bytes())
    body = {'events': [value]} if batch else value
    response = client.post('/api/v1/sync/batch' if batch else '/api/v1/events',
                           content=json.dumps(body).encode('utf-16'), headers=AUTH)
    assert response.status_code == 422 and response.json()['error']['code'] == 'invalid_json'


def test_bad_unicode_in_v02_batch_is_rejected_without_losing_valid_v0(client):
    from server.tools.verify_event_v02_goldens import VECTORS

    value = json.loads((VECTORS / CONTRACT['cases'][0]['steps'][0]['file']).read_bytes())
    value['capture']['source_ref'] = '\ud800'
    old = make_event(seed=1116, n_det=0).event
    raw = json.dumps({'events': [old, value]}, ensure_ascii=True).encode()
    response = client.post('/api/v1/sync/batch', content=raw, headers=AUTH)
    assert response.status_code == 200
    assert [item['http_status'] for item in response.json()['results']] == [201, 422]
    assert response.json()['results'][1]['error']['code'] == 'invalid_json'


def test_batch_count_limit_precedes_item_reencoding(make_client):
    client = make_client(max_batch_events=1)
    first = make_event(seed=1117, n_det=0).event
    second = make_event(seed=1118, n_det=0).event
    second['capture']['source_ref'] = '\ud800'
    response = client.post('/api/v1/sync/batch', headers=AUTH,
                           content=json.dumps({'events': [first, second]}).encode())
    assert response.status_code == 413
    assert response.json()['error']['code'] == 'too_many_events'
    assert client.get('/api/v1/events').json()['items'] == []

"""Kotlin 앱에서 만든 v0.2 요청의 원문을 고정 기대값과 대조한다.

요청을 검증하고 저장한 결과를 임시 DB와 TestClient에서 확인한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import func, select

from server import db, queries
from server.app import create_app
from server.canonical import body_digest
from server.config import default_config
from server.schemas.dispatch import EventParseError, decode_batch, parse_event

VECTORS = Path(__file__).resolve().parents[1] / 'schemas/vectors/events_v02'
TOKEN = 'golden-consumer-test-token-1111a'
CONTRACT = json.loads((VECTORS / 'expectations.json').read_text())
CASES = {case['case_id']: case for case in CONTRACT['cases']}


def _parser_check(step: dict, raw: bytes):
    if step['parse_ok'] is None:
        try:
            items = decode_batch(raw)
        except EventParseError as exc:
            assert step['api_status'] == 422 and exc.code == step['error_code']
            return
        for item, expected in zip(items, step['items'], strict=True):
            if item.error:
                assert expected['http_status'] == 422
            elif expected['http_status'] in (200, 201):
                parsed = parse_event(json.dumps(item.value, ensure_ascii=False).encode())
                norm, sha = body_digest(parsed)
                assert norm == expected['normalized'] and sha == expected['body_sha256']
        return
    if not step['parse_ok']:
        try:
            parse_event(raw)
        except (ValidationError, EventParseError):
            return
        raise AssertionError('rejected input passed parser')
    parsed = parse_event(raw)
    if 'normalized' in step:
        norm, sha = body_digest(parsed)
        assert norm == step['normalized'] and sha == step['body_sha256']


def run_case(client: TestClient, case: dict, inputs: list[Path] | None = None) -> dict:
    """호출자는 사건이 없는 별도 임시 DB를 제공한다. 기대값을 생성/갱신하지 않는다."""
    headers = {'Authorization': 'Bearer ' + client.app.state.services.config.ingest_token,
               'Content-Type': 'application/json'}
    receipts = []
    for i, step in enumerate(case['steps']):
        path = inputs[i] if inputs is not None else VECTORS / step['file']
        raw = path.read_bytes()
        _parser_check(step, raw)
        response = client.post(step['route'], content=raw, headers=headers)
        assert response.status_code == step['api_status'], (case['case_id'], response.status_code,
                                                           step['api_status'])
        body = response.json()
        if step.get('items') is not None:
            for actual, expected in zip(body['results'], step['items'], strict=True):
                assert actual['http_status'] == expected['http_status']
                assert actual['status'] == expected['status']
                if 'body_sha256' in expected:
                    assert actual['body_sha256'] == expected['body_sha256']
                if expected.get('error_code'):
                    assert actual['error']['code'] == expected['error_code']
        else:
            if step['error_code']:
                assert body['error']['code'] == step['error_code']
            if 'body_sha256' in step:
                assert body['body_sha256'] == step['body_sha256']
        receipts.append({'input_sha256': hashlib.sha256(raw).hexdigest(),
                         'http_status': response.status_code,
                         'body_sha256': body.get('body_sha256'),
                         'item_statuses': [r['http_status'] for r in body.get('results', [])]})
    svc = client.app.state.services
    with svc.engine.connect() as conn:
        for table, key in ((db.events, 'event_count'), (db.reports, 'report_count'),
                           (db.report_revisions, 'revision_count'), (db.sync_conflicts, 'conflict_count')):
            assert conn.execute(select(func.count()).select_from(table)).scalar_one() == case[key]
        reports = conn.execute(select(db.reports)).mappings().all()
        assert all(row['status'] == 'draft' and row['head_revision'] == 1 for row in reports)
        assert conn.execute(select(func.count()).select_from(db.report_notifications)).scalar_one() == 0
    for expected in case['stored_events']:
        found = queries.get_event(svc.engine, expected['event_id'])
        assert found['event'] == expected
        canon = json.dumps(expected, ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'), allow_nan=False).encode()
        assert found['server']['body_sha256'] == hashlib.sha256(canon).hexdigest()
    if case.get('blob'):
        blob = case['blob']
        data = (VECTORS / blob['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == blob['sha256']
        before = client.get('/api/v1/events/' + case['stored_events'][0]['event_id'] + '/report').json()
        result = client.put('/api/v1/blobs/' + blob['sha256'], content=data,
                            headers={'Authorization': headers['Authorization'],
                                     'Content-Type': blob['content_type'],
                                     'X-Nova508-Data-Origin': 'synthetic'})
        assert result.status_code == 201
        event = client.get('/api/v1/events/' + case['stored_events'][0]['event_id']).json()
        assert event['server']['blob_status'] == 'complete'
        after = client.get('/api/v1/events/' + case['stored_events'][0]['event_id'] + '/report').json()
        assert before == after  # blob 도착은 보고서 판을 바꾸지 않는다.
    return {'case_id': case['case_id'], 'requests': receipts, 'event_count': case['event_count'],
            'report_count': case['report_count'], 'revision_count': case['revision_count']}


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('producer path must be relative')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('producer path escapes root or is missing')
    return path


def verify_manifest(path: Path, *, allow_stand_in: bool = False) -> dict:
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict):
        raise TypeError('producer manifest must be an object')
    producer = manifest.get('producer')
    if producer != 'kotlin' and not (allow_stand_in and producer == 'server_stand_in'):
        raise ValueError('Kotlin producer required; server stand-in is not producer verification')
    if not isinstance(manifest.get('producer_commit'), str) or not manifest['producer_commit']:
        raise ValueError('producer_commit missing')
    groups = manifest.get('cases')
    if not isinstance(groups, list):
        raise TypeError('producer cases missing')
    if any(not isinstance(group, dict) for group in groups):
        raise TypeError('producer case must be an object')
    ids = [group.get('case_id') for group in groups]
    if (len(set(ids)) != len(ids) or not set(CONTRACT['required_producer_cases']).issubset(ids)
            or any(case_id not in CASES for case_id in ids)):
        raise ValueError('duplicate/unsupported case or required cases missing')
    # 파일과 SHA를 모두 확인한 뒤에만 임시 DB 검증을 시작한다.
    inputs = []
    for group in groups:
        case = CASES[group['case_id']]
        files = group.get('files')
        if not isinstance(files, list) or len(files) != len(case['steps']):
            raise ValueError('producer request count differs')
        paths = []
        for item in files:
            file = _inside(path.parent, item['file'])
            raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('producer file sha256 mismatch')
            paths.append(file)
        inputs.append((case, paths))
    receipts = []
    with tempfile.TemporaryDirectory(prefix='nova508-event-golden-') as temporary:
        for case, files in inputs:
            cfg = default_config(state_dir=Path(temporary) / case['case_id'], ingest_token=TOKEN)
            with TestClient(create_app(cfg)) as client:
                receipts.append(run_case(client, case, files))
    return {'contract': CONTRACT['contract'], 'producer': producer,
            'producer_commit': manifest['producer_commit'],
            'verification_kind': 'producer_manifest_round_trip' if producer == 'kotlin'
                                 else 'framework_stand_in_only',
            'expectations_sha256': hashlib.sha256((VECTORS / 'expectations.json').read_bytes()).hexdigest(),
            'webhook_calls': 0, 'case_count': len(receipts), 'cases': receipts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='Kotlin이 만든 요청 파일의 상대 경로와 SHA-256이 담긴 JSON')
    parser.add_argument('--output', type=Path, required=True, help='검증 결과를 쓸 JSON 파일')
    args = parser.parse_args()
    try:
        result = verify_manifest(args.manifest)
    except (ValueError, KeyError, TypeError, OSError, AssertionError):
        # 원문/경로/예외 문자열은 출력하지 않는다.
        failure = {'status': 'failed', 'reason': 'producer_contract_or_result_mismatch'}
        args.output.write_text(json.dumps(failure) + '\n')
        print(json.dumps(failure))
        return 2
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'case_count': result['case_count']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

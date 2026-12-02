"""고정한 사건 기대값과 원시 입력의 무결성. 생산 parser에서 기대값을 만들지 않는다."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from server.tools.verify_event_v02_goldens import verify_manifest

VECTORS = Path(__file__).resolve().parents[2] / 'server/schemas/vectors/events_v02'
CONTRACT = json.loads((VECTORS / 'expectations.json').read_text())


def test_frozen_expectations_have_complete_scenario_groups():
    assert hashlib.sha256((VECTORS / 'expectations.json').read_bytes()).hexdigest() == (
        '4a9cd6ecd00bb3bf7244ea8df187bf5a1b438b54febe39431c6aa23c33269363')
    counts = {group: sum(c['case_id'].startswith(group + '-') for c in CONTRACT['cases'])
              for group in ('G-E1', 'G-E2', 'G-E3', 'G-E4', 'G-E5', 'G-E6')}
    assert counts == {'G-E1': 4, 'G-E2': 7, 'G-E3': 29, 'G-E4': 54, 'G-E5': 12, 'G-E6': 10}
    assert len({c['case_id'] for c in CONTRACT['cases']}) == CONTRACT['case_count'] == 116
    for case in CONTRACT['cases']:
        for step in case['steps']:
            raw = (VECTORS / step['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == step['file_sha256']
            if 'normalized' in step:
                canon = json.dumps(step['normalized'], ensure_ascii=False, sort_keys=True,
                                   separators=(',', ':'), allow_nan=False).encode()
                assert hashlib.sha256(canon).hexdigest() == step['body_sha256']


def test_legacy_contract_files_are_byte_identical():
    root = Path(__file__).resolve().parents[2]
    frozen = json.loads((VECTORS / 'legacy_sha256.json').read_text())
    assert len(frozen) == 35
    # Bundle reports share event storage and add a return link in the shared pages.
    # The event tests cover the behavior of these files.
    bundle_shared_files = {"server/db.py", "webapp/templates/base.html",
                       "webapp/templates/report_history.html"}
    assert bundle_shared_files <= frozen.keys()
    for path, expected in frozen.items():
        if path not in bundle_shared_files:
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path


def _stand_in_manifest(root):
    cases = []
    for case in CONTRACT['cases'][:4]:
        step = case['steps'][0]
        # 키 순서와 띄어쓰기 차이를 허용하는 서버 대체 입력이다.
        data = json.dumps(json.loads((VECTORS / step['file']).read_bytes()),
                          ensure_ascii=False, sort_keys=True, indent=1).encode()
        path = root / step['file']
        path.write_bytes(data)
        cases.append({'case_id': case['case_id'],
                      'files': [{'file': path.name, 'sha256': hashlib.sha256(data).hexdigest()}]})
    manifest = {'producer': 'server_stand_in', 'producer_commit': 'server-fixture-only', 'cases': cases}
    path = root / 'producer_manifest.json'
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_consumer_framework_accepts_semantics_without_claiming_kotlin(tmp_path):
    path, _ = _stand_in_manifest(tmp_path)
    result = verify_manifest(path, allow_stand_in=True)
    assert result['verification_kind'] == 'framework_stand_in_only'
    assert result['case_count'] == 4 and result['webhook_calls'] == 0
    with pytest.raises(ValueError, match='Kotlin'):
        verify_manifest(path)


@pytest.mark.parametrize('fault', ['sha', 'duplicate', 'missing', 'escape', 'unknown', 'root', 'group'])
def test_consumer_rejects_bad_manifest_before_ingesting(tmp_path, fault):
    path, manifest = _stand_in_manifest(tmp_path)
    if fault == 'sha':
        manifest['cases'][0]['files'][0]['sha256'] = '0' * 64
    elif fault == 'duplicate':
        manifest['cases'].append(manifest['cases'][0])
    elif fault == 'missing':
        manifest['cases'].pop()
    elif fault == 'escape':
        manifest['cases'][0]['files'][0]['file'] = '../outside.json'
    elif fault == 'unknown':
        manifest['cases'][0]['case_id'] = 'G-E1-999'
    elif fault == 'root':
        manifest = []
    else:
        manifest['cases'][0] = 7
    path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, TypeError)):
        verify_manifest(path, allow_stand_in=True)


def test_actual_c_kotlin_producer_round_trip():
    path = os.environ.get('NOVA508_C_EVENT_GOLDENS_MANIFEST')
    if not path:
        pytest.skip('Kotlin에서 생성한 요청은 NOVA508_C_EVENT_GOLDENS_MANIFEST로 지정한다')
    result = verify_manifest(Path(path))
    assert result['producer'] == 'kotlin'


def test_failed_consumer_run_replaces_stale_success_receipt(tmp_path, monkeypatch):
    from server.tools.verify_event_v02_goldens import main

    manifest = tmp_path / 'bad.json'
    manifest.write_text('[]')
    output = tmp_path / 'result.json'
    output.write_text('{"status":"passed"}')
    monkeypatch.setattr(sys, 'argv', ['verify', '--manifest', str(manifest), '--output', str(output)])
    assert main() == 2
    assert json.loads(output.read_text())['status'] == 'failed'

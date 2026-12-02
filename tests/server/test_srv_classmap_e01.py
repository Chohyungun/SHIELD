"""스크래치 한 클래스 모델의 출력 인덱스 0이 올바른 결함 ID에 대응하는지 확인한다.

원본 클래스 맵의 파일 SHA-256과 인덱스 대응 계약의 지문을 각각 확인한다.
"""
from __future__ import annotations

import hashlib

import yaml
from srv_helpers import post_event

from data.class_map import load_class_map as load_parent
from server.classmap import load_class_map
from server.config import A_CMAP_PATH, E01_CMAP_PATH, default_class_map_paths
from server.tools.synth_events import make_event


def test_e01_map_has_exact_single_class():
    doc = yaml.safe_load(E01_CMAP_PATH.read_text())
    assert doc['class_map_version'] == 'e01-scratch-nc1-v1'
    assert doc['nc'] == len(doc['classes']) == 1
    assert doc['classes'] == [{'aihub_id': 302, 'det_index': 0,
                               'name_ko': '스크래치', 'name_en': 'scratch'}]
    assert doc['synthetic'] is False


def test_parent_provenance_separates_bytes_and_canonical_contract():
    parent = yaml.safe_load(E01_CMAP_PATH.read_text())['parent']
    assert parent['class_map_version'] == 'aihub71447-cmap-v0'
    # The public copy preserves the contract and has its own byte identity.
    assert parent['file_sha256'] == '25e685551d2dffe27f0d222e6cdf683ccbcfb1c993d9704b1757d391e869b69f'
    assert hashlib.sha256(A_CMAP_PATH.read_bytes()).hexdigest() == (
        '5207d0eaba37f53ba5bb9d3ff137f8a52d57f36bc248932345870cc431b4f54e')
    assert parent['contract_digest'] == load_parent(A_CMAP_PATH).digest()
    assert parent['file_sha256'] != parent['contract_digest']


def test_e01_map_is_registered_by_default():
    assert E01_CMAP_PATH in default_class_map_paths()
    assert E01_CMAP_PATH.is_file()


def test_parent_keeps_original_index_six():
    assert load_class_map(A_CMAP_PATH).by_index[6].category_id == 302
    assert load_class_map(A_CMAP_PATH).by_index[0].category_id == 202


def test_e01_rejects_unregistered_index(client):
    ev = make_event(seed=1111, n_det=1).event
    ev['model']['class_map_version'] = 'e01-scratch-nc1-v1'
    ev['detections'][0].update(class_index=1, category_id=302)
    response = post_event(client, ev)
    assert response.status_code == 422 and response.json()['error']['code'] == 'class_mismatch'


def test_registered_class_pairs_are_not_interchangeable(client):
    ev = make_event(seed=1112, n_det=1).event
    ev['detections'][0].update(class_index=0, category_id=302)
    ev['model']['class_map_version'] = 'aihub71447-cmap-v0'
    assert post_event(client, ev).status_code == 422
    ev['model']['class_map_version'] = 'e01-scratch-nc1-v1'
    assert post_event(client, ev).status_code == 201

"""설정 fail-closed · 클래스 맵 로더 · 설정 파일 읽기."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
from srv_helpers import TOKEN, post_event

from server.app import create_app
from server.classmap import ClassMapError, load_class_map
from server.config import SYNTH_CMAP_PATH, ConfigError, default_config, load_config, validate_config
from server.tools.synth_events import make_event


def test_default_config_is_valid(tmp_path):
    cfg = default_config(state_dir=tmp_path / "s", ingest_token=TOKEN)
    validate_config(cfg)
    assert cfg.notify_mode == "dry_run" and cfg.report_generator == "template_v1"
    assert cfg.real_data_approved_root is None


@pytest.mark.parametrize("field,value", [
    ("report_generator", "llm"),
    ("ingest_token", "short"),
    ("list_refresh_seconds", -1),
    ("max_batch_events", 0),
])
def test_invalid_values_refused(tmp_path, field, value):
    cfg = replace(default_config(state_dir=tmp_path / "s", ingest_token=TOKEN), **{field: value})
    with pytest.raises(ConfigError):
        validate_config(cfg)


def test_state_dir_on_cloud_storage_refused(tmp_path):
    """공통 결정 C3: Drive(CloudStorage) 마운트 위에 SQLite 를 두지 않는다."""
    bad = tmp_path / "Library" / "CloudStorage" / "GoogleDrive-x" / "state"
    with pytest.raises(ConfigError, match="CloudStorage"):
        validate_config(default_config(state_dir=bad, ingest_token=TOKEN))


def test_real_data_root_must_contain_state_dir(tmp_path):
    root = tmp_path / "approved"
    root.mkdir()
    outside = replace(default_config(state_dir=tmp_path / "s", ingest_token=TOKEN),
                      real_data_approved_root=root)
    with pytest.raises(ConfigError):
        validate_config(outside)
    missing = replace(default_config(state_dir=tmp_path / "nope" / "s", ingest_token=TOKEN),
                      real_data_approved_root=tmp_path / "nope")
    with pytest.raises(ConfigError):
        validate_config(missing)


def test_real_data_accepted_only_with_approval(tmp_path, make_client):
    root = tmp_path / "approved"
    root.mkdir()
    cfg = replace(default_config(state_dir=root / "server_state", ingest_token=TOKEN),
                  real_data_approved_root=root)
    c = make_client(config=cfg)
    ev = copy.deepcopy(make_event(seed=60, policy="metadata", n_det=1).event)
    ev["data_origin"] = "aihub_71447"
    assert post_event(c, ev).status_code == 201


def test_create_app_falls_back_for_unconfigured_live(tmp_path):
    cfg = replace(default_config(state_dir=tmp_path / "s", ingest_token=TOKEN), notify_mode="live")
    validate_config(cfg)
    app = create_app(cfg)
    assert app.state.services.config.notify_mode == "live"
    assert app.state.services.config.effective_notify_mode == "dry_run"
    assert app.state.services.config.notify_warnings
    app.state.services.engine.dispose()


def test_load_config_from_yaml_and_env(tmp_path):
    y = tmp_path / "server.yaml"
    y.write_text(
        f"state_dir: {tmp_path / 'st'}\naccepted_sites: [silo-1]\nlist_refresh_seconds: 0\n",
        encoding="utf-8",
    )
    cfg = load_config(y, env={"NOVA508_INGEST_TOKEN": TOKEN})
    assert cfg.state_dir == tmp_path / "st"
    assert cfg.accepted_sites == ("silo-1",)
    assert cfg.list_refresh_seconds == 0
    assert cfg.ingest_token == TOKEN


def test_load_config_unknown_key_refused(tmp_path):
    y = tmp_path / "server.yaml"
    y.write_text("state_dir: /tmp/x\nwebhook_url: http://example\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="webhook_url"):
        load_config(y, env={})


def test_synth_class_map_loads():
    cm = load_class_map(SYNTH_CMAP_PATH)
    assert cm.version == "synth-cmap-0" and cm.synthetic is True
    assert sorted(cm.by_index) == list(range(8))
    assert cm.by_index[3].category_id == 9003
    assert len(cm.digest) == 64


@pytest.mark.parametrize("text,match", [
    ("class_map_version: 0\nclasses: []\n", "문자열"),
    (("class_map_version: x\nclasses:\n  - {aihub_id: 1, det_index: 0, name_ko: a}\n"
      "  - {aihub_id: 2, det_index: 0, name_ko: b}\n"), "det_index"),
    (("class_map_version: x\nclasses:\n  - {aihub_id: 1, det_index: 0, name_ko: a}\n"
      "  - {aihub_id: 1, det_index: 1, name_ko: b}\n"), "aihub_id"),
    ("class_map_version: x\n", "classes"),
])
def test_bad_class_maps_refused(tmp_path, text, match):
    p = tmp_path / "cm.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ClassMapError, match=match):
        load_class_map(p)


def test_image_level_classes_ignored_for_detection(tmp_path):
    p = tmp_path / "cm.yaml"
    p.write_text(
        "class_map_version: t-1\nclasses:\n"
        "  - {aihub_id: 101, det_index: null, name_ko: 정상}\n"
        "  - {aihub_id: 202, det_index: 0, name_ko: 흐름}\n",
        encoding="utf-8",
    )
    cm = load_class_map(p)
    assert list(cm.by_index) == [0] and cm.by_index[0].category_id == 202

"""실데이터 경로 fail-closed 시험 — 승인 · 런타임 · 경로 거부 목록 · 출력 폴더 규칙."""

from pathlib import Path

import pytest
import yaml

from data.paths import (
    RealDataAccessDenied,
    check_mac_read_path,
    check_new_output_dir,
    check_read_path,
    is_colab,
    load_data_paths,
    nova_data_cap,
    require_real_access,
)

APPROVAL = {"by": "사용자", "at": "2026-10-24", "ref": "docs/REPRODUCIBILITY.md"}


def _cfg(tmp_path, **over):
    raw = {"mode": "real", "runtime": "colab", "approval": dict(APPROVAL),
           "label_root": str(tmp_path / "labels"), "image_root": str(tmp_path / "images"),
           "work_root": str(tmp_path / "work")}
    raw.update(over)
    path = tmp_path / "data_paths.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load_data_paths(path)


@pytest.fixture
def colab(tmp_path):
    content = tmp_path / "content"
    content.mkdir()
    return {"env": {"COLAB_RELEASE_TAG": "release-test"}, "content_dir": content}


@pytest.fixture
def mac(tmp_path):
    return {"env": {}, "content_dir": tmp_path / "no-content"}


def test_missing_local_config_means_synthetic_only(tmp_path):
    assert load_data_paths(tmp_path / "absent.yaml") is None


def test_colab_detection_needs_env_and_content_dir(tmp_path, colab, mac):
    assert is_colab(**colab)
    assert not is_colab(**mac)
    assert not is_colab(env={"COLAB_RELEASE_TAG": "x"}, content_dir=tmp_path / "nope")


def test_real_access_allowed_only_with_everything(tmp_path, colab):
    require_real_access(_cfg(tmp_path), **colab)


@pytest.mark.parametrize("over", [
    {"mode": "synthetic"},
    {"runtime": "mac"},
    {"approval": {"by": "사용자", "at": "", "ref": "x"}},
    {"approval": None},
])
def test_real_access_denied_without_each_condition(tmp_path, colab, over):
    with pytest.raises(RealDataAccessDenied):
        require_real_access(_cfg(tmp_path, **over), **colab)


def test_real_access_denied_off_colab(tmp_path, mac):
    with pytest.raises(RealDataAccessDenied):
        require_real_access(_cfg(tmp_path), **mac)


MAC_APPROVAL = {"by": "사용자", "at": "2026-11-02", "ref": "D16 E01-lite Mac 허가 · 1102d"}


def _mac_cfg(tmp_path, monkeypatch, **over):
    root = tmp_path / "nova508_data"
    monkeypatch.setattr("data.paths.NOVA_DATA_ROOT", root)
    ds = tmp_path / "drive" / "194.선박 도장 품질 측정 데이터"
    return _cfg(tmp_path, **{"runtime": "mac", "approval": dict(MAC_APPROVAL),
                             "image_root": str(ds), "work_root": str(root), **over}), ds


@pytest.mark.parametrize("over", [{"approval": None}, {"mode": "synthetic"},
                                  {"image_root": "/tmp/elsewhere"}, {"work_root": "/tmp/w"}])
def test_mac_runtime_denied_without_approval_or_paths(tmp_path, monkeypatch, mac, over):
    paths, _ = _mac_cfg(tmp_path, monkeypatch, **over)
    with pytest.raises(RealDataAccessDenied):
        require_real_access(paths, **mac)


def test_mac_runtime_allowed_with_approval_only_off_colab(tmp_path, monkeypatch, mac, colab):
    paths, ds = _mac_cfg(tmp_path, monkeypatch)
    require_real_access(paths, **mac)
    assert check_mac_read_path(ds / "SHIELD" / "a.zip", paths) == (ds / "SHIELD" / "a.zip").resolve()
    with pytest.raises(RealDataAccessDenied):
        check_mac_read_path(tmp_path / "drive" / "other" / "a.zip", paths)
    with pytest.raises(RealDataAccessDenied):  # Colab 에서 mac 을 선언하면 거부
        require_real_access(paths, **colab)
    assert nova_data_cap("2026-11-10") == 65 * 1024**3 and nova_data_cap("2026-11-11") == 5 * 1024**3


@pytest.mark.parametrize("p", [
    Path.home() / "Library" / "CloudStorage" / "GoogleDrive-x" / "a.zip",
    Path("/Volumes/GoogleDrive/My Drive/a.zip"),
    Path("/tmp/x/194.선박 도장 품질 측정 데이터/TL_양품_갑판.zip"),
])
def test_mac_denies_drive_and_dataset_paths(p, mac):
    with pytest.raises(RealDataAccessDenied):
        check_read_path(p, **mac)


def test_mac_allows_synthetic_tmp_paths(tmp_path, mac):
    assert check_read_path(tmp_path / "labels", **mac) == (tmp_path / "labels").resolve()


def test_colab_may_read_dataset_folder(tmp_path, colab):
    p = tmp_path / "194.선박 도장 품질 측정 데이터" / "TL_양품_갑판.zip"
    assert check_read_path(p, **colab) == p.resolve()


def test_output_dir_rules(tmp_path):
    work = tmp_path / "work"
    (work / "subsets").mkdir(parents=True)
    ok = check_new_output_dir(work / "subsets" / "e01-v1", work)
    assert ok == (work / "subsets" / "e01-v1").resolve()
    (work / "subsets" / "taken").mkdir()
    with pytest.raises(FileExistsError):
        check_new_output_dir(work / "subsets" / "taken", work)
    with pytest.raises(RealDataAccessDenied):
        check_new_output_dir(work / "elsewhere" / "x", work)
    with pytest.raises(RealDataAccessDenied):
        check_new_output_dir(work / "subsets" / ".." / ".." / "escape", work)
    with pytest.raises(RealDataAccessDenied):
        check_new_output_dir(work / "subsets" / "194.선박 도장 품질 측정 데이터" / "x", work)


def test_example_config_has_no_ids_or_personal_paths():
    text = (Path(__file__).resolve().parents[2] / "configs" / "data"
            / "data_paths.example.yaml").read_text(encoding="utf-8")
    assert "/Users/" not in text and "MyDrive/UNIST" not in text
    assert "mode: synthetic" in text

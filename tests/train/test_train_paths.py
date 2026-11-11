import json

import pytest

from training.paths import SYNTHETIC_MARKER, RealDataAccessDenied, check_data_source


def _subset(root, complete="c" * 64, marker=None):
    root.mkdir(parents=True)
    (root / "COMPLETE").write_text(complete + "\n")
    if marker is not None:
        (root / SYNTHETIC_MARKER).write_text(marker)
    return root


def _approval(path, complete="c" * 64, **extra):
    fields = {
        "subset_id": "sub-1",
        "complete_sha256": complete,
        "approved_by": "operator",
        "approved_at": "2026-10-24T12:00:00+09:00",
        "ref": "docs/REPRODUCIBILITY.md",
    }
    fields.update(extra)
    path.write_text("\n".join(f"{k}: '{v}'" for k, v in fields.items()) + "\n")
    return path


def test_synthetic_marker_is_accepted(tmp_path):
    root = _subset(tmp_path / "s", marker=json.dumps({"synthetic": True}))
    assert check_data_source(root, None) == "synthetic"


@pytest.mark.parametrize("marker", ["", "not json", json.dumps({"synthetic": False})])
def test_bad_marker_is_rejected(tmp_path, marker):
    root = _subset(tmp_path / "s", marker=marker)
    with pytest.raises(RealDataAccessDenied):
        check_data_source(root, None)


def test_real_root_without_approval_is_rejected(tmp_path):
    root = _subset(tmp_path / "content" / "drive" / "subsets" / "sub-1")
    with pytest.raises(RealDataAccessDenied):
        check_data_source(root, None)


def test_approval_must_match_complete(tmp_path):
    root = _subset(tmp_path / "s")
    with pytest.raises(RealDataAccessDenied):
        check_data_source(root, _approval(tmp_path / "a.yaml", complete="d" * 64))
    assert check_data_source(root, _approval(tmp_path / "b.yaml")) == "approved"


def test_incomplete_approval_is_rejected(tmp_path):
    root = _subset(tmp_path / "s")
    with pytest.raises(RealDataAccessDenied):
        check_data_source(root, _approval(tmp_path / "a.yaml", approved_by=""))


def test_cloudstorage_path_is_rejected_even_with_approval(tmp_path):
    root = _subset(tmp_path / "Library" / "CloudStorage" / "GoogleDrive-x" / "s")
    with pytest.raises(RealDataAccessDenied):
        check_data_source(root, _approval(tmp_path / "a.yaml"))

"""1024c 예외 시험 — 이 Mac 에서 승인된 라벨 ZIP 만 읽는다(원천 이미지 ZIP 은 여전히 거부)."""

import json
from pathlib import Path

import pytest
import yaml

from data.fixtures import FixtureSpec, make_synthetic_dataset, write_zip
from data.paths import (
    RealDataAccessDenied,
    approved_label_archives,
    check_audit_output_dir,
    check_label_archive,
    check_read_path,
    load_label_approval,
)
from data.run_label_audit import main


def _approval(tmp_path, roots, **over):
    raw = {"approved": True, "approved_label_roots": [str(r) for r in roots],
           "approval_ref": "docs/local/2026-10-24-kickoff/data_access_policy sha256 efbfd2cd"}
    raw.update(over)
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def world(tmp_path):
    make_synthetic_dataset(tmp_path / "fx", FixtureSpec(make_images=True), seed=3)
    labels = tmp_path / "fx" / "labels"
    # 같은 승인 폴더에 원천 ZIP 이 섞여 있어도 라벨 ZIP 만 열려야 한다.
    write_zip(labels / "TS_양품_갑판.zip", [("a.jpg", b"\xff\xd8")])
    (labels / "notes.txt").write_text("x")
    return tmp_path, labels


def test_missing_or_unapproved_config_is_refused(world):
    tmp, labels = world
    assert load_label_approval(tmp / "absent.yaml") is None
    for over in ({"approved": False}, {"approval_ref": ""}, {"approved_label_roots": []}):
        appr = load_label_approval(_approval(tmp, [labels], **over))
        with pytest.raises(RealDataAccessDenied):
            approved_label_archives(appr)


def test_only_label_zips_under_approved_roots(world):
    tmp, labels = world
    appr = load_label_approval(_approval(tmp, [labels]))
    names = [p.name for p in approved_label_archives(appr)]
    assert len(names) == 40 and all(n[:2] in ("TL", "VL") for n in names)
    assert "TS_양품_갑판.zip" not in names


def test_single_root_key_is_accepted(world):
    tmp, labels = world
    path = tmp / "single.yaml"
    path.write_text(yaml.safe_dump({"approved": True, "approved_label_root": str(labels),
                                    "approval_ref": "ref"}, allow_unicode=True), encoding="utf-8")
    assert len(approved_label_archives(load_label_approval(path))) == 40


def test_check_label_archive(world):
    tmp, labels = world
    appr = load_label_approval(_approval(tmp, [labels]))
    ok = labels / "TL_양품_갑판.zip"
    assert check_label_archive(ok, appr) == ok.resolve()
    for bad in (labels / "TS_양품_갑판.zip", labels / "notes.txt",
                tmp / "fx" / "images" / "TS_양품_갑판.zip", tmp / "elsewhere" / "TL_양품_갑판.zip"):
        with pytest.raises(RealDataAccessDenied):
            check_label_archive(bad, appr)


def test_general_guard_still_denies_drive_paths():
    p = Path.home() / "Library" / "CloudStorage" / "GoogleDrive-x" / "TL_양품_갑판.zip"
    with pytest.raises(RealDataAccessDenied):
        check_read_path(p, env={}, content_dir=Path("/nonexistent"))


def test_audit_output_dir_rules(tmp_path):
    base = tmp_path / "nova508_data"
    ok = check_audit_output_dir(base / "audit" / "20261024-v1", data_root=base)
    assert ok == (base / "audit" / "20261024-v1").resolve()
    (base / "audit" / "taken").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        check_audit_output_dir(base / "audit" / "taken", data_root=base)
    with pytest.raises(RealDataAccessDenied):
        check_audit_output_dir(base / "other" / "x", data_root=base)
    (base / "big.bin").write_bytes(b"0" * 2048)
    with pytest.raises(RealDataAccessDenied):
        check_audit_output_dir(base / "audit" / "v2", data_root=base, cap_bytes=1024)


def test_cli_probe_and_audit(world):
    tmp, labels = world
    cfg = _approval(tmp, [labels])
    base = tmp / "nova508_data"
    assert main(["probe", "--config", str(cfg), "--data-root", str(base),
                 "--out", str(base / "audit" / "p1")]) == 0
    probe = json.loads((base / "audit" / "p1" / "probe_summary.json").read_text())
    assert probe["archive_kind"] == "label" and probe["members"]["json"] > 0
    assert probe["structure"]["member_stem_equals_file_name_stem"] == 1.0
    assert main(["audit", "--config", str(cfg), "--data-root", str(base),
                 "--out", str(base / "audit" / "a1")]) == 0
    out = base / "audit" / "a1"
    assert {"audit_summary.json", "audit_detail.jsonl", "audit_images.csv", "archives.csv",
            "run.json"} <= {p.name for p in out.iterdir()}
    summary = json.loads((out / "audit_summary.json").read_text())
    assert summary["archives"]["present"] == 40
    # 원천 ZIP 은 열지 않았다
    run = json.loads((out / "run.json").read_text())
    assert run["skipped_non_label"] == ["TS_양품_갑판.zip", "notes.txt"]


def test_cli_refuses_without_config(tmp_path):
    assert main(["audit", "--config", str(tmp_path / "absent.yaml"), "--data-root",
                 str(tmp_path / "d"), "--out", str(tmp_path / "d" / "audit" / "x")]) == 2


def test_cli_refuses_dataless_files_and_writes_nothing(world, monkeypatch):
    import data.run_label_audit as cli

    tmp, labels = world
    cfg = _approval(tmp, [labels])
    base = tmp / "nova508_data"
    monkeypatch.setattr(cli, "is_dataless", lambda p: p.name.startswith("VL_"))
    assert main(["audit", "--config", str(cfg), "--data-root", str(base),
                 "--out", str(base / "audit" / "a1")]) == 4
    assert not (base / "audit" / "a1").exists()


def test_probe_reports_leading_slash(tmp_path):
    from data.run_label_audit import probe_archive

    make_synthetic_dataset(tmp_path, FixtureSpec(member_layout="rooted"), seed=3)
    path = max((tmp_path / "labels").glob("VL_*.zip"), key=lambda p: p.stat().st_size)
    probe = probe_archive(path)
    assert probe["members"]["leading_slash"] == probe["members"]["json"] > 0
    assert probe["structure"]["top_folders"] == 0


def test_probe_distinguishes_bom(tmp_path):
    from data.run_label_audit import probe_archive

    path = tmp_path / "VL_양품_갑판.zip"
    write_zip(path, [("/a.json", b'{"images": []}'), ("/b.json", b'\xef\xbb\xbf{"images": []}')])
    assert probe_archive(path)["json_encoding"] == {"utf-8": 1, "utf-8-sig": 1}

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from data.archives import load_archive_rules
from data.fixtures import FixtureSpec, make_synthetic_dataset, write_zip
from data.paths import DataPaths
from data.paths import RealDataAccessDenied as SourceAccessDenied
from data.prepare import FIXTURE_SUBSET, _archives, main, materialize, prepare
from training.importer import verify_subset
from training.paths import RealDataAccessDenied


def test_fixture_runs_from_source_to_native_and_yolo(tmp_path, capsys):
    out = tmp_path / "new-fixture"
    assert main(["fixture", "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    sealed = out / "prepared" / "subset"
    training = out / "training"
    assert report["images"] == 62 and report["counts"]["train"] == 48
    assert report["counts"]["val"] == 14 and report["boxes"] == 54
    assert verify_subset(sealed)
    assert (sealed / "COMPLETE").read_bytes() == (training / "COMPLETE").read_bytes()
    assert json.loads((training / ".nova508_synthetic").read_text()) == {"synthetic": True}
    classes = yaml.safe_load((training / "classes.yaml").read_text())
    assert [(c["aihub_id"], c["det_index"]) for c in classes["classes"]] == [(302, 0), (303, 1)]

    yolo = out / "yolo"
    view = yaml.safe_load((yolo / "data.yaml").read_text())
    assert Path(view["path"]) == yolo
    assert view["train"] == "images/train" and view["val"] == "images/val"
    assert view["nc"] == 2
    labels = set()
    with (training / "subset_images.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image = yolo / "images" / row["split"] / row["image_key"]
            assert image.read_bytes() == (training / row["tar_member"]).read_bytes()
            label = (yolo / "labels" / row["split"] / image.with_suffix(".txt").name)
            text = label.read_text()
            assert bool(text) == (row["category_ids"] != "101")
            labels.update(int(line.split()[0]) for line in text.splitlines())
    assert labels == {0, 1}
    with pytest.raises(SystemExit) as error:
        main(["fixture", "--out", str(out)])
    assert error.value.code == 2


def test_provider_zip_spelling_is_opt_in_and_nested(tmp_path):
    archive = tmp_path / "Training" / "라벨링데이터" / "TL_도막_손상_스크래치.zip"
    write_zip(archive, [])
    rules = load_archive_rules()
    with pytest.raises(ValueError, match="No recognized"):
        _archives(tmp_path, "label", rules)
    official = replace(rules, provider_spelling=True)
    assert _archives(tmp_path, "label", official) == [archive]
    write_zip(tmp_path / "TL_도막 손상_스크래치.zip", [])
    with pytest.raises(ValueError, match="same delivery"):
        _archives(tmp_path, "label", official)


def test_approved_mode_rejects_unapproved_path_config_before_reading(tmp_path, capsys):
    config = tmp_path / "data.yaml"
    config.write_text("mode: real\nruntime: colab\napproval: {}\n", encoding="utf-8")
    cfg = Path("configs/data/subset_scratch_flaking.yaml")
    out = tmp_path / "no-output"
    with pytest.raises(SystemExit) as error:
        main(["approved", "--paths", str(config), "--out", str(out),
              "--subset-config", str(cfg)])
    assert error.value.code == 2
    assert "approval" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("runtime", ["colab", "linux"])
def test_approved_archives_require_pinned_approval_again_at_import(tmp_path, monkeypatch, runtime):
    monkeypatch.setattr("data.paths.is_colab", lambda *args, **kwargs: runtime == "colab")
    monkeypatch.setattr("data.paths.platform.system", lambda: "Linux")
    src = tmp_path / "194.선박 도장 품질 측정 데이터"
    make_synthetic_dataset(src, FixtureSpec(n_ships=32, sessions_per_ship=8, make_images=True),
                           seed=13)
    for kind, group in (("labels", "Training"), ("images", "Validation")):
        root = src / kind
        nested = root / group
        nested.mkdir()
        for archive in root.glob("*.zip"):
            archive.rename(nested / archive.name.replace(" ", "_"))
    work = tmp_path / "work"
    roots = {
        "label_root": str((src / "labels").resolve()),
        "image_root": str((src / "images").resolve()),
        "work_root": str(work.resolve()),
    }
    record = {"by": "test", "at": "2000-01-01", "ref": "fixture"}
    if runtime == "linux":
        record.update({"runtime": "linux", "roots": roots})
    paths = DataPaths("real", runtime, record, src / "labels", src / "images", work)
    prepared = work / "subsets" / "pilot"
    if runtime == "linux":
        wrong = replace(paths, image_root=tmp_path / "outside")
        with pytest.raises(SourceAccessDenied, match="image_root"):
            prepare(prepared, wrong.label_root, wrong.image_root, FIXTURE_SUBSET, data_paths=wrong)
        with pytest.raises(SourceAccessDenied, match="source directories"):
            prepare(prepared, paths.label_root, wrong.image_root, FIXTURE_SUBSET, data_paths=paths)
        with pytest.raises(SourceAccessDenied, match="approval.runtime"):
            prepare(prepared, paths.label_root, paths.image_root, FIXTURE_SUBSET,
                    data_paths=replace(paths, approval={"by": "test", "at": "x", "ref": "colab"}))
        assert not prepared.exists()
    report = prepare(prepared, paths.label_root, paths.image_root, FIXTURE_SUBSET, data_paths=paths)
    assert report["source_images"] == 906
    assert not (prepared / "subset" / ".nova508_synthetic").exists()
    output = work / "runs" / "imported"
    with pytest.raises(RealDataAccessDenied, match="승인"):
        materialize(prepared, output)
    approval = tmp_path / "subset_approval.yaml"
    approved = {
        "subset_id": "pilot", "approved_by": "test", "approved_at": "2000-01-01",
        "ref": "fixture", "complete_sha256": "0" * 64,
    }
    approval.write_text(yaml.safe_dump(approved), encoding="utf-8")
    with pytest.raises(RealDataAccessDenied, match="complete_sha256"):
        materialize(prepared, output, approval)
    approved["complete_sha256"] = report["complete_sha256"]
    approval.write_text(yaml.safe_dump(approved), encoding="utf-8")
    assert materialize(prepared, output, approval, yolo=True)["images"] == 62

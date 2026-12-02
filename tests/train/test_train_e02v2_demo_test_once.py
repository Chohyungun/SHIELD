import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from training import e02v2_demo_test_once as n31
from training.data import Item
from training.evaluate import Detections, DuplicateFinalEval, read_ledger
from training.hashing import pretty_json_bytes, sha256_bytes
from training.store import publish_bytes

CODE = Path(__file__).resolve().parents[2]
COMMIT = "a" * 40
APPROVED = {
    "authorization": "APPROVED",
    "approved_by": "test",
    "approved_at": "test",
    "ref": "test",
}


def _write_doc(work, name, doc):
    payload = pretty_json_bytes(doc)
    path = work / "approvals" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    work, vm = tmp_path / "work", tmp_path / "vm"
    model_paths = {}
    for i, model in enumerate(n31.MODELS):
        directory = work / "e02v2" / model.family / model.tag
        source = torch.nn.Linear(1, 1)
        with torch.no_grad():
            source.weight.fill_(i)
            source.bias.zero_()
        buffer = io.BytesIO()
        torch.save(source.state_dict(), buffer)
        raw = publish_bytes(buffer.getvalue(), directory, n31.RAW_NAME)
        checkpoint = {
            "path": n31.RAW_NAME,
            "sha256": raw.sha256,
            "arch_yaml": "yolo11s.yaml",
            "nc": 2,
            "input_wh": [640, 640],
            "aihub_ids_in_output_order": list(n31.demo.CLASSES),
        }
        report = {
            "run_tag": model.tag,
            "code_commit": model.commit,
            "arch": "yolo11s",
            "input_wh": [640, 640],
            "mosaic": 1.0,
            "mosaic_off_epochs": 40,
            "subset_complete": n31.demo.COMPLETE,
            "val_images": 691,
            "seed": model.seed,
            "pretrained_sha256": "b" * 64,
            "checkpoints": {"raw": checkpoint, "ema": {"path": "demo_last_ema.pt"}},
        }
        if model.group == "pooled":
            report |= {"epochs_planned": 100, "epochs_done": 100, "precision": "amp_bf16"}
        else:
            report |= {
                "rounds_planned": 20,
                "rounds_done": 20,
                "local_epochs": 5,
                "precision_arg": "amp_bf16",
            }
        if model.group == "local":
            report["silos"] = [model.tag.removeprefix("local_")]
        publish_bytes(pretty_json_bytes(report), directory, "val_report.json")
        model_paths[model.key] = raw.path
    proposal = n31.draft(work, COMMIT)
    digest = _write_doc(work, n31.BASE + ".json", proposal | APPROVED)
    monkeypatch.setattr(n31, "local_cache_dir", lambda *_: vm)
    monkeypatch.setattr(n31, "_require_gpu", lambda: (torch.device("cpu"), "synthetic", "l4"))
    monkeypatch.setattr(n31, "build_model", lambda *a, **k: torch.nn.Linear(1, 1))
    return work, vm, proposal, digest, model_paths


def _score_fixture(monkeypatch, work, *, broken_model=None):
    output = work / n31.FOLDER
    test = [
        Item(s, "synthetic", 10, 10, s, "test", f"group-{s}", False, ((0, 1, 1, 4, 4),))
        for s in n31.SILOS
    ]
    holdout = [Item("normal", "synthetic", 10, 10, "holdout", "holdout", "group-h", True, ())]
    stages = []
    calls = []

    def cases(*args):
        assert (output / "started.json").is_file()
        assert list((output / "claims").glob("*.json"))
        assert read_ledger(output / "access.jsonl")[-1][0]["event"] == "claim"
        stages.append(1)
        return args[1], test, holdout

    def predict(model, items, **kwargs):
        index = int(model.weight.item())
        calls.append(index)
        if index == broken_model:
            raise FileNotFoundError("synthetic interrupted inference")
        assert items == test + holdout
        (post,) = kwargs["posts"]
        assert (post.mode, post.iou) == ("eval", 0.7)
        return [
            {
                item.image_key: Detections(
                    np.array([[1.0, 1.0, 5.0, 5.0]]),
                    np.array([0.1 if item.image_key == "s3" else 0.9]),
                    np.array([0]),
                )
                for item in items
            }
        ]

    monkeypatch.setattr(n31, "_frozen_cases", cases)
    monkeypatch.setattr(n31, "predict", predict)
    return stages, calls


def test_complete_seven_models_once_with_fixed_cohorts(campaign, monkeypatch):
    work, vm, proposal, digest, _ = campaign
    assert proposal["authorization"] == "DRAFT" and len(proposal["models"]) == 7
    staged, calls = _score_fixture(monkeypatch, work)
    result = n31.run(work, vm, CODE, COMMIT, digest)
    report = json.loads(result.path.read_bytes())
    assert staged == [1] and calls == list(range(7))
    assert report["label"] == "val 로 고른 설정, 시험셋 1회 채점"
    output = work / n31.FOLDER
    assert len(report["scores"]) == 7
    assert len(read_ledger(output / "access.jsonl")) == 14
    key = n31.MODELS[4].key
    metrics = json.loads((output / "scores" / f"{key}.json").read_bytes())["metrics"]
    assert (metrics["test"]["tp"], metrics["test"]["fp"], metrics["test"]["fn"]) == (2, 0, 1)
    assert metrics["test"]["recall"] == pytest.approx(2 / 3)
    assert metrics["test"]["precision"] == 1 and metrics["test"]["f1"] == 0.8
    assert metrics["test"]["map50"] == pytest.approx(1)
    assert metrics["test"]["map50_95"] == pytest.approx(1)
    assert metrics["test"]["photo_matches"] == 2 and metrics["test"]["normal_alarm_rate"] is None
    assert metrics["holdout"]["tp"] == 0 and metrics["holdout"]["normal_alarm_rate"] == 1
    assert metrics["combined_supplement"]["fp"] == 1
    assert metrics["own_test"] == metrics["s1"]
    assert metrics["other_test"]["images"] == 2
    summaries = list(csv.DictReader((output / "summary.csv").read_text().splitlines()))
    assert {row["stat"] for row in summaries if row["model"] == "g/gseed1/gseed2"} == {
        "mean",
        "min",
        "max",
    }
    with pytest.raises(DuplicateFinalEval, match="completed score"):
        n31.run(work, vm, CODE, COMMIT, digest)
    assert calls == list(range(7))


@pytest.mark.parametrize("failure", ["missing", "draft", "digest", "point", "checkpoint", "census"])
def test_refuses_invalid_approve_before_claim_or_dataset(campaign, monkeypatch, failure):
    work, vm, proposal, digest, paths = campaign
    name = n31.BASE + ".json"
    monkeypatch.setattr(n31, "_frozen_cases", pytest.fail)
    if failure == "missing":
        (work / "approvals" / name).unlink()
    elif failure == "draft":
        digest = _write_doc(work, name, proposal)
    elif failure == "digest":
        digest = "c" * 64
    elif failure == "point":
        digest = _write_doc(
            work, name, proposal | APPROVED | {"operating_point": n31.OPERATING | {"conf": 0.2}}
        )
    elif failure == "checkpoint":
        next(iter(paths.values())).write_bytes(b"changed")
    else:
        digest = _write_doc(
            work, name, proposal | APPROVED | {"image_counts": {"test": 1, "holdout": 1}}
        )
    with pytest.raises((PermissionError, FileNotFoundError)):
        n31.run(work, vm, CODE, COMMIT, digest)
    assert not (work / n31.FOLDER).exists()


def test_local_completion_and_live_scoring_point_are_checked(campaign, monkeypatch):
    work, vm, _, digest, _ = campaign
    monkeypatch.setattr(n31, "_frozen_cases", pytest.fail)
    local = n31.MODELS[4]
    path = work / "e02v2" / local.family / local.tag / "val_report.json.complete.json"
    receipt = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        n31.draft(work, COMMIT)
    path.write_bytes(receipt)
    base_load = n31.load_config
    monkeypatch.setattr(
        n31, "load_config", lambda paths, opts: base_load(paths, [*opts, "eval.nms_iou=0.6"])
    )
    with pytest.raises(PermissionError, match="Live scorer"):
        n31.run(work, vm, CODE, COMMIT, digest)


def test_infrastructure_resume_checks_ledger_and_never_repeats_completed_scores(
    campaign, monkeypatch
):
    work, vm, _, digest, _ = campaign
    _, calls = _score_fixture(monkeypatch, work, broken_model=1)
    with pytest.raises(FileNotFoundError):
        n31.run(work, vm, CODE, COMMIT, digest)
    assert calls == [0, 1]
    with pytest.raises(DuplicateFinalEval, match="reviewed resume SHA"):
        n31.run(work, vm, CODE, COMMIT, digest)
    proposal = n31.resume_draft(work, COMMIT, digest)
    name = n31.BASE + "_resume_1.json"
    wrong = proposal | APPROVED | {"reason": "artifact_unavailable", "claims": {}}
    wrong_sha = _write_doc(work, name, wrong)
    with pytest.raises(PermissionError, match="resume differs"):
        n31.run(work, vm, CODE, COMMIT, digest, resume_sha=wrong_sha)
    approved = proposal | APPROVED | {"reason": "artifact_unavailable"}
    resumed_sha = _write_doc(work, name, approved)
    staged, resumed_calls = _score_fixture(monkeypatch, work)
    n31.run(work, vm, CODE, COMMIT, digest, resume_sha=resumed_sha)
    assert staged == [1] and resumed_calls == list(range(1, 7))
    rows = [row for row, _ in read_ledger(work / n31.FOLDER / "access.jsonl")]
    assert sum(row["event"] == "resume" for row in rows) == 1
    retry = next(row for row in rows if "reopened_from" in row)
    assert retry["reopened_from"] == proposal["claims"][retry["model_id"]]


def test_published_score_is_adopted_on_resume_without_inference(campaign, monkeypatch):
    work, vm, _, digest, _ = campaign
    _, calls = _score_fixture(monkeypatch, work)
    completed_once = n31._score_once

    def crash_after_score(*args, **kwargs):
        from training import e02v2_eval

        def append(path, row, check=None):
            if row["event"] == "complete":
                raise OSError("synthetic interruption before ledger completion")
            return n31.append_access_row(path, row, check=check)

        with monkeypatch.context() as ctx:
            ctx.setattr(e02v2_eval, "append_access_row", append)
            return completed_once(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(n31, "_score_once", crash_after_score)
        with pytest.raises(OSError, match="synthetic interruption"):
            n31.run(work, vm, CODE, COMMIT, digest)
    proposal = n31.resume_draft(work, COMMIT, digest)
    resume_sha = _write_doc(
        work, n31.BASE + "_resume_1.json", proposal | APPROVED | {"reason": "connection_lost"}
    )
    n31.run(work, vm, CODE, COMMIT, digest, resume_sha=resume_sha)
    assert calls == list(range(7))
    rows = [row for row, _ in read_ledger(work / n31.FOLDER / "access.jsonl")]
    assert any(row.get("adopted") is True for row in rows)


def test_stages_only_approved_silo_test_and_holdout_members(tmp_path, monkeypatch):
    import tarfile
    from types import SimpleNamespace

    work = tmp_path / "work"
    source = work / "subsets" / n31.demo.SUBSET
    source.mkdir(parents=True)
    rows = []
    with tarfile.open(source / "mixed.tar", "w") as archive:
        for split, bucket in (
            ("train", "s1"),
            ("val", "s1"),
            ("test", "s1"),
            ("test", "s2"),
            ("test", "s3"),
            ("holdout", "holdout"),
        ):
            key = f"{split}-{bucket}"
            data = key.encode()
            entry = tarfile.TarInfo(f"images/{key}.jpg")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
            rows.append(
                {
                    "image_key": key,
                    "scheme": "noniid",
                    "split": split,
                    "bucket": bucket,
                    "task_det": 1,
                    "width": 10,
                    "height": 10,
                    "category_ids": 101,
                    "group_id": key,
                    "tar_shard": "mixed.tar",
                    "tar_member": entry.name,
                    "image_sha256": sha256_bytes(data),
                }
            )
    table = source / "subset_images.csv"
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (source / "annotations.jsonl").write_text("")
    (source / "classes.yaml").write_bytes(
        pretty_json_bytes(
            {
                "class_map_version": "synthetic",
                "classes": [
                    {"det_index": i, "aihub_id": category}
                    for i, category in enumerate(n31.demo.CLASSES)
                ],
            }
        )
    )
    (source / "meta.json").write_text("{}")
    manifest = b"".join(
        f"{sha256_bytes(p.read_bytes())}  {p.name}\n".encode() for p in sorted(source.iterdir())
    )
    (source / "SHA256SUMS").write_bytes(manifest)
    complete = sha256_bytes(manifest)
    (source / "COMPLETE").write_text(complete + "\n")
    _write_doc(
        work,
        n31.BASE + ".json",
        APPROVED
        | {
            "subset_id": n31.demo.SUBSET,
            "complete_sha256": complete,
        },
    )
    approval = work / "approvals" / (n31.BASE + ".json")
    monkeypatch.setattr(n31.demo, "COMPLETE", complete)
    monkeypatch.setattr(n31, "EXPECTED", {"test": 3, "holdout": 1})
    original = tarfile.TarFile.extractfile
    opened = []

    def spy(archive, entry):
        opened.append(entry.name)
        return original(archive, entry)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", spy)

    cfg = SimpleNamespace(data=SimpleNamespace(scheme="noniid"))
    monkeypatch.setattr(n31, "TABLE_SHA", "e" * 64)
    with pytest.raises(PermissionError, match="index differs"):
        n31._frozen_cases(work, tmp_path / "scratch", cfg, approval)
    assert opened == []
    monkeypatch.setattr(n31, "TABLE_SHA", sha256_bytes(table.read_bytes()))
    _, test, holdout = n31._frozen_cases(work, tmp_path / "scratch", cfg, approval)
    assert {row.bucket for row in test} == set(n31.SILOS)
    assert [row.split for row in holdout] == ["holdout"]
    assert set(opened) == {
        "images/test-s1.jpg",
        "images/test-s2.jpg",
        "images/test-s3.jpg",
        "images/holdout-holdout.jpg",
    }

"""폰 기준 자료(봉인된 val 50장 추출 · 기준 검출) 합성 시험. 실데이터 · 실제 모델 · 기기 호출 없음."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pytest

from export import e01_phone_ref as ref
from export import e01_phone_ref_job as ref_job
from export.e01_checkpoint import TARGETS
from export.e01_common import digest, json_bytes, new_bytes, new_json, sha256_file, strict_json
from export.e01_data import prepare
from export.e01_process import write_result
from export.e01_publish import publish, verify

TARGET = TARGETS[0]
SCORES = {"fp16": 0.9, "int8": 0.8}


class FakeRunner:
    """원본 8×8 이미지의 [0,0,4,4] 상자 하나를 내는 대역(정규화 cxcywh + 점수)."""

    def __init__(self, score):
        self.score, self.calls = score, 0

    def run(self, x):
        self.calls += 1
        raw = np.zeros((1, 5, 8400), np.float32)
        raw[0, :, 0] = [0.25, 0.25, 0.5, 0.5, self.score]
        return [raw]


def deadline():
    return time.monotonic() + 120


def write_publication(drive, selection_file, config_sha, *, mutate=None):
    """단계 A 게시본의 최소 모양(FedAvg 폴더 + 비공개 선택표)을 게시 코드로 만든다."""
    source = drive.parent / f"pub-src-{len(list(drive.parent.iterdir()))}"
    source.mkdir()
    selection_sha = sha256_file(selection_file)
    sources = {"private/selection_private.json": selection_file}
    artifacts = []
    for precision in ("fp32", "fp16", "int8", "int8io"):
        model = source / f"e01_{precision}.tflite"
        model.write_bytes(f"synthetic {precision} model".encode())
        side = {"artifact_sha256": sha256_file(model), "model_id": f"synthetic-{precision}",
                "precision": precision,
                "thresholds": {"score": .25, "iou": .7, "max_det": 300, "status": "synthetic"}}
        artifacts.append({"file": model.name, "sidecar": model.with_suffix(".json").name,
                          "precision": precision, "sha256": side["artifact_sha256"],
                          "model_id": side["model_id"], "bytes": model.stat().st_size,
                          "auxiliary": precision == "int8io", "_side": side})
    manifest = {"schema": "nova508.e01.export/v1",
                "source": {"run_id": TARGET.run_id, "checkpoint_sha256": TARGET.file_sha256,
                           "model_state_sha256": TARGET.state_sha256, "config_sha256": config_sha},
                "data": {"selection_sha256": selection_sha}, "artifacts": artifacts,
                "val": {"decision": {"deployment_precision": "fp16"}}}
    if mutate:
        mutate(manifest, source)
    for a in artifacts:
        side = a.pop("_side")
        a["sidecar_sha256"] = new_json(source / a["sidecar"], side)
        sources[f"{TARGET.run_id}/{a['file']}"] = source / a["file"]
        sources[f"{TARGET.run_id}/{a['sidecar']}"] = source / a["sidecar"]
    new_json(source / "export_manifest.json", manifest)
    sources[f"{TARGET.run_id}/export_manifest.json"] = source / "export_manifest.json"
    destination = drive / "exports/e01" / ref.PUBLICATION_ID
    marker = publish(sources, destination, ref.PUBLICATION_ID, deadline=deadline())
    return destination, marker["sha256sums_sha256"]


def write_approval(path, selection_sha, complete_sha, **changes):
    doc = {"subset_id": ref.SUBSET_ID, "complete_sha256": complete_sha,
           "approved_by": "synthetic reviewer", "approved_at": "2026-11-27T00:00:00+09:00",
           "ref": "synthetic approval", "scope": "phone_import_val50",
           "selection_sha256": selection_sha}
    doc.update(changes)
    for key in [k for k, v in doc.items() if v is None]:
        doc.pop(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(doc))
    return path, sha256_file(path)


@pytest.fixture
def world(subset_factory, train_cfg, tmp_path, monkeypatch):
    from training.config import config_sha256

    made, rows = subset_factory()
    prepared = prepare(made, tmp_path / "stage-a-data", train_cfg, None, deadline=deadline())
    drive = tmp_path / "drive"
    subset = drive / "subsets" / ref.SUBSET_ID
    subset.parent.mkdir(parents=True)
    shutil.copytree(made, subset)
    selection_sha = sha256_file(prepared.private_file)
    monkeypatch.setattr(ref, "SELECTION_SHA256", selection_sha)
    config_sha = config_sha256(train_cfg)
    publication, sums = write_publication(drive, prepared.private_file, config_sha)
    complete = prepared.identity["subset_complete_sha256"]
    approval, approval_sha = write_approval(drive / "approvals/phone.json", selection_sha, complete)
    return {"drive": drive, "subset": subset, "rows": rows, "publication": publication,
            "sums": sums, "selection_file": prepared.private_file, "selection_sha": selection_sha,
            "approval": approval, "approval_sha": approval_sha, "complete": complete,
            "config_sha": config_sha, "cfg": train_cfg, "tmp": tmp_path}


def test_extracts_only_sealed_fifty_and_writes_references(world, monkeypatch):
    from mobile.tools.e01_phone_agreement import compare
    from mobile.tools.e01_phone_common import approved_images, image_manifest, verified_model

    bundle = ref.read_publication(world["publication"], world["sums"])
    wanted = {r["tar_member"] for r in bundle["rows"]}
    assert len(wanted) == 50 and {r["split"] for r in bundle["rows"]} == {"val"}
    opened = []
    original = tarfile.TarFile.extractfile

    def recording(tf, member):
        opened.append(member.name)
        return original(tf, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", recording)
    out = world["tmp"] / "phone_reference"
    items = ref.prepare_inputs(world["subset"], out, bundle, world["cfg"], world["approval"],
                               world["approval_sha"], deadline=deadline())
    # train · test · 보류 · 선택되지 않은 val 멤버는 한 번도 열리지 않는다.
    assert sorted(opened) == sorted(wanted)
    names = {r["alias"] for r in bundle["rows"]}
    assert {p.name for p in (out / "images").iterdir()} == names
    assert all(sha256_file(out / "images" / r["alias"]) == r["image_sha256"] for r in bundle["rows"])
    runners = {p: FakeRunner(s) for p, s in SCORES.items()}
    counts = ref.make_references(out, items, bundle, world["cfg"].eval, runners, deadline=deadline())
    assert counts == {"images": 50, "inferences": 100, "extracted_images": 50,
                      "input_tensor_sha256": counts["input_tensor_sha256"],
                      "test_holdout_images_decoded": 0, "train_images_decoded": 0}
    assert len(counts["input_tensor_sha256"]) == 50 and all(r.calls == 50 for r in runners.values())
    labels = strict_json((out / "labels.json").read_bytes())
    source_rows = {r["image_key"]: r for r in world["rows"]}
    for row in bundle["rows"]:
        normal = source_rows[row["image_key"]]["category_ids"] == "101"
        assert labels["images"][row["alias"]] == {
            "sha256": row["image_sha256"], "width": 8, "height": 8,
            "boxes": [] if normal else [[1.0, 1.0, 4.0, 4.0, 0]]}
    assert labels["schema"] == "nova508.e01.phone_labels/v1" and labels["frame"] == "exif_applied"
    references = {}
    for precision, score in SCORES.items():
        doc = references[precision] = strict_json((out / f"reference_{precision}.json").read_bytes())
        assert (doc["schema"], doc["frame"], doc["confidence"], doc["selection_sha256"]) == (
            "nova508.e01.phone_reference/v1", "exif_applied", .25, world["selection_sha"])
        assert doc["model_sha256"] == bundle["artifacts"][precision]["sha256"]
        assert set(doc["images"]) == names
        for image in doc["images"].values():
            assert image["n_det"] == len(image["dets"]) == 1 and image["width"] == 8
            assert image["dets"][0][:4] == pytest.approx([0, 0, 4, 4], abs=1e-4)
            assert image["dets"][0][4:] == [pytest.approx(score), 0]
    # 같은 승인 파일 · 같은 폴더를 폰 도구의 실사진 검사와 일치 비교가 그대로 받는다.
    phone_bundle = verified_model(world["publication"], ref.PUBLICATION_ID, "fedavg", ("fp16", "int8"))
    files = approved_images(phone_bundle, world["approval"], out / "images")
    inputs = image_manifest(files, "real", phone_bundle["selection_sha256"])
    frames = [{"i": i, "warmup": i == 0, "n_det": 1, "src": {"ref": p.name, "w": 8, "h": 8},
               "dets": [[0, 0, 4, 4, .9, 0]]} for i, p in enumerate(files)]
    phone = {"schema": "nova508.e01.phone_detections/v1", "kind": "real",
             "selection_sha256": world["selection_sha"],
             "model_sha256": bundle["artifacts"]["fp16"]["sha256"], "frames": frames}
    result = compare(phone, inputs, references["fp16"], labels)
    assert result["status"] == "complete" and result["map_computed"] is False
    assert result["totals_uncapped"] == {"images_included": 50, "phone_detections": 50,
                                         "reference_detections": 50, "matched": 50}
    with pytest.raises(ValueError, match="reference model/operating point"):
        compare(phone, inputs, references["int8"], labels)


@pytest.mark.parametrize("problem", ["forty_nine", "duplicate", "test_row", "holdout_row"])
def test_selection_must_be_exactly_fifty_val_rows(world, monkeypatch, problem):
    doc = strict_json(world["selection_file"].read_bytes())
    phone = doc["selected"]["phone"]
    if problem == "forty_nine":
        phone.pop()
    elif problem == "duplicate":
        phone[-1] = phone[0]
    else:
        row = next(r for r in doc["rows"] if r["alias"] == phone[0])
        row["split"] = "test" if problem == "test_row" else "holdout"
        if problem == "holdout_row":
            row["bucket"] = "holdout"
    changed = world["tmp"] / "selection_changed.json"
    monkeypatch.setattr(ref, "SELECTION_SHA256", new_json(changed, doc))
    drive = world["tmp"] / "drive2"
    drive.mkdir()
    publication, sums = write_publication(drive, changed, world["config_sha"])
    with pytest.raises(ValueError, match="exactly 50|only val rows"):
        ref.read_publication(publication, sums)


@pytest.mark.parametrize("problem,match", [
    ("selection_sha", "frozen phone selection SHA"), ("sums", "SHA256SUMS mismatch"),
    ("model_bytes", "model/sidecar SHA"), ("score", "operating point"),
    ("deployment", "FedAvg publication identity"), ("checkpoint", "FedAvg publication identity")])
def test_publication_identity_refusals(world, monkeypatch, problem, match):
    def mutate(manifest, source):
        if problem == "model_bytes":
            (source / "e01_fp16.tflite").write_bytes(b"another model")
        elif problem == "score":
            next(a for a in manifest["artifacts"] if a["precision"] == "int8")[
                "_side"]["thresholds"]["score"] = .2
        elif problem == "deployment":
            manifest["val"]["decision"]["deployment_precision"] = "int8"
        elif problem == "checkpoint":
            manifest["source"]["checkpoint_sha256"] = "0" * 64

    drive = world["tmp"] / "drive2"
    drive.mkdir()
    publication, sums = write_publication(drive, world["selection_file"], world["config_sha"],
                                          mutate=mutate)
    if problem == "selection_sha":
        monkeypatch.setattr(ref, "SELECTION_SHA256", "0" * 64)
    with pytest.raises(ValueError, match=match):
        ref.read_publication(publication, "0" * 64 if problem == "sums" else sums)


@pytest.mark.parametrize("problem,match", [
    ("missing", "approval required"), ("file_sha", "approval file SHA"),
    ("scope", "scope/selection/subset"), ("selection", "scope/selection/subset"),
    ("complete", "scope/selection/subset"), ("subset_id", "scope/selection/subset"),
    ("no_approver", "incomplete phone approval")])
def test_approval_refused_before_any_extraction(world, monkeypatch, problem, match):
    bundle = ref.read_publication(world["publication"], world["sums"])
    path, sha = world["approval"], world["approval_sha"]
    other = world["drive"] / "approvals/other.json"
    if problem == "missing":
        path = other
    elif problem == "file_sha":
        sha = "0" * 64
    else:
        changes = {"scope": {"scope": "training"}, "selection": {"selection_sha256": "0" * 64},
                   "complete": {"complete_sha256": "0" * 64}, "subset_id": {"subset_id": "other"},
                   "no_approver": {"approved_by": None}}[problem]
        path, sha = write_approval(other, world["selection_sha"], world["complete"], **changes)

    def forbidden(*args, **kwargs):
        raise AssertionError("image bytes opened before approval")

    monkeypatch.setattr(tarfile, "open", forbidden)
    out = world["tmp"] / "phone_reference"
    with pytest.raises(ValueError, match=match):
        ref.prepare_inputs(world["subset"], out, bundle, world["cfg"], path, sha, deadline=deadline())
    assert not out.exists()


@pytest.mark.parametrize("problem,match", [
    ("table_sha", "differs from subset"), ("member_bytes", "selected image SHA mismatch"),
    ("metadata", "subset metadata SHA mismatch"), ("complete", "COMPLETE/SHA256SUMS"),
    ("existing_output", None)])
def test_subset_mismatch_stops(world, problem, match):
    bundle = ref.read_publication(world["publication"], world["sums"])
    subset, out = world["subset"], world["tmp"] / "phone_reference"
    if problem == "table_sha":
        bundle["rows"][0] = {**bundle["rows"][0], "image_sha256": "0" * 64}
    elif problem == "member_bytes":
        # 표와 SHA256SUMS는 그대로 두고 shard 안의 선택된 한 장만 바꾼다(멤버 단위 SHA가 잡아야 한다).
        target = bundle["rows"][0]["tar_member"]
        with tarfile.open(subset / "images.tar") as tf:
            members = [(m, tf.extractfile(m).read()) for m in tf.getmembers()]
        with tarfile.open(subset / "images.tar", "w") as tf:
            for member, data in members:
                data = b"changed" if member.name == target else data
                info = tarfile.TarInfo(member.name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    elif problem == "metadata":
        with (subset / "annotations.jsonl").open("ab") as f:
            f.write(b"\n")
    elif problem == "complete":
        (subset / "COMPLETE").write_text("0" * 64 + "\n")
    else:
        out.mkdir()
    approval, approval_sha = world["approval"], world["approval_sha"]
    if problem == "complete":
        approval, approval_sha = write_approval(world["drive"] / "approvals/other.json",
                                                world["selection_sha"], world["complete"])
    expected = FileExistsError if match is None else (ValueError, PermissionError)
    with pytest.raises(expected, match=match):
        ref.prepare_inputs(subset, out, bundle, world["cfg"], approval, approval_sha,
                           deadline=deadline())
    assert match is None or not (out / "images").exists() or problem == "member_bytes"


def test_source_file_rejects_links_below_root_only(tmp_path):
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    (real / "sub/file.json").write_text("{}")
    (real / "link.json").symlink_to(real / "sub/file.json")
    (real / "linkdir").symlink_to(real / "sub")
    assert ref.source_file(real, "sub/file.json").is_file()
    for name in ("link.json", "linkdir/file.json", "sub/missing.json"):
        with pytest.raises(ValueError):
            ref.source_file(real, name)
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    with pytest.raises(ValueError):
        ref.source_file(alias, "sub/file.json")
    # 루트 위 조상이 링크인 것은 호출자가 정한 마운트 경로다.
    assert ref.source_file(alias / "sub", "file.json").is_file()


def phone_params(world, job_id="phone-job"):
    vm = world["tmp"] / "vm"
    return {"schema": "nova508.e01.phone_ref_job/v1", "job_id": job_id, "device": "cpu",
            "drive_work": str(world["drive"]), "vm_root": str(vm),
            "export_root": str(vm / "export"), "training_root": str(vm / "training"),
            "training_tar_sha256": "a" * 64, "export_tar_sha256": "b" * 64,
            "export_commit": "c" * 40, "approval_file": str(world["approval"]),
            "approval_sha256": world["approval_sha"], "subset_id": ref.SUBSET_ID,
            "subset_complete_sha256": world["complete"],
            "publication_sha256sums_sha256": world["sums"],
            "started_monotonic": time.monotonic()}


@pytest.mark.parametrize("problem", ["ok", "existing", "approval_outside", "no_publication_key",
                                     "old_schema", "gpu"])
def test_phone_job_parameters(world, problem):
    p = phone_params(world)
    if problem == "existing":
        (world["drive"] / "exports/e01_phone" / p["job_id"]).mkdir(parents=True)
    elif problem == "approval_outside":
        other = world["drive"] / "phone.json"
        other.write_bytes(world["approval"].read_bytes())
        p["approval_file"] = str(other)
    elif problem == "no_publication_key":
        p.pop("publication_sha256sums_sha256")
    elif problem == "old_schema":
        p["schema"] = "nova508.e01.job/v1"
    elif problem == "gpu":
        p["device"] = "cuda"
    path = world["tmp"] / "parameters.json"
    new_json(path, p)
    if problem == "ok":
        assert ref_job.parameters(path) == p
    else:
        with pytest.raises((ValueError, FileExistsError)):
            ref_job.parameters(path)


def load_mobile_fakes():
    path = Path(__file__).resolve().parents[2] / "mobile/conftest.py"
    spec = importlib.util.spec_from_file_location("e01_mobile_test_fakes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compute_publish_then_phone_tool_and_agreement(world, monkeypatch, frozen_root):
    """Colab 계산 → 새 폴더 게시 → 검증 → 폰 도구(가짜 adb) → 일치 비교를 한 번에 잇는다."""
    from export import e01_bundle, e01_job, e01_training, runners
    from mobile.tools import e01_phone_job as phone_job
    from mobile.tools.e01_phone_agreement import compare
    from mobile.tools.e01_phone_common import read_json

    drive, cfg = world["drive"], world["cfg"]
    from training.config import config_sha256

    config = drive / "runs" / TARGET.run_id / "config.json"
    data = json_bytes({"config": cfg.model_dump(mode="json"), "config_sha256": config_sha256(cfg)})
    new_bytes(config, data)
    new_bytes(config.with_name("config.json.sha256"), f"{digest(data)}  config.json\n".encode())
    new_json(config.with_name("config.json.complete.json"),
             {"name": "config.json", "size": len(data), "sha256": digest(data)})
    p = phone_params(world)
    # Colab 의 Drive 마운트처럼 작업 폴더 위 조상에 링크가 있는 경로로 실행한다(1127c-1 실패의 회귀 시험).
    mount = world["tmp"] / "mount"
    mount.symlink_to(world["tmp"], target_is_directory=True)
    p["drive_work"] = str(mount / "drive")
    p["approval_file"] = str(mount / "drive/approvals/phone.json")
    assert Path(p["drive_work"]).resolve() != Path(p["drive_work"]).absolute()
    assert ref_job.parameters(_params_file(world, p, "parameters-linked.json")) == p
    job = Path(p["vm_root"])
    e01_job.launch_probe(p)  # 사전 게시 · 재검사는 실제 게시 코드로 수행한다.
    for name, commit in (("export", p["export_commit"]), ("training", e01_training.TRAINING_COMMIT)):
        new_json(Path(p[f"{name}_root"]) / ".e01_bundle.json",
                 {"commit": commit, "tar_sha256": p[f"{name}_tar_sha256"]})
    monkeypatch.setattr(e01_bundle, "verify_export_dir", lambda *args: None)
    monkeypatch.setattr(e01_training, "activate", lambda *args: None)
    monkeypatch.setattr(ref_job, "verify_environment", lambda: {"python": "synthetic"})
    loaded = []

    def fake_runner(path, threads=1):
        precision = Path(path).stem.rsplit("_", 1)[1]
        loaded.append((precision, sha256_file(path), threads))
        return FakeRunner(SCORES[precision])

    monkeypatch.setattr(runners, "LiteRtRunner", fake_runner)
    payload = ref_job.compute(p)
    assert sorted(x[0] for x in loaded) == ["fp16", "int8"] and {x[2] for x in loaded} == {1}
    assert len(payload["files"]) == 53
    manifest = strict_json((job / "phone_reference/manifest.json").read_bytes())
    assert manifest["counts"]["test_holdout_images_decoded"] == 0
    assert manifest["selection_sha256"] == world["selection_sha"]
    assert manifest["publication_sha256sums_sha256"] == world["sums"]
    assert manifest["deployment_precision"] == "fp16"
    assert manifest["int8_role"] == "reference_only_not_deployment"
    assert manifest["model_sha256"] == {x[0]: x[1] for x in loaded}
    write_result(job / "results/phone_compute.json", p["job_id"], "phone_compute", payload)
    marker = ref_job.publish_job(p)
    destination = drive / "exports/e01_phone" / p["job_id"]
    assert marker["files"] == 54 and verify(destination, p["job_id"], scope="e01_phone") == marker
    with pytest.raises(ValueError):
        verify(destination, p["job_id"])  # 단계 A 범위의 게시본으로 읽히지 않는다.
    with pytest.raises(FileExistsError):
        ref_job.parameters(_params_file(world, p))
    # 게시 폴더(= Mac 사본과 같은 구조)를 폰 도구가 그대로 받는다.
    fakes = load_mobile_fakes()
    apk = world["tmp"] / "s1.apk"
    apk.write_bytes(b"synthetic APK")
    monkeypatch.setattr(phone_job, "S1_APK_SHA16", digest(apk.read_bytes())[:16])
    monkeypatch.setattr(phone_job.time, "sleep", lambda seconds: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("actual subprocess forbidden")

    monkeypatch.setattr(subprocess, "run", forbidden)
    fake = fakes.FakeAdb(apk)
    out = world["tmp"] / "phone_out"
    args = phone_job.parser().parse_args([
        "--publication", str(world["publication"]), "--publication-id", ref.PUBLICATION_ID,
        "--job-id", "real-job", "--precisions", "fp16,int8", "--accels", "cpu", "--reps", "1",
        "--kind", "real", "--approval", str(world["approval"]),
        "--images", str(destination / "images"), "--apk", str(apk), "--serial", "SECRET-SERIAL",
        "--out", str(out)])
    result = phone_job.run_job(args, runner=fake)
    assert result["status"] == "ok", result.get("reason")
    assert result["cleanup"]["verified_zero"] and result["refused_commands"] == []
    inputs = read_json(out / "input_manifest.json")
    labels = read_json(destination / "labels.json")
    for entry in result["sessions"]:
        detections = read_json(out / entry["session_output"] / "detections.json")
        reference = read_json(destination / f"reference_{entry['precision']}.json")
        agreement = compare(detections, inputs, reference, labels)
        assert agreement["status"] == "complete"
        assert agreement["totals_uncapped"]["matched"] == 50


def _params_file(world, p, name="parameters-again.json"):
    path = world["tmp"] / name
    new_json(path, p)
    return path


def test_phone_reference_notebook_cells_compile_and_are_clean():
    nb = json.loads(Path("export/colab/e01_phone_ref.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 5
    for i, cell in enumerate(code):
        assert cell["execution_count"] is None and cell["outputs"] == []
        compile("".join(cell["source"]), f"cell-{i}", "exec")
    text = "".join("".join(c["source"]) for c in code)
    assert "nova508.e01.phone_ref_job/v1" in text and "exports/e01_phone" in text
    assert "/content/drive" in text and "MyDrive" not in text  # 실제 경로 값은 저장소에 없다.

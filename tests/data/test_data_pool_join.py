"""합성 메타데이터의 결합, 분할 격리와 출처 검사를 확인한다."""

import copy
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import unicodedata
from pathlib import Path

import pytest
from PIL import Image

from data.class_map import load_class_map
from data.fixtures import SYNTHETIC_DESCRIPTION
from data.manifest import CONTRACT_FILES
from data.paths import DataPaths, RealDataAccessDenied
from data.pool_join import (
    Allocation,
    PoolJoinError,
    SyntheticPlan,
    join_pool_metadata,
    prepare_pool_join,
    select_synthetic_e01,
)
from data.split import Exposure

B_COMMIT = "1baabfc5324682de9087549d416ed7fa08b7b4a1"
PLAN = SyntheticPlan(tuple(
    allocation for bucket, val_scratch, val_normal in
    (("s1", 27, 34), ("s2", 27, 33), ("s3", 26, 33))
    for allocation in (Allocation(bucket, "train", 140, 50),
                       Allocation(bucket, "val", val_scratch, val_normal))
))


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def metadata(allocations=None):
    allocations = allocations or (Allocation("silo_0", "train", 3, 1),
                                  Allocation("silo_1", "val", 2, 1))
    cmap = load_class_map()
    result = {"scratch": [], "normal": [], "collection": [], "population": [],
              "assignments": [], "labels": {}, "image_bytes": {}}
    for allocation in allocations:
        for category, count in ((302, allocation.scratch), (101, allocation.normal)):
            for ordinal in range(count):
                key = f"합성 {allocation.bucket}_{allocation.split}_{category}_{ordinal:04d}.JPG"
                document = {"info": {"description": SYNTHETIC_DESCRIPTION},
                            "images": [{"file_name": key, "width": 16, "height": 12}]}
                label = encoded(document)
                image = Image.new("RGB", (16, 12), (category % 255, ordinal % 255, 20))
                pixels = image.load()
                for position, value in enumerate(hashlib.sha256(key.encode()).digest()):
                    pixels[position % 16, position // 16] = (value, value, value)
                stream = io.BytesIO()
                image.save(stream, format="PNG")
                payload = stream.getvalue()
                row = {"image_key": key, "label_member_sha256": sha(label),
                       "width": 16, "height": 12, "group_id": f"group:{key}",
                       "official_split": "Training" if ordinal % 2 else "Validation",
                       "label_archive": f"label_{ordinal % 3}.zip",
                       "label_member": key + ".json", "part": "선실"}
                pool = dict(row)
                if category == 302:
                    pool.update(scratch_boxes=[[1, 2, 4, 5]], n_scratch_boxes=1,
                                other_class_ids=[], test_candidate=False)
                result["scratch" if category == 302 else "normal"].append(pool)
                result["population"].append(dict(row, category_ids=[category], task_det=1,
                                                  quarantine="", image_sha256=""))
                result["collection"].append({"raw_path": f"raw/archive_{ordinal % 4}/{key}",
                                              "label_path": f"labels/{key}.json",
                                              "label_sha256": sha(label), "image_sha256": sha(payload),
                                              "width": 16, "height": 12, "category_id": category})
                result["assignments"].append({"image_key": key, "scheme": "noniid",
                                               "bucket": allocation.bucket,
                                               "split": allocation.split})
                result["labels"][sha(label)] = label.decode()
                result["image_bytes"][key] = payload
    result["pool_summary"] = {"pool_version": "scratch-pool-v1", "class_map_version": cmap.version,
                                "class_map_digest": cmap.digest()}
    result["split_meta"] = {"stage": "provisional", "class_map_version": cmap.version,
                              "class_map_digest": cmap.digest()}
    result["exposure_bytes"] = b"image_key,image_sha256\n"
    return result


def join(source, exposed=(), scheme="noniid"):
    exposure_sha = sha(source["exposure_bytes"])
    return join_pool_metadata(
        *[source[name] for name in ("scratch", "normal", "collection", "population", "assignments")],
        pool_summary=source["pool_summary"], split_meta=source["split_meta"],
        exposure=Exposure(frozenset(exposed), {"sha256": exposure_sha}),
        input_sha256={"pool": "a" * 64, "collection": "b" * 64,
                      "split_manifest": "c" * 64, "exposure": exposure_sha}, scheme=scheme,
    )


def csv_bytes(rows, fields=None):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def write_inputs(root, source):
    pool, manifest = root / "pool", root / "manifest"
    pool.mkdir(parents=True)
    manifest.mkdir()
    for category, filename in (("scratch", "scratch_pool_v1.jsonl"),
                               ("normal", "normal_pool_v1.jsonl")):
        (pool / filename).write_bytes(b"".join(encoded(row) for row in source[category]))
    (pool / "pool_summary.json").write_bytes(encoded(source["pool_summary"]))
    population = [dict(row, category_ids="|".join(map(str, row["category_ids"])))
                  for row in source["population"]]
    files = {"images.csv": csv_bytes(population),
             "assignments.csv": csv_bytes(source["assignments"]),
             "meta.json": encoded(source["split_meta"]),
             "holdout_independence.json": encoded({"violations": 0}),
             "split_report.json": encoded({"status": "OK"})}
    for name, payload in files.items():
        (manifest / name).write_bytes(payload)
    (manifest / "SHA256SUMS").write_text("".join(f"{sha(files[name])}  {name}\n"
                                                   for name in sorted(CONTRACT_FILES)))
    collection_path = root / "collection.json"
    collection_path.write_bytes(encoded({"rows": source["collection"],
                                          "synthetic_labels": source["labels"]}))
    exposure = root / "exposure.csv"
    exposure.write_bytes(source["exposure_bytes"])
    return pool, collection_path, manifest, exposure


def test_join_preserves_contract_and_does_not_open_referenced_files():
    source = metadata()
    source["scratch"][0]["test_candidate"] = True
    result = join(source)
    assert len(result.rows) == 7
    assert result.report["e01_ready"] is False
    assert result.report["real_export_allowed"] is False
    assert len(result.report["unresolved_contracts"]) == 4
    for row in result.rows:
        assert row["image_bytes_verified"] is False
        assert row["scratch_boxes"] == ([] if row["category_id"] == 101 else [[1, 2, 4, 5]])
        assert row["group_id"].startswith("group:")
        assert row["label_sha256"] == row["label_member_sha256"]
        assert row["input_sha256"]["pool"] == "a" * 64
    candidate = next(row for row in result.rows if row.get("test_candidate"))
    assert not candidate["held_reasons"]


def test_nfc_nfd_equivalence_preserves_raw_reference():
    source = metadata()
    source["collection"][0]["raw_path"] = unicodedata.normalize(
        "NFD", source["collection"][0]["raw_path"]
    )
    result = join(source)
    row = next(row for row in result.rows if row["image_key"] == source["scratch"][0]["image_key"])
    assert row["raw_path"] == source["collection"][0]["raw_path"]


@pytest.mark.parametrize("side", ["scratch", "collection", "population"])
def test_duplicate_keys_are_rejected(side):
    source = metadata()
    source[side].append(copy.deepcopy(source[side][0]))
    with pytest.raises(PoolJoinError, match="duplicate_join_key"):
        join(source)


@pytest.mark.parametrize("side,field", [("scratch", "label_member_sha256"),
                                        ("collection", "label_sha256")])
def test_same_basename_different_label_is_ambiguous(side, field):
    source = metadata()
    duplicate = copy.deepcopy(source[side][0])
    duplicate[field] = "e" * 64
    source[side].append(duplicate)
    with pytest.raises(PoolJoinError, match="ambiguous_basename"):
        join(source)


def test_casefold_alias_is_diagnosed_and_rejected():
    source = metadata()
    source["collection"][0]["raw_path"] = source["collection"][0]["raw_path"].lower()
    with pytest.raises(PoolJoinError, match="casefold_collision") as caught:
        join(source)
    assert len(caught.value.details[0]) == 2


def test_whitespace_is_not_replaced_to_make_a_join():
    source = metadata()
    source["collection"][0]["raw_path"] = source["collection"][0]["raw_path"].replace(" ", "_")
    result = join(source)
    assert result.report["uncollected_by_category"] == {"302": 1}
    assert result.report["collection_outside_pool"] == 1


@pytest.mark.parametrize("field,value,code", [
    ("label_sha256", "f" * 64, "label_sha_mismatch"),
    ("image_sha256", "x", "invalid_sha256"),
    ("width", 17, "resolution_mismatch"),
    ("height", None, "invalid_resolution"),
    ("raw_path", None, "missing_field"),
    ("label_path", "../label.json", "unsafe_relative_path"),
    ("raw_path", "/absolute.jpg", "unsafe_relative_path"),
    ("raw_path", "dir/../image.jpg", "unsafe_relative_path"),
    ("raw_path", "dir\\image.jpg", "unsafe_relative_path"),
    ("raw_path", "C:/image.jpg", "unsafe_relative_path"),
    ("raw_path", "dir//image.jpg", "unsafe_relative_path"),
    ("raw_path", "dir/./image.jpg", "unsafe_relative_path"),
    ("raw_path", "dir/\x00image.jpg", "unsafe_text"),
    ("category_id", 999, "invalid_category_id"),
])
def test_collection_errors_are_fatal(field, value, code):
    source = metadata()
    source["collection"][0][field] = value
    with pytest.raises(PoolJoinError, match=code):
        join(source)


@pytest.mark.parametrize("field", ["label_member_sha256", "group_id", "official_split", "width"])
def test_pool_must_inherit_population(field):
    source = metadata()
    source["scratch"][0][field] = 17 if field == "width" else "f" * 64
    with pytest.raises(PoolJoinError, match="pool_manifest_mismatch"):
        join(source)


def test_mixed_classes_are_held_and_normal_boxes_are_forbidden():
    source = metadata()
    source["scratch"][0]["other_class_ids"] = [303]
    source["population"][0]["category_ids"] = [302, 303]
    result = join(source)
    assert result.report["held_by_reason"] == {"mixed_classes": 1}
    source["normal"][0]["scratch_boxes"] = [[0, 0, 1, 1]]
    with pytest.raises(PoolJoinError, match="invalid_scratch_boxes"):
        join(source)


@pytest.mark.parametrize("box", [[[0, 0, 0, 1]], [[0, 0, 20, 1]],
                                  [[float("nan"), 0, 1, 1]], [[True, 0, 1, 1]], []])
def test_invalid_pixel_boxes_are_rejected(box):
    source = metadata()
    source["scratch"][0]["scratch_boxes"] = box
    with pytest.raises(PoolJoinError, match="invalid_scratch_boxes"):
        join(source)


@pytest.mark.parametrize("split,bucket", [("test", "silo_0"), ("holdout", "holdout")])
def test_exposed_group_cannot_enter_evaluation_even_outside_pool(split, bucket):
    source = metadata()
    exposed = source["population"][0]["image_key"]
    source["population"][0]["group_id"] = source["population"][1]["group_id"]
    source["scratch"] = source["scratch"][2:]
    for assignment in source["assignments"][:2]:
        assignment.update(split=split, bucket=bucket)
    with pytest.raises(PoolJoinError, match="exposure_in_evaluation"):
        join(source, exposed=[exposed])


def test_group_split_conflict_and_unresolved_exposure():
    source = metadata()
    source["population"][0]["group_id"] = source["population"][1]["group_id"]
    source["assignments"][1]["split"] = "val"
    with pytest.raises(PoolJoinError, match="group_split_conflict"):
        join(source)
    with pytest.raises(PoolJoinError, match="exposure_unresolved"):
        join(metadata(), exposed=["sha256:" + "f" * 64])


def test_duplicate_image_sha_other_name_rejects_group_conflict_then_deduplicates():
    source = metadata()
    source["collection"][1]["image_sha256"] = source["collection"][0]["image_sha256"]
    with pytest.raises(PoolJoinError, match="duplicate_image_group_conflict"):
        join(source)
    source["population"][1]["group_id"] = source["population"][0]["group_id"]
    source["scratch"][1]["group_id"] = source["population"][0]["group_id"]
    result = join(source)
    assert result.report["held_by_reason"] == {"duplicate_image": 1}
    assert result.report["available_by_category"]["302"] == 4
    assert len(result.report["duplicate_image_relations"]) == 1


def test_evaluation_and_final_split_are_not_candidates():
    source = metadata()
    source["assignments"][0].update(bucket="holdout", split="holdout")
    source["assignments"][1]["split"] = "test"
    assert join(source).report["held_by_reason"] == {"evaluation_asset": 2}
    source["split_meta"]["stage"] = "final"
    assert join(source).report["available_by_category"] == {"302": 0, "101": 0}


def test_input_order_across_archive_groups_does_not_change_result_sha():
    source = metadata()
    expected = sha(encoded({"rows": join(source).rows, "report": join(source).report}))
    rng = random.Random(42)
    for name in ("scratch", "normal", "collection", "population", "assignments"):
        rng.shuffle(source[name])
    actual = sha(encoded({"rows": join(source).rows, "report": join(source).report}))
    assert actual == expected


def test_500_plus_250_synthetic_plan_and_calib_train_only():
    result = join(metadata(PLAN.allocations))
    selected = select_synthetic_e01(result, PLAN)
    assert len(selected["rows"]) == 750
    assert sum(row["category_id"] == 101 for row in selected["rows"]) == 250
    assert not selected["e01_ready"] and not selected["real_export_allowed"]
    calib = select_synthetic_e01(result, PLAN, purpose="calib")
    assert len(calib["rows"]) == 100
    assert {row["split"] for row in calib["rows"]} == {"train"}


@pytest.mark.parametrize("purpose", ["test", "holdout", "redesign", "threshold"])
def test_unapproved_consumption_purpose_is_rejected(purpose):
    with pytest.raises(PoolJoinError, match="forbidden_purpose"):
        select_synthetic_e01(join(metadata()), PLAN, purpose=purpose)


def test_zero_normal_shortfall_is_not_completion():
    source = metadata(PLAN.allocations)
    source["collection"] = [row for row in source["collection"] if row["category_id"] == 302]
    result = join(source)
    assert result.report["shortfall"]["101"] == 250
    assert result.report["uncollected_by_category"] == {"101": 250}
    with pytest.raises(PoolJoinError, match="e01_shortfall"):
        select_synthetic_e01(result, PLAN)


def test_unapproved_all_train_500_250_fraction_conflicts():
    plan = SyntheticPlan((Allocation("silo_0", "train", 500, 250),))
    with pytest.raises(PoolJoinError, match="normal_train_fraction_exceeds_0.30"):
        select_synthetic_e01(join(metadata()), plan)


@pytest.mark.parametrize("split", ["test", "holdout", "calib"])
def test_plan_cannot_request_evaluation_or_calib_as_a_split(split):
    with pytest.raises(PoolJoinError, match="invalid_plan_cell"):
        select_synthetic_e01(join(metadata()), SyntheticPlan((Allocation("silo_0", split, 500, 250),)))


def test_file_entry_preserves_hashes_and_refuses_overwrite(tmp_path):
    source = metadata()
    inputs = write_inputs(tmp_path / "inputs", source)
    first = prepare_pool_join(*inputs, tmp_path / "first", scheme="noniid", synthetic=True)
    second = prepare_pool_join(*inputs, tmp_path / "second", scheme="noniid", synthetic=True)
    assert (first / "SHA256SUMS").read_bytes() == (second / "SHA256SUMS").read_bytes()
    report = json.loads((first / "join_report.json").read_text())
    assert report["selection_status"] == "blocked_pending_allocation"
    assert report["input_sha256"]["collection"] == sha(inputs[1].read_bytes())
    with pytest.raises(FileExistsError):
        prepare_pool_join(*inputs, first, scheme="noniid", synthetic=True)
    assert not (first / "COMPLETE").exists()


@pytest.mark.parametrize("mode", ["no_approval", "incomplete", "mac", "colab_unresolved",
                                  "dataset", "cloud", "output_dataset"])
def test_first_read_guards_and_zero_outputs(tmp_path, monkeypatch, mode):
    inputs = [tmp_path / name for name in ("pool", "collection", "manifest", "exposure")]
    output = tmp_path / "runs" / "out"
    options = {"scheme": "noniid", "env": {}, "content_dir": tmp_path}
    if mode in ("incomplete", "mac", "colab_unresolved"):
        options["data_paths"] = DataPaths("real", "colab", {} if mode == "incomplete" else
                                          {"by": "test", "at": "test", "ref": "test"},
                                          tmp_path, tmp_path, tmp_path)
        if mode == "colab_unresolved":
            options["env"] = {"COLAB_RELEASE_TAG": "synthetic-test"}
    if mode in ("dataset", "cloud", "output_dataset"):
        options["synthetic"] = True
        if mode == "dataset":
            inputs[0] = tmp_path / "194.선박 도장" / "pool"
        elif mode == "cloud":
            inputs[0] = Path.home() / "Library/CloudStorage/synthetic-test-only"
        else:
            output = tmp_path / "194.선박 도장" / "out"
    def unexpected_read(*args, **kwargs):
        pytest.fail("guard 전에 파일을 읽었다")
    monkeypatch.setattr(Path, "read_bytes", unexpected_read)
    with pytest.raises((RealDataAccessDenied, PoolJoinError)):
        prepare_pool_join(*inputs, output, **options)
    assert not output.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["missing_marker", "label_bytes", "manifest_seal",
                                     "label_sha", "normal_zero", "bad_exposure_columns",
                                     "unresolved_exposure", "contradictory_exposure"])
def test_rejections_leave_no_artifacts(tmp_path, failure):
    source = metadata()
    if failure == "missing_marker":
        source["labels"] = {}
    elif failure == "label_bytes":
        digest = next(iter(source["labels"]))
        source["labels"][digest] += " "
    elif failure == "label_sha":
        source["collection"][0]["label_sha256"] = "f" * 64
    elif failure == "normal_zero":
        source["collection"] = [row for row in source["collection"] if row["category_id"] == 302]
    elif failure == "bad_exposure_columns":
        source["exposure_bytes"] = b"wrong_column\n"
    elif failure == "unresolved_exposure":
        source["exposure_bytes"] += ("," + "f" * 64 + "\n").encode()
    elif failure == "contradictory_exposure":
        source["exposure_bytes"] += (source["scratch"][0]["image_key"] + ","
                                      + source["collection"][1]["image_sha256"] + "\n").encode()
    inputs = write_inputs(tmp_path / "inputs", source)
    if failure == "manifest_seal":
        (inputs[2] / "meta.json").write_bytes(b"{}")
    with pytest.raises(PoolJoinError):
        prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True,
                          plan=PLAN if failure == "normal_zero" else None)
    assert not (tmp_path / "out").exists()


def test_hash_exposure_is_resolved_through_collection_and_denies_eval(tmp_path):
    source = metadata()
    source["exposure_bytes"] += ("," + source["collection"][0]["image_sha256"] + "\n").encode()
    inputs = write_inputs(tmp_path / "good", source)
    prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True)
    source["assignments"][0]["split"] = "test"
    inputs = write_inputs(tmp_path / "bad", source)
    with pytest.raises(PoolJoinError, match="exposure_in_evaluation"):
        prepare_pool_join(*inputs, tmp_path / "denied", scheme="noniid", synthetic=True)
    assert not (tmp_path / "denied").exists()


def test_resealed_non_synthetic_label_is_refused(tmp_path):
    source = metadata()
    original = source["population"][0]["label_member_sha256"]
    document = json.loads(source["labels"].pop(original))
    document["info"]["description"] = "unverified source"
    payload = encoded(document)
    replacement = sha(payload)
    source["labels"][replacement] = payload.decode()
    for name, field in (("scratch", "label_member_sha256"), ("population", "label_member_sha256"),
                        ("collection", "label_sha256")):
        source[name][0][field] = replacement
    inputs = write_inputs(tmp_path / "inputs", source)
    with pytest.raises(PoolJoinError, match="synthetic_source_unverified"):
        prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("filename,payload", [
    ("split_report.json", {"status": "NEEDS_APPROVAL"}),
    ("holdout_independence.json", {"violations": 1}),
    ("holdout_independence.json", {"violations": 0, "exposed_in_eval": 1}),
])
def test_resealed_unapproved_manifest_is_refused(tmp_path, filename, payload):
    inputs = write_inputs(tmp_path / "inputs", metadata())
    manifest = inputs[2]
    (manifest / filename).write_bytes(encoded(payload))
    (manifest / "SHA256SUMS").write_text("".join(
        f"{sha((manifest / name).read_bytes())}  {name}\n" for name in sorted(CONTRACT_FILES)
    ))
    with pytest.raises(PoolJoinError, match="manifest_not_approved"):
        prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True)
    assert not (tmp_path / "out").exists()


def test_dangling_output_symlink_is_not_followed(tmp_path):
    output = tmp_path / "out"
    output.symlink_to(tmp_path / "target")
    with pytest.raises(FileExistsError):
        prepare_pool_join(*[tmp_path / name for name in ("pool", "collection", "manifest", "exposure")],
                          output, scheme="noniid", synthetic=True)
    assert output.is_symlink() and not (tmp_path / "target").exists()


def test_file_entry_complete_synthetic_plan_is_still_not_real_e01(tmp_path):
    inputs = write_inputs(tmp_path / "inputs", metadata(PLAN.allocations))
    output = prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True, plan=PLAN)
    selected = json.loads((output / "synthetic_e01.json").read_text())
    report = json.loads((output / "join_report.json").read_text())
    assert len(selected["rows"]) == 750 and len(selected["calib"]) == 100
    assert report["selection_status"] == "synthetic_complete"
    assert report["shortfall"] == {"101": 0, "302": 0}
    assert not report["e01_ready"] and not report["real_export_allowed"]


def test_leaf_symlink_to_denied_path_is_checked_before_first_read(tmp_path, monkeypatch):
    source = metadata()
    inputs = write_inputs(tmp_path / "inputs", source)
    leaf = inputs[0] / "scratch_pool_v1.jsonl"
    leaf.unlink()
    leaf.symlink_to(tmp_path / "194.선박 도장" / "not-opened")
    def unexpected_read(*args, **kwargs):
        pytest.fail("경로 검사를 마치기 전에 파일을 읽었다")
    monkeypatch.setattr(Path, "read_bytes", unexpected_read)
    with pytest.raises(RealDataAccessDenied):
        prepare_pool_join(*inputs, tmp_path / "out", scheme="noniid", synthetic=True)
    assert not (tmp_path / "out").exists()


def write_a_subset_fixture(root, source, selected):
    root.mkdir()
    image_tar, label_tar = io.BytesIO(), io.BytesIO()
    rows, annotations = [], []
    with tarfile.open(fileobj=image_tar, mode="w") as images, \
            tarfile.open(fileobj=label_tar, mode="w") as labels:
        for row in selected["rows"]:
            key = row["image_key"]
            image_payload = source["image_bytes"][key]
            label_payload = source["labels"][row["label_sha256"]].encode()
            for archive, member, payload in ((images, f"images/{key}", image_payload),
                                              (labels, f"labels/{key}.json", label_payload)):
                info = tarfile.TarInfo(member)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            rows.append({field: row[field] for field in
                         ("image_key", "image_sha256", "width", "height", "scheme", "bucket",
                          "split", "group_id")} | {"category_ids": str(row["category_id"]),
                          "task_det": 1, "quarantine": "", "tar_shard": "images-0000.tar",
                          "tar_member": f"images/{key}"})
            annotations.append({"image_key": key, "boxes": [[6, *box]
                                                            for box in row["scratch_boxes"]]})
    cmap = load_class_map()
    files = {"images-0000.tar": image_tar.getvalue(), "labels-0000.tar": label_tar.getvalue(),
             "subset_images.csv": csv_bytes(rows),
             "annotations.jsonl": b"".join(encoded(row) for row in annotations),
             "meta.json": encoded({"class_map_version": cmap.version,
                                     "class_map_digest": cmap.digest(), "task_classes": [302]})}
    for name, payload in files.items():
        (root / name).write_bytes(payload)
    sums = "".join(f"{sha(payload)}  {name}\n" for name, payload in sorted(files.items())).encode()
    (root / "SHA256SUMS").write_bytes(sums)
    (root / "COMPLETE").write_text(sha(sums) + "\n")
    return root


def test_normal_inclusive_a_to_b_at_approved_consumer_sha(tmp_path, monkeypatch):
    root = os.environ.get("NOVA508_B_ROOT")
    if not root:
        pytest.skip("승인 학습 소비자 경로 없음; 정상 포함 계약 시험 미실행")
    root = Path(root)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if commit != B_COMMIT:
        pytest.skip("승인 학습 소비자 SHA와 HEAD 불일치")
    assert not subprocess.check_output(["git", "status", "--porcelain", "--", "training",
                                        "configs/train"], cwd=root, text=True).strip()
    monkeypatch.syspath_prepend(str(root))
    from training.config import load_config
    from training.data import select
    from training.importer import import_subset
    from training.run import _index_and_sets

    from data.b_adapter import adapt_for_b

    assert Path(sys.modules["training"].__file__).resolve().parent.parent == root.resolve()
    source = metadata(PLAN.allocations)
    selected = select_synthetic_e01(join(source), PLAN)
    subset = write_a_subset_fixture(tmp_path / "a", source, selected)
    adapted = adapt_for_b(subset, tmp_path / "adapted", synthetic=True)
    imported = import_subset(adapted, tmp_path / "imported")
    config = load_config([root / "configs/train/base.yaml", root / "configs/train/scratch_nc1.yaml"])
    kind, index, val_sets = _index_and_sets(config, imported.root, None)
    assert kind == "synthetic" and index.class_map.nc == 1
    assert len(index.items) == 750 and sum(item.is_normal for item in index.items) == 250
    for bucket in config.train_silos:
        train = select(index, "train", (bucket,))
        assert len(train) == 190 and sum(item.is_normal for item in train) == 50
        assert val_sets[bucket] and any(item.is_normal for item in val_sets[bucket])
    assert not selected["e01_ready"]

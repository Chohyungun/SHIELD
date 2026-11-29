import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from train_fixtures import CSV_COLUMNS, _tarinfo, reseal

from training.colab_entry import COPY_MARKER, COPY_REJECTED, stage_subset
from training.config import load_config
from training.data import load_index, select
from training.e02_subset import BASE_REFS, assemble, require_training_subset
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.importer import SubsetIntegrityError, _read_rows


def jpeg(width, height, color, orientation=None):
    out = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    Image.new("RGB", (width, height), color).save(out, format="JPEG", exif=exif)
    return out.getvalue()


def make_e01(root):
    root.mkdir(parents=True)
    shard = "shard_000.tar"
    rows, annotations = [], []
    with tarfile.open(root / shard, "w") as tar:
        for i, split in enumerate(("train", "val", "test", "holdout")):
            key = f"302_12_e01_{split}.jpg"
            member = f"images/{key}"
            data = jpeg(24, 16, (20 + 20 * i, 20, 110))
            tar.addfile(_tarinfo(member, len(data)), io.BytesIO(data))
            rows.append(
                {
                    "image_key": key,
                    "width": 24,
                    "height": 16,
                    "category_ids": "302",
                    "n_annotations": 1,
                    "group_id": f"g_{split}",
                    "task_det": 1,
                    "scheme": "noniid",
                    "bucket": "holdout" if split == "holdout" else "s1",
                    "split": split,
                    "tar_shard": shard,
                    "tar_member": member,
                    "image_sha256": sha256_bytes(data),
                }
            )
            annotations.append(
                {
                    "image_key": key,
                    "det_index": 0,
                    "aihub_id": 302,
                    "bbox_xywh": [1, 2, 8, 9],
                }
            )
    with (root / "subset_images.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (root / "annotations.jsonl").write_text("".join(json.dumps(a) + "\n" for a in annotations))
    (root / "classes.yaml").write_text(
        "class_map_version: e01-test\nclasses: [{aihub_id: 302, det_index: 0}]\n"
    )
    (root / "meta.json").write_text("{}")
    (root / ".nova508_synthetic").write_text('{"synthetic":true}')
    reseal(root)
    return rows


@pytest.fixture
def case(tmp_path):
    work = tmp_path / "drive"
    e01 = work / "subsets" / "e01"
    baseline = make_e01(e01)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw = raw_dir / "part.zip"
    inputs = tmp_path / "review"
    inputs.mkdir()
    rows, boxes = [], []
    with zipfile.ZipFile(raw, "w") as archive:
        for i, (split, source_split, group, bucket) in enumerate(
            [
                ("train", "train", "g_train", "s1"),
                ("val", "val", "g_val", "s1"),
                ("r0", "test", "g_test", "s1"),
                ("r0", "holdout", "g_holdout", "holdout"),
                ("val", "val", "g_val", "s1"),
                ("r0", "r0", "g_new", "s3"),
            ]
        ):
            key = f"303_12_add_{i}.jpg"
            member = f"raw/{key}"
            orientation = 6 if i in (1, 4) else None
            data = jpeg(24, 16, (20 + 20 * i, 90, 80), orientation)
            archive.writestr(member, data)
            cats = [302, 303] if i == 2 else [303]
            rows.append(
                {
                    "image_key": key,
                    "member": member,
                    "zip_name": raw.name,
                    "image_sha256": "e" * 64 if i == 5 else sha256_bytes(data),
                    "label_sha256": "f" * 64,
                    "width": 16 if i == 1 else 24,
                    "height": 24 if i == 1 else 16,
                    "categories": cats,
                    "official_split": "Training",
                    "group_id": group,
                    "part": "선실",
                    "date_captured": "2022-12-02 10:00:00",
                    "split": split,
                    "source_split": source_split,
                    "bucket": bucket,
                }
            )
            boxes.extend(
                {
                    "image_key": key,
                    "aihub_id": cat,
                    "det_index": int(cat == 303),
                    "bbox_xywh": [1, 2, 8, 9],
                }
                for cat in cats
            )
    for row in rows:
        row["zip_sha256"] = sha256_file(raw)
    for name, content in (("assignments.jsonl", rows), ("boxes.jsonl", boxes)):
        (inputs / name).write_text("".join(json.dumps(r) + "\n" for r in content))
    exclusions = [baseline[0]["image_key"]]
    (inputs / "train_exclude.local.yaml").write_bytes(
        pretty_json_bytes({"data": {"train_exclude": exclusions}})
    )
    (inputs / "summary.json").write_bytes(
        pretty_json_bytes({"source_e01_table_sha256": sha256_file(e01 / "subset_images.csv")})
    )
    (inputs / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(inputs.iterdir()))
    )
    return {
        "e01": e01,
        "v2": work / "subsets" / "e02-train",
        "r0": work / "subsets" / "e02-r0",
        "raw_dir": raw_dir,
        "inputs": inputs,
        "inputs_sha256": sha256_file(inputs / "SHA256SUMS"),
    }


def test_assemble_stage_import_respects_train_and_r0_boundaries(case, tmp_path):
    got = assemble(**case)
    base, v2, r0 = (case[key] for key in ("e01", "v2", "r0"))
    assert got["counts"] == {"train_added": 1, "val_added": 1, "r0": 2}
    assert got["image_rejections"] == {
        "exif_label_dimensions_mismatch": 1,
        "image_sha256_mismatch": 1,
    }
    assert not (v2 / "shard_000.tar").exists()
    assert json.loads((v2 / BASE_REFS).read_text())["shards"] == ["shard_000.tar"]
    assert (r0 / "COMPLETE").read_text().strip() == got["r0"]["complete"]
    vm = tmp_path / "vm"
    partial = vm / "subsets" / f"{v2.name}.{got['v2']['complete'][:12]}"
    partial.mkdir(parents=True)
    (partial / "unfinished").write_text("")
    drive = base.parent.parent
    train = stage_subset(drive, v2.name, vm, None)
    review = stage_subset(drive, r0.name, vm, None)
    assert stage_subset(drive, v2.name, vm, None).reused
    copied = [p for p in (vm / "subsets_src").iterdir() if p.name.startswith(v2.name)]
    assert json.loads((copied[0] / COPY_MARKER).read_text())["source"] == f"subsets/{v2.name}"
    assert train.root != partial
    base_rows, train_rows = (_read_rows(x / "subset_images.csv") for x in (base, train.root))
    eval_splits = {"test", "holdout"}
    assert [r for r in base_rows if r["split"] in eval_splits] == [
        r for r in train_rows if r["split"] in eval_splits
    ]
    assert not {r["image_key"] for r in train_rows} & {
        r["image_key"] for r in _read_rows(review.root / "subset_images.csv")
    }
    paths = [
        Path("configs/train") / name for name in ("base.yaml", "e02_v1.yaml", "e02_pooled.yaml")
    ]
    cfg = load_config([*paths, case["inputs"] / "train_exclude.local.yaml"])
    require_training_subset(train.root, cfg, "synthetic")
    with pytest.raises(ValueError, match="train_exclude"):
        require_training_subset(train.root, load_config(paths), "synthetic")
    with pytest.raises(ValueError, match="training subset"):
        require_training_subset(review.root, cfg, "synthetic")
    tr = load_index(train.root, "noniid", (302, 303), cfg.data.train_exclude)
    assert [item.image_key for item in select(tr, "train", ("s1",))] == ["303_12_add_0.jpg"]
    assert tr.class_map.det_aihub_ids == (302, 303)
    rv = load_index(review.root, "noniid", (302, 303))
    assert {item.split for item in rv.items} == {"r0"}
    assert {box[0] for box in rv.items[0].boxes} == {0, 1}
    with pytest.raises(FileExistsError):
        assemble(**case)


def test_base_shard_is_validated_by_importer(case, tmp_path):
    assemble(**case)
    shard = case["e01"] / "shard_000.tar"
    content = shard.read_bytes()
    vm = tmp_path / "vm"
    drive = shard.parent.parent.parent
    with shard.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(SubsetIntegrityError, match="shard_000.tar"):
        stage_subset(drive, case["v2"].name, vm, None)
    old_copy = next((vm / "subsets_src").iterdir())
    assert (old_copy / COPY_REJECTED).is_file()
    shard.write_bytes(content)
    assert stage_subset(drive, case["v2"].name, vm, None).n_images == 6


def test_assembly_rejects_modified_assignment_before_creating_outputs(case):
    with (case["inputs"] / "assignments.jsonl").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="changed metadata"):
        assemble(**case)
    assert not case["v2"].exists()
    assert not case["r0"].exists()

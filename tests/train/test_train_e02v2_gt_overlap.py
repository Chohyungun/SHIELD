import json

import pytest

from training import e02v2_gt_overlap as audit
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file


def test_counts_unique_same_photo_pairs_and_class_aware_nms():
    summary = audit.summarize(
        [
            [(302, 0, 0, 20, 2), (302, 0, 0, 18, 2), (303, 0, 0, 19, 2)],
            [(302, 0, 0, 10, 10), (302, 0, 0, 7, 10)],
            [(303, 0, 0, 10, 2)],
            [],
        ]
    )
    overall = summary["overall"]
    assert overall["photos"] == 4 and overall["boxes"] == 6
    assert overall["same_category_iou"] == {
        "0.50": {"pairs": 2, "photos": 2},
        "0.70": {"pairs": 2, "photos": 2},
        "0.85": {"pairs": 1, "photos": 1},
    }
    assert overall["cross_category_pairs_iou_ge_0_50"] == 2
    assert (overall["nms_retained"], overall["nms_retained_fraction"]) == (5, 5 / 6)
    assert (overall["aspect_ratio_ge_5"], overall["aspect_ratio_ge_10"]) == (4, 1)
    assert summary["scratch"]["photos"] == 2 and summary["scratch"]["nms_retained"] == 3
    assert summary["flaking"]["photos"] == 2 and summary["flaking"]["nms_retained"] == 2
    assert summary["flaking"]["cross_category_pairs_iou_ge_0_50"] == 2
    assert audit.summarize([[]])["scratch"]["nms_retained_fraction"] is None


def test_cli_reads_sealed_train_val_labels_only_and_creates_one_report(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "subsets" / audit.demo.SUBSET
    source.mkdir(parents=True)
    labels = [
        {"image_key": "train-key", "aihub_id": 302, "bbox_xywh": [1, 1, 10, 2]},
        {"image_key": "val-key", "aihub_id": 303, "bbox_xywh": [1, 1, 10, 1]},
        {"image_key": "excluded", "private_payload": "NEVER_DECODE"},
    ]
    (source / "annotations.jsonl").write_text("\n".join(json.dumps(row) for row in labels) + "\n")
    (source / "subset_images.csv").write_text(
        "image_key,scheme,task_det,split,category_ids,width,height\n"
        "train-key,noniid,1,train,302,32,32\nval-key,noniid,1,val,303,32,32\n"
        "excluded,noniid,1,test,302,32,32\nnormal,noniid,1,val,101,32,32\n"
    )
    for name in ("classes.yaml", "meta.json"):
        (source / name).write_text("{}")
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in source.iterdir())
    # Image tar is declared but unavailable. Successful auditing cannot have opened it.
    sums += f"{'0' * 64}  images.tar\n"
    (source / "SHA256SUMS").write_text(sums)
    complete = sha256_bytes(sums.encode())
    (source / "COMPLETE").write_text(complete)
    approval = tmp_path / "approvals" / audit.demo.APPROVAL
    approval.parent.mkdir()
    approval.write_bytes(
        pretty_json_bytes(
            {
                "subset_id": audit.demo.SUBSET,
                "complete_sha256": complete,
                "allowed_splits": ["train", "val"],
                "approved_by": "synthetic",
                "approved_at": "synthetic",
                "ref": "synthetic",
            }
        )
    )
    monkeypatch.setattr(audit.demo, "COMPLETE", complete)
    monkeypatch.setattr(audit.demo, "APPROVAL_SHA256", sha256_file(approval))
    loads = json.loads

    def checked_loads(value, *args, **kwargs):
        assert b"NEVER_DECODE" not in (value if isinstance(value, bytes) else value.encode())
        return loads(value, *args, **kwargs)

    monkeypatch.setattr(audit.json, "loads", checked_loads)
    audit.main(["--work", str(tmp_path)])
    folder = tmp_path / "e02v2/status"
    report_path = folder / audit.REPORT
    assert list(folder.iterdir()) == [report_path]
    report = loads(report_path.read_bytes())
    assert report["splits"]["train"]["overall"]["photos"] == 1
    assert report["splits"]["val"]["overall"]["photos"] == 2
    assert report["splits"]["val"]["flaking"]["aspect_ratio_ge_10"] == 1
    output = capsys.readouterr().out.splitlines()
    assert (
        len(output) == 7 and output[-1] == f"AUDIT_DONE {audit.REPORT} {sha256_file(report_path)}"
    )
    with pytest.raises(FileExistsError):
        audit.run(tmp_path)
    assert loads(report_path.read_bytes()) == report
    with pytest.raises(SystemExit):
        audit.main(["--work", str(tmp_path), "--split", "test"])
    (source / "annotations.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Sealed subset metadata differs"):
        audit.run(tmp_path)

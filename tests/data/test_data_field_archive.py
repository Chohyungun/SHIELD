import hashlib
import json
import shutil
import subprocess
import zipfile

import pytest
from PIL import Image

from data.field_archive import CLASSES, PREFIX, main


def _json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _video(path, pattern, rate, frames):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-filter_threads", "1", "-f", "lavfi",
         "-i", f"{pattern}:r={rate}", "-frames:v", str(frames), "-threads", "1",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed for frame extraction")
def test_field_archive_extract_and_pack_reuses_recorded_stage(tmp_path, capsys):
    media = tmp_path / "raw"
    media.mkdir()
    _video(media / "approved.mp4", "testsrc2=s=64x48", 4, 4)
    holdout = []
    for number, frames, color in ((5, 462, "blue"), (6, 269, "red")):
        original = f"reserved-{number}.mp4"
        _video(media / original, f"color=c={color}:s=2336x1080", 30, frames)
        holdout.append({
            "name": f"fieldv{number}", "original": original,
            "sha256": hashlib.sha256((media / original).read_bytes()).hexdigest(),
            "W": 2336, "H": 1080, "fps": 30, "frames": frames, "duration_s": frames / 30,
        })
    Image.new("RGB", (64, 48), "gray").save(media / "approved-photo.jpg")
    records = [
        {"file": f"frame-{i}.jpg", "W": 64, "H": 48, "video": "v1",
         "source": "approved.mp4", "t_sec": stamp}
        for i, stamp in enumerate((0, 0.5, 0.75))
    ]
    records.append({"file": "still.jpg", "W": 64, "H": 48,
                    "source": "approved-photo.jpg", "photo": "approved-photo.jpg"})
    inputs = ["--index", _json(tmp_path / "index.json", records),
              "--media-root", str(media),
              "--holdout-index", _json(tmp_path / "holdout.json", {"videos": holdout})]
    output = tmp_path / "frames"
    main(["extract", *inputs, "--out", str(output)])
    assert json.loads(capsys.readouterr().out)["extracted"] == 4

    labels = {
        "frame-0.jpg": {"boxes": [[0, 10, 20, 30, 40]]},
        "frame-1.jpg": {"boxes": [[1, 20, 30, 50, 70]]},
        "frame-2.jpg": {"boxes": [[1, 100.1, 20, 140, 50]]},
        "still.jpg": {"boxes": [], "drop": "Uncertain inspection"},
    }
    stage_items = []
    for i, record in enumerate(records):
        stamp = record.get("t_sec")
        entry = {
            "file": "images/recorded/" + record["file"], "labeler": "recorded first pass",
            "split": "train" if i == 0 else "val", "W": 64, "H": 48,
            "sha256": hashlib.sha256((output / record["file"]).read_bytes()).hexdigest(),
            "n_boxes": {"scratch": int(i == 0), "flaking": int(i in (1, 2))},
        }
        if stamp is None:
            entry.update({"source": "photo", "photo": "approved-photo.jpg"})
        else:
            entry.update({"source": "fieldv1 (approved.mp4)", "t_sec": stamp})
        stage_items.append(entry)
    ambiguous = [{"where": "still", "what": "glare", "call": "omit"}]
    manifest = {"classes": CLASSES, "holdout": holdout, "items": stage_items,
                "ambiguous": ambiguous}
    target = tmp_path / "field.zip"
    report_path = tmp_path / "report.json"
    pack = ["pack", *inputs, "--frames-root", str(output),
          "--labels", _json(tmp_path / "labels.json", labels),
          "--ambiguous", _json(tmp_path / "ambiguous.json", ambiguous),
          "--stage-manifest", _json(tmp_path / "stage.json", manifest)]
    main([*pack, "--out", str(target), "--report", str(report_path)])
    first = json.loads(capsys.readouterr().out)
    repeated = tmp_path / "repeat.zip"
    main([*pack, "--out", str(repeated), "--report", str(tmp_path / "repeat.json")])
    assert json.loads(capsys.readouterr().out)["zip_sha256"] == first["zip_sha256"]
    assert target.read_bytes() == repeated.read_bytes()
    report = json.loads(report_path.read_text())
    assert report["included"] == {"train": 1, "val": 1}
    assert {r["reason"] for r in report["rejected"]} == {
        "box_geometry_needs_review", "no_confirmed_label",
    }
    with zipfile.ZipFile(target) as archive:
        result = json.loads(archive.read(f"{PREFIX}/manifest.json"))
        assert result["holdout"] == holdout
        assert len(archive.namelist()) == 5
        assert all(m.date_time == (1980, 1, 1, 0, 0, 0) and m.external_attr >> 16 == 0o100644
                   for m in archive.infolist())
        labels = [archive.read(f"{PREFIX}/{item['label']}") for item in result["items"]]
        assert labels == [b"0 0.200000 0.300000 0.200000 0.200000\n",
                          b"1 0.350000 0.500000 0.300000 0.400000\n"]

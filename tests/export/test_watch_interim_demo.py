import hashlib
import json
import os
import subprocess
from zipfile import ZipFile

import pytest

from mobile.tools import watch_interim_demo as watch


def sealed(path, payload):
    sha = hashlib.sha256(payload).hexdigest()
    path.write_bytes(payload)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{sha}  {path.name}\n")
    watch.write_json(path.with_suffix(path.suffix + ".complete.json"),
                     {"name": path.name, "sha256": sha, "size": len(payload)})
    return sha


def publication(root, arm, tag, kind):
    directory = watch.publication_dir(root, arm, tag)
    directory.mkdir(parents=True)
    entries = {}
    for filename, item in watch.CHECKPOINTS.items():
        sha = sealed(directory / filename, f"{arm}-{item}".encode())
        entries[item] = {
            "path": filename, "sha256": sha, "format": "plain weights_only state_dict",
            "arch_yaml": "yolo11s.yaml", "nc": 2, "input_wh": [640, 640],
            "aihub_ids_in_output_order": [302, 303],
        }
    selected = entries[kind]
    report = {"schema": watch.ARMS[arm][1], "run_tag": tag, "subset_complete": watch.SUBSET,
              "selected_checkpoint": selected["path"], "checkpoints": entries, "checkpoint": selected}
    sealed(directory / "val_report.json", json.dumps(report).encode())
    return directory, report


@pytest.mark.parametrize(("arm", "kind"), [("pooled", "raw"), ("pooled", "ema"),
                                           ("fedavg", "raw"), ("fedavg", "ema")])
def test_only_selected_final_is_read(tmp_path, arm, kind):
    directory, report = publication(tmp_path, arm, "b1", kind)
    assert directory == tmp_path / "e02v2" / watch.ARMS[arm][0] / "b1"
    reads = []

    def verified(path, expected=None):
        reads.append((path.name, expected))
        return path.read_bytes()

    selected = watch.read_selection(directory, arm, "b1", verified, json.loads)
    filename = report["selected_checkpoint"]
    assert reads == [("val_report.json", None), (filename, report["checkpoint"]["sha256"])]
    assert selected["selected_checkpoint"] == filename
    assert selected["arm"] == arm
    assert watch.release_family(selected) == f"interim-{arm}-11s640-{report['checkpoint']['sha256'][:12]}"
    (directory / (filename + ".complete.json")).unlink()
    assert watch.read_selection(directory, arm, "b1", verified, json.loads) is None


@pytest.mark.parametrize(("field", "value"), [("selected_checkpoint", "snapshots/epoch_0010_raw.pt"),
                                               ("selected_checkpoint", "demo_last_ema.pt"),
                                               ("run_tag", "c"), ("schema", watch.ARMS["fedavg"][1])])
def test_rejects_snapshot_or_inconsistent_identity(tmp_path, field, value):
    directory, report = publication(tmp_path, "pooled", "a", "raw")
    report[field] = value
    sealed(directory / "val_report.json", json.dumps(report).encode())
    with pytest.raises(ValueError):
        watch.read_selection(directory, "pooled", "a", lambda path: path.read_bytes(), json.loads)


@pytest.mark.parametrize(("arm", "arch", "size", "precision", "arg"), [
    ("pooled", "yolo11s", 960, "amp_bf16", "amp_bf16"),
    ("pooled", "yolo11s", 1280, "fp32", "fp32"),
    ("fedavg", "yolo11m", 960, "bf16", "amp_bf16"),
    ("fedavg", "yolo11s", 1280, "fp16", "amp_fp16"),
])
def test_report_selects_architecture_and_input(tmp_path, arm, arch, size, precision, arg):
    directory, report = publication(tmp_path, arm, "c", "raw")
    report.update(arch=arch, input_wh=[size, size], precision=precision, precision_arg=arg)
    for item in report["checkpoints"].values():
        item.update(arch_yaml=arch + ".yaml", input_wh=[size, size])

    def select():
        sealed(directory / "val_report.json", json.dumps(report).encode())
        return watch.read_selection(directory, arm, "c", lambda path, *args: path.read_bytes(), json.loads)

    selected = select()
    assert selected["input_wh"] == [size, size]
    assert watch.release_family(selected).startswith(f"interim-{arm}-{arch.removeprefix('yolo')}{size}-")
    report["precision_arg"] = "int8"
    with pytest.raises(ValueError, match="precision_arg"):
        select()
    report["precision_arg"] = arg
    report["input_wh"] = [640, 640]
    with pytest.raises(ValueError, match="checkpoint metadata"):
        select()


def test_only_requested_tag_is_checked(tmp_path):
    publication(tmp_path, "pooled", "b", "raw")
    directory = watch.publication_dir(tmp_path, "pooled", "a")
    assert watch.read_selection(directory, "pooled", "a", None, None) is None
    for tag in ("", "../b", "a/b", "A", "한"):
        with pytest.raises(ValueError):
            watch.publication_dir(tmp_path, "pooled", tag)


@pytest.mark.parametrize(("arm", "tag", "size"), [("pooled", "b", 640), ("fedavg", "b", 640),
                                                  ("pooled", "c", 960), ("pooled", "g", 640),
                                                  ("fedavg", "c", 1280)])
def test_build_retries_reuse_selected_conversion_and_verify_apk(tmp_path, monkeypatch, arm, tag, size):
    directory, report = publication(tmp_path, arm, tag, "raw")
    if tag != "b":
        report.update(arch="yolo11s", input_wh=[size, size], precision="bf16", precision_arg="amp_bf16")
        if tag == "g":
            report.update(mosaic=1.0, mosaic_off_epochs=40)
        for item in report["checkpoints"].values():
            item["input_wh"] = [size, size]
        sealed(directory / "val_report.json", json.dumps(report).encode())
    selection = watch.read_selection(directory, arm, tag, lambda path, *args: path.read_bytes(), json.loads)
    model = b"fixture model"
    model_sha = hashlib.sha256(model).hexdigest()
    version = f"0.2.0-interim-{arm}-11s{size}-{report['checkpoint']['sha256'][:12]}-fp16"
    calls = []
    revision = "a" * 40
    revision_suffix = "-" + revision[:12] + "-apk"
    sdk = tmp_path / "sdk"
    aapt = sdk / "build-tools/36.0.0/aapt"
    aapt.parent.mkdir(parents=True)
    aapt.touch()
    monkeypatch.setattr(watch.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("ANDROID_HOME", str(sdk))
    def badging(args, **kw):
        with ZipFile(args[-1]) as archive:
            return f"package: name='demo' versionName='{archive.comment.decode()}'"

    monkeypatch.setattr(watch.subprocess, "check_output", badging)

    def run(args, **kw):
        if args[0] != "bash":
            calls.append("convert")
            assert args[args.index("--checkpoint") + 1] == directory / "demo_last_raw.pt"
            assert args[args.index("--val-report-sha256") + 1] == selection["val_report_sha256"]
            out = args[-1]
            embed = out / "embed"
            embed.mkdir(parents=True)
            (embed / "model.tflite").write_bytes(model)
            watch.write_json(embed / "model.json", {"artifact_file": "model.tflite", "model_id": "old",
                             "artifact_sha256": model_sha, "precision": "fp16", "input": {"w": size, "h": size}})
            ref = out / "reference_fp16.json"
            watch.write_json(ref, {"model_sha256": model_sha, "images": {str(n): {} for n in range(50)}})
            watch.write_json(out / "export_manifest.json", {
                "source": {"kind": "trained", "file": "demo_last_raw.pt",
                           "sha256": report["checkpoint"]["sha256"]}, "model_id": "old",
                "model_sha256": model_sha, "sidecar": "model.json", "reference_images": 50,
                "reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
            })
        else:
            calls.append("build")
            if calls.count("build") == 1:
                raise watch.subprocess.CalledProcessError(1, args)
            live = None
            if args[2] == "--live-preview":
                live = args[3]
                args = args[:2] + args[4:]
            apk = args[4] / watch.APK
            apk.parent.mkdir(parents=True)
            with ZipFile(apk, "w") as archive:
                if len(args) == 8:
                    assert args[2] == revision
                    display = "" if args[5] == "auto" else f"-display{args[5]}"
                    suffix = f"{display}-nms{args[6][2:]}-{args[7]}"
                else:
                    assert args[2] == revision
                    suffix = f"-display{args[5]}" if len(args) == 6 else ""
                archive.comment = (version + suffix + (f"-live-{live}" if live else "")).encode()
                for source in (args[3] / "embed").iterdir():
                    archive.write(source, "assets/embedded-model/" + source.name)

    monkeypatch.setattr(watch.subprocess, "run", run)
    with pytest.raises(watch.subprocess.CalledProcessError):
        watch.build_selected(directory, selection, tmp_path, tmp_path, app_revision=revision)
    watch.build_selected(directory, selection, tmp_path, tmp_path, app_revision=revision)
    watch.build_selected(directory, selection, tmp_path, tmp_path, app_revision=revision)
    assert calls == ["convert", "build", "build"]
    stem = f"demo-c-{arm}-{tag}-{report['checkpoint']['sha256'][:12]}"
    build_root = tmp_path / "nova508_data/builds"
    assert (build_root / (stem + revision_suffix) / watch.APK).is_file()
    manifest = watch.read_json(build_root / (stem + "-conversion") / "export_manifest.json")
    assert manifest["publication"] == selection
    for threshold in ("25", "50", "70"):
        for _ in range(2):
            watch.build_selected(directory, selection, tmp_path, tmp_path, threshold, app_revision=revision)
        apk = build_root / f"{stem}-display{threshold}{revision_suffix}" / watch.APK
        assert apk.is_file()
        with pytest.raises(ValueError, match="versionName"):
            watch.verify_apk(apk, build_root / (stem + "-conversion"), selection, sdk)
    assert calls == ["convert", "build", "build", "build", "build", "build"]
    for iou in watch.NMS_IOUS:
        for mode in watch.NMS_MODES:
            for display in (None, "20", "25"):
                suffix = watch.release_suffix(display, iou, mode)
                watch.build_selected(directory, selection, tmp_path, tmp_path, display, iou, mode, app_revision=revision)
                apk = build_root / (stem + suffix + revision_suffix) / watch.APK
                cached = apk.read_bytes()
                before = calls.copy()
                watch.build_selected(directory, selection, tmp_path, tmp_path, display, iou, mode, app_revision=revision)
                assert before == calls and apk.read_bytes() == cached
    for live in ("plain", "2of3"):
        for iou, mode in ((None, None), ("0.50", "aware")):
            suffix = watch.release_suffix("25", iou, mode, live)
            watch.build_selected(directory, selection, tmp_path, tmp_path, "25", iou, mode, live, app_revision=revision)
            apk = build_root / (stem + suffix + revision_suffix) / watch.APK
            assert apk.is_file()
            before = calls.copy()
            watch.build_selected(directory, selection, tmp_path, tmp_path, "25", iou, mode, live, app_revision=revision)
            assert calls == before
    assert calls.count("convert") == 1


@pytest.mark.parametrize(("display", "iou", "mode"), [
    ("20", None, None), ("25", "0.5", "aware"), ("25", "0.50", None),
    (None, None, "agnostic"), ("20", "0.50", "other"), ("21", "0.50", "aware"),
])
def test_reject_incomplete_or_invalid_nms(display, iou, mode):
    with pytest.raises(ValueError):
        watch.release_suffix(display, iou, mode)

def test_builder_validates_nms_before_archiving(tmp_path):
    # Stop at git discovery, before any source, model or Android build is opened.
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\nexit 73\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    cmd = ["bash", watch.APP / "mobile/tools/build_interim_demo.sh", "unused", "unused", "unused"]
    good = [[], ["25"], ["50"], ["70"]]
    good.extend([d, i, m] for d in ("auto", *watch.DISPLAY_GRID)
                for i in watch.NMS_IOUS for m in watch.NMS_MODES)
    bad = [["20"], ["auto"], ["20", "0.50"], ["20", "0.5", "aware"],
           ["25", "0.70", "other"], ["21", "0.50", "agnostic"], ["25", "0.80", "aware"]]
    for expected, cases in ((73, good), (2, bad)):
        for args in cases:
            assert subprocess.run(cmd + args, env=env, capture_output=True, check=False).returncode == expected, args

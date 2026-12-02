"""Wait for one tagged publication, then compare, label and build its FP16 demo."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ARMS = {
    "pooled": ("demo_interim", "nova508.e02v2.demo-interim/v1"),
    "fedavg": ("demo_interim_fedavg", "nova508.e02v2.demo-interim-fedavg/v1"),
}
CHECKPOINTS = {"demo_last_raw.pt": "raw", "demo_last_ema.pt": "ema"}
SUBSET = "cede41994f83364a3e6a0b416eca8825d2fa8b114a02b1379fc586f7571a15e5"
APP = Path(__file__).resolve().parents[2]
TRAINING_PRECISIONS = ("fp32", "amp_bf16", "amp_fp16", "bf16", "fp16")
NMS_IOUS = ("0.40", "0.50", "0.60", "0.70")
NMS_MODES = ("aware", "agnostic")
DISPLAY_GRID = tuple(map(str, range(5, 51, 5))) + ("70",)


LIVE_PROFILES = ("plain", "2of3")


def release_suffix(display, iou, mode, live=None):
    if live is not None and live not in LIVE_PROFILES:
        raise ValueError("unsupported live preview profile")
    if (iou is None) != (mode is None) or (iou is not None and (iou not in NMS_IOUS or mode not in NMS_MODES)):
        raise ValueError("NMS needs both an approved IoU and mode")
    permitted = ("25", "50", "70") if iou is None else DISPLAY_GRID
    if display is not None and display not in permitted:
        raise ValueError("unsupported display percent for this policy")
    return (f"-display{display}" if display else "") + (f"-nms{iou[2:]}-{mode}" if iou else "") + (f"-live-{live}" if live else "")


APK = Path("source/mobile/app/build/outputs/apk/demo/app-demo.apk")


def publication_dir(work, arm, tag):
    if not re.fullmatch(r"[a-z0-9]+", tag):
        raise ValueError("run tag must contain only lowercase ASCII letters and digits")
    path = work.resolve() / "e02v2" / ARMS[arm][0] / tag
    if path != path.resolve():
        raise ValueError("unexpected link in publication path")
    return path


def sealed_files_present(path):
    files = [path, path.with_name(path.name + ".sha256"), path.with_name(path.name + ".complete.json")]
    if any(item.is_symlink() for item in files):
        raise ValueError("unexpected link in publication")
    return all(item.is_file() for item in files)


def read_selection(directory, arm, tag, verified_published, strict_json):
    if directory.resolve() != directory:
        raise ValueError("unexpected link in publication path")
    report_path = directory / "val_report.json"
    if not sealed_files_present(report_path):
        return None
    data = verified_published(report_path)
    report = strict_json(data)
    if (report["schema"], report["run_tag"], report["subset_complete"]) != (
        ARMS[arm][1], tag, SUBSET
    ):
        raise ValueError("report belongs to a different arm, run tag or subset")
    name = report["selected_checkpoint"]
    if name not in CHECKPOINTS:
        raise ValueError("expected a final raw or EMA checkpoint filename")
    entry = report["checkpoints"][CHECKPOINTS[name]]
    spec = {}
    arch, size = "yolo11s", [640, 640]
    precision = report.get("precision")
    if "precision_arg" in report:
        arg = report["precision_arg"]
        if (arg not in TRAINING_PRECISIONS or precision not in TRAINING_PRECISIONS
                or arg.removeprefix("amp_") != precision.removeprefix("amp_")):
            raise ValueError("training precision and precision_arg disagree")
    if "arch" in report or "input_wh" in report:
        arch, size = report.get("arch"), report.get("input_wh")
        if (arch not in ("yolo11s", "yolo11m") or not isinstance(size, list)
                or len(size) != 2 or any(type(n) is not int for n in size)
                or size[0] != size[1] or size[0] not in (640, 960, 1280)
                or precision not in TRAINING_PRECISIONS):
            raise ValueError("unsupported training architecture, size or precision")
        spec = {"arch": arch, "input_wh": size, "training_precision": report["precision"]}
    expected = {
        "path": name, "format": "plain weights_only state_dict", "arch_yaml": f"{arch}.yaml",
        "nc": 2, "input_wh": size, "aihub_ids_in_output_order": [302, 303],
    }
    if (any(entry[k] != v for k, v in expected.items()) or report["checkpoint"] != entry
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])):
        raise ValueError("selected checkpoint metadata differs from the phone model contract")
    if not sealed_files_present(directory / name):
        return None
    verified_published(directory / name, entry["sha256"])
    return {
        **spec,
        "arm": arm, "run_tag": tag, "selected_checkpoint": name,
        "checkpoint_sha256": entry["sha256"], "val_report_sha256": hashlib.sha256(data).hexdigest(),
    }


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


def release_family(selection):
    arch = selection.get("arch", "yolo11s").removeprefix("yolo")
    size = selection.get("input_wh", [640, 640])[0]
    return f"interim-{selection['arm']}-{arch}{size}-{selection['checkpoint_sha256'][:12]}"


def check_reference(conversion, manifest):
    data = (conversion / "reference_fp16.json").read_bytes()
    reference = json.loads(data)
    if (hashlib.sha256(data).hexdigest() != manifest["reference_sha256"]
            or reference["model_sha256"] != manifest["model_sha256"]
            or len(reference["images"]) != 50 or manifest["reference_images"] != 50):
        raise ValueError("val50 reference differs from the converted model or manifest")


def label_conversion(conversion, selection):
    """Assign the published identity before exposing the conversion to the APK builder."""
    manifest_path = conversion / "export_manifest.json"
    manifest = read_json(manifest_path)
    source = manifest["source"]
    if (source["kind"], source["file"], source["sha256"]) != (
        "trained", selection["selected_checkpoint"], selection["checkpoint_sha256"]
    ):
        raise ValueError("conversion source differs from selected checkpoint")
    side_path = conversion / "embed" / manifest["sidecar"]
    side = read_json(side_path)
    if "input_wh" in selection and [side["input"]["w"], side["input"]["h"]] != selection["input_wh"]:
        raise ValueError("converted input size differs from the selected checkpoint")
    if (manifest["model_id"] != side["model_id"] or manifest["model_sha256"] != side["artifact_sha256"]
            or side["precision"] != "fp16"):
        raise ValueError("export manifest and sidecar disagree")
    family = release_family(selection)
    side.update(family=family, model_version=family, model_id=family + "-fp16")
    manifest.update(model_id=side["model_id"], publication=selection)
    write_json(side_path, side)
    write_json(manifest_path, manifest)


def verify_apk(apk, conversion, selection, sdk, default_threshold=None, nms_iou=None, nms_mode=None, live=None):
    manifest = read_json(conversion / "export_manifest.json")
    expected_id = release_family(selection) + "-fp16"
    if manifest["publication"] != selection or manifest["model_id"] != expected_id:
        raise ValueError("build directory belongs to a different publication")
    side_path = conversion / "embed" / manifest["sidecar"]
    with ZipFile(apk) as archive:
        prefix = "assets/embedded-model/"
        if archive.read(prefix + side_path.name) != side_path.read_bytes():
            raise ValueError("embedded sidecar differs from the conversion")
        with archive.open(prefix + read_json(side_path)["artifact_file"]) as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != manifest["model_sha256"]:
                raise ValueError("embedded model SHA-256 differs from the conversion")
    aapt = max(sdk.glob("build-tools/[0-9]*/aapt"),
               key=lambda p: tuple(int(n) for n in re.findall(r"\d+", p.parent.name)))
    badging = subprocess.check_output([aapt, "dump", "badging", apk], text=True)
    version = re.search(r"^package: .*? versionName='([^']+)'", badging, re.MULTILINE)
    suffix = release_suffix(default_threshold, nms_iou, nms_mode, live)
    if not version or version[1] != "0.2.0-" + expected_id + suffix:
        raise ValueError("packaged versionName differs from the model or default display threshold")
    with apk.open("rb") as stream:
        apk_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return version[1], apk_sha


def build_selected(directory, selection, converter, reference, default_threshold=None, nms_iou=None, nms_mode=None, live=None, *, app_revision):
    suffix = release_suffix(default_threshold, nms_iou, nms_mode, live)
    builds = Path.home() / "nova508_data" / "builds"
    builds.mkdir(parents=True, exist_ok=True)
    stem = f"demo-c-{selection['arm']}-{selection['run_tag']}-{selection['checkpoint_sha256'][:12]}"
    conversion = builds / (stem + "-conversion")
    apk_dir = builds / (stem + suffix + "-" + app_revision[:12] + "-apk")
    env = dict(os.environ, OMP_NUM_THREADS="2", TF_NUM_INTEROP_THREADS="1",
               TF_NUM_INTRAOP_THREADS="2", NOVA508_PYTHON=sys.executable)
    env.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@17")
    env.setdefault("ANDROID_HOME", "/opt/homebrew/share/android-commandlinetools")
    # Both watchers may become ready together. Run only one local conversion/build at a time.
    with (builds / ".interim-demo.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not conversion.exists():
            with tempfile.TemporaryDirectory(prefix=stem + "-", dir=builds) as tmp:
                stage = Path(tmp)
                approval = stage / "approved-roots.json"
                write_json(approval, {"approval": "DEMO-C selected checkpoint and sealed phone val50",
                                      "approved_roots": [str(directory), str(reference)]})
                try:
                    subprocess.run([
                        sys.executable, "-m", "export.demo_interim",
                        "--checkpoint", directory / selection["selected_checkpoint"],
                        "--checkpoint-sha256", selection["checkpoint_sha256"],
                        "--val-report-sha256", selection["val_report_sha256"],
                        "--reference", reference, "--approval", approval, "--out", stage / "conversion",
                    ], cwd=converter, env={**env, "YOLO_CONFIG_DIR": str(stage / "ultralytics")}, check=True)
                except subprocess.CalledProcessError:
                    comparison = stage / "conversion/comparisons.json"
                    if comparison.is_file():
                        evidence = builds / (stage.name + "-failed-comparisons.json")
                        shutil.copyfile(comparison, evidence)
                        print(f"Failed numeric comparison: {evidence}", file=sys.stderr)
                    raise
                label_conversion(stage / "conversion", selection)
                check_reference(stage / "conversion", read_json(stage / "conversion/export_manifest.json"))
                (stage / "conversion").rename(conversion)
        else:
            manifest = read_json(conversion / "export_manifest.json")
            if manifest["publication"] != selection:
                raise ValueError("existing output belongs to a different publication")
            check_reference(conversion, manifest)
        sdk = Path(env["ANDROID_HOME"])
        if not apk_dir.exists():
            with tempfile.TemporaryDirectory(prefix=stem + "-", dir=builds) as tmp:
                stage = Path(tmp) / "apk"
                command = ["bash", APP / "mobile/tools/build_interim_demo.sh"]
                if live:
                    command.extend(["--live-preview", live])
                command.extend([app_revision, conversion, stage])
                if nms_iou:
                    command.extend([default_threshold or "auto", nms_iou, nms_mode])
                elif default_threshold is not None:
                    command.append(default_threshold)
                subprocess.run(command, env=env, check=True)
                version, apk_sha = verify_apk(stage / APK, conversion, selection, sdk, default_threshold, nms_iou, nms_mode, live)
                stage.rename(apk_dir)
        else:
            version, apk_sha = verify_apk(apk_dir / APK, conversion, selection, sdk, default_threshold, nms_iou, nms_mode, live)
        print(f"{version}\n{apk_sha}  {apk_dir / APK}", flush=True)
        print(f"FP16 comparisons and val50 reference: {conversion}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--tag", required=True, help="tag identifying the published training run")
    parser.add_argument("--default-threshold", choices=DISPLAY_GRID,
                        help="first-launch display percent (default 70); saved preferences take precedence")
    parser.add_argument("--live-preview", choices=LIVE_PROFILES)
    parser.add_argument("--nms-iou", choices=NMS_IOUS)
    parser.add_argument("--nms-mode", choices=NMS_MODES)
    parser.add_argument("--work", required=True, type=Path, help="local root containing the published run directories")
    parser.add_argument("--reference", type=Path, help="local copy of the approved phone reference publication")
    parser.add_argument("--app-revision", help="application revision available in this checkout")
    parser.add_argument("--converter", type=Path, default=APP, help="conversion source checkout")
    parser.add_argument("--inspect", action="store_true", help="check once and print selection; exit 3 if pending")
    args = parser.parse_args()
    try:
        release_suffix(args.default_threshold, args.nms_iou, args.nms_mode, args.live_preview)
    except ValueError as exc:
        parser.error(str(exc))
    revision = None
    if not args.inspect:
        if args.reference is None or not args.app_revision:
            parser.error("a build requires --reference and --app-revision")
        try:
            revision = subprocess.check_output(
                ["git", "-C", APP, "rev-parse", "--verify", "--end-of-options", f"{args.app_revision}^{{commit}}"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except subprocess.CalledProcessError:
            parser.error("--app-revision must name a commit available in this checkout")
    directory = publication_dir(args.work, args.arm, args.tag)
    # Import the same publication verifier used by the conversion checkout.
    converter = args.converter.resolve()
    sys.path.insert(0, str(converter))
    from export.e01_common import strict_json, verified_published

    print(f"{args.arm} {args.tag}: {directory}", flush=True)
    while True:
        selection = read_selection(directory, args.arm, args.tag, verified_published, strict_json)
        if selection:
            print(json.dumps(selection, sort_keys=True), flush=True)
            if not args.inspect:
                build_selected(directory, selection, converter, args.reference.resolve(), args.default_threshold, args.nms_iou, args.nms_mode, args.live_preview, app_revision=revision)
            return 0
        if args.inspect:
            print("waiting for sealed val_report.json and its selected checkpoint")
            return 3
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())

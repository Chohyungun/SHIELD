"""합성 게시와 가짜 adb만 사용한다. 실제 subprocess는 이 시험 폴더에서 금지."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import pytest

from export.e01_checkpoint import TARGETS
from export.e01_common import digest, new_json
from export.e01_publish import publish
from mobile.tools import e01_phone_job as job
from mobile.tools import synth_media


@pytest.fixture(autouse=True)
def forbid_real_commands(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("actual subprocess forbidden in phone tool tests")
    monkeypatch.setattr(subprocess, "run", forbidden)


@pytest.fixture
def publication(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    images = source / "images"
    generated = synth_media.write_images(images, 50, 16, 8, seed=0)
    selection = {"schema": "nova508.e01.selection/v1", "seed": 0,
                 "identity": {"subset_complete_sha256": "e" * 64},
                 "selected": {"phone": [r["file"] for r in generated]},
                 "rows": [{"alias": r["file"], "image_sha256": r["sha256"], "split": "val"}
                          for r in generated]}
    selection_sha = new_json(source / "selection.json", selection)
    sources = {"private/selection_private.json": source / "selection.json"}
    for target in TARGETS:
        folder = source / target.arm
        folder.mkdir()
        artifacts = []
        for precision in ("fp32", "fp16", "int8"):
            model = folder / f"e01_{precision}.tflite"
            model.write_bytes(f"synthetic model {target.arm} {precision}".encode())
            model_sha = digest(model.read_bytes())
            side = {"artifact_sha256": model_sha, "model_id": f"{target.arm}-{precision}",
                    "thresholds": {"score": .25, "iou": .7, "max_det": 300},
                    "precision": precision}
            sidepath = model.with_suffix(".json")
            side_sha = new_json(sidepath, side)
            artifacts.append({"file": model.name, "sidecar": sidepath.name, "precision": precision,
                              "sha256": model_sha, "sidecar_sha256": side_sha,
                              "bytes": model.stat().st_size, "model_id": side["model_id"]})
            sources[f"{target.run_id}/{model.name}"] = model
            sources[f"{target.run_id}/{sidepath.name}"] = sidepath
        onnx = folder / "e01.onnx"
        onnx.write_bytes(b"synthetic onnx")
        sources[f"{target.run_id}/{onnx.name}"] = onnx
        manifest = {"schema": "nova508.e01.export/v1", "source": {
            "run_id": target.run_id, "checkpoint_sha256": target.file_sha256,
            "model_state_sha256": target.state_sha256}, "data": {"selection_sha256": selection_sha},
            "artifacts": artifacts, "onnx": {"file": onnx.name, "sha256": digest(onnx.read_bytes())},
            "val": {"decision": {"deployment_precision": "fp16" if target.arm == "fedavg" else "int8"}}}
        manifest_path = folder / "export_manifest.json"
        new_json(manifest_path, manifest)
        sources[f"{target.run_id}/export_manifest.json"] = manifest_path
    drive = tmp_path / "copy"
    drive.mkdir()
    destination = drive / "exports/e01/pub"
    publish(sources, destination, "pub", deadline=time.monotonic() + 30)
    apk = source / "s1.apk"
    apk.write_bytes(b"synthetic APK")
    monkeypatch.setattr(job, "S1_APK_SHA16", digest(apk.read_bytes())[:16])
    approval = {"subset_id": "e01-frozen-subset", "complete_sha256": "e" * 64,
                "approved_by": "synthetic reviewer", "approved_at": "2026-11-25T00:00:00Z",
                "ref": "synthetic approval", "scope": "phone_import_val50",
                "selection_sha256": selection_sha}
    approval_path = source / "approval.json"
    new_json(approval_path, approval)
    return {"root": destination, "apk": apk, "images": images, "approval": approval_path,
            "selection_sha": selection_sha}


class FakeAdb:
    def __init__(self, apk):
        self.commands = []
        self.files = {"/data/app/s1/base.apk": Path(apk).read_bytes()}
        self.dirs = {job.APP, job.APP + "/inputs", job.APP + "/models"}
        self.locked = self.asleep = self.emulator = self.keep_files = False
        self.last, self.sessions = "old-session", {}
        self.pushes, self.snapshots = [], 0
        self.model_label = "SyntheticDevice"

    def __call__(self, command, **kwargs):
        a = tuple(command[3:])
        self.commands.append(a)
        code, out = 0, ""
        if a[:2] == ("shell", "getprop"):
            out = {"ro.kernel.qemu": "1" if self.emulator else "0",
                   "ro.product.model": self.model_label, "ro.build.version.release": "16",
                   "ro.build.version.sdk": "36", "ro.soc.model": "synthetic"}[a[2]]
        elif a == ("shell", "dumpsys", "window"):
            out = "isKeyguardShowing=" + ("true" if self.locked else "false")
        elif a == ("shell", "dumpsys", "power"):
            out = "mWakefulness=" + ("Asleep" if self.asleep else "Awake")
        elif a == ("shell", "dumpsys", "battery"):
            out = "temperature: 300"
        elif a == ("shell", "pm", "path", job.PKG):
            out = "package:/data/app/s1/base.apk\n"
        elif a == job.SNAPSHOT:
            self.snapshots += 1
            out = "a" * 64 + "  ./files/account@example.invalid.db\n"
        elif a[:2] == ("shell", "sha256sum"):
            out = hashlib.sha256(self.files[a[2]]).hexdigest() + "  " + a[2]
        elif a[:3] == ("shell", "stat", "-c"):
            out = str(len(self.files[a[4]]))
        elif a[:2] == ("shell", "test"):
            flag, path = a[2:]
            if flag == "-L":
                code = 1
            elif flag == "-d":
                code = 0 if path in self.dirs else 1
            else:
                session_file = path.startswith(job.APP + "/sessions/") and path.endswith("footer.json")
                code = 0 if path in self.files or (flag == "-e" and path in self.dirs) or session_file else 1
        elif a[:3] == ("shell", "mkdir", "-p"):
            self.dirs.add(a[3])
        elif a[:1] == ("push",):
            self.pushes.append(a[2])
            self.files[a[2]] = Path(a[1]).read_bytes()
        elif a[:3] == ("shell", "rm", "-f"):
            if not self.keep_files:
                self.files.pop(a[3], None)
        elif a[:2] == ("shell", "find"):
            out = "\n".join(p for p in self.files if p.startswith(a[2] + "/"))
        elif a[:2] == ("shell", "pidof"):
            out = "12345"
        elif a[:1] == ("logcat",):
            assert a[-1] == "--pid=12345"
            out = "Replacing 3 out of 5 node(s) with delegate (XNNPACK) node, yielding 1 partitions"
        elif a[:4] == ("shell", "am", "start", "-S"):
            extras = dict(zip(a[7::3], a[8::3]))
            self.start_session(extras)
        elif a[:3] in (("shell", "am", "start"), ("shell", "am", "force-stop")):
            pass
        elif a[:2] == ("shell", "cat"):
            if a[2].endswith("last_session.txt"):
                out = self.last
            else:
                sid, name = a[2].split("/")[-2:]
                out = self.sessions[sid][name]
        else:
            raise AssertionError(f"unmodelled fake command: {a[0:3]}")
        return subprocess.CompletedProcess(command, code, out, "")

    def start_session(self, extras):
        import io

        from PIL import Image

        sid = "session-" + str(len(self.sessions) + 1)
        self.last = sid
        real = extras["data_origin"] != "synthetic"
        root = job.APP + "/inputs/" + extras["input_path"] + "/"
        images = sorted(p for p in self.files if p.startswith(root))
        model = self.files[job.APP + "/models/" + extras["model"]]
        header = {
            "schema": "nova508.c.session_header.v0", "session_id": sid,
            "created_wall": "2026-11-25T00:00:00Z", "config": {**extras, "s1_analysis": False},
            "app": {"version": "synthetic", "git_commit": "abc", "build_type": "debug", "debuggable": True},
            "device": {"manufacturer": "synthetic", "model": "synthetic", "sdk_int": 36, "is_emulator": False},
            "model": {"model_id": "synthetic", "model_version": "synthetic",
                      "artifact_sha256": digest(model), "class_map_version": "e01-scratch-nc1-v1",
                      "file": extras["model"], "bytes": len(model), "precision": "fp16",
                      "contract_version": "nova508.model_io/v0", "input_hw": [640, 640], "output_kind": "raw"},
            "runtime": {"runtime": "litert", "accelerator_requested": extras["accel"],
                        "accelerator_create_ok": "cpu"},
            "input": {"kind": "file_images", "capture_source": "file_replay"},
            "conditions": {"airplane_mode": False, "plugged_start": True},
            "battery_probe": {"energy_mode": "unsupported"}}
        frames, resources = [], []
        for i, path in enumerate(images if real else images * 3):
            with Image.open(io.BytesIO(self.files[path])) as image:
                width, height = image.size
            frames.append({"i": i, "t_ns": (i + 1) * 100000000, "pts_us": 0,
                           "warmup": i == 0, "n_det": 1, "dropped_before": 0,
                           "src": {"ref": Path(path).name, "w": width, "h": height},
                           "dets": [[0, 0, 4, 4, .9, 0]],
                           "ms": {k: 10 + i if k == "model" else 1 for k in summarize_stages()},
                           "e2e_to": "post", "quality": {"lap_var": 100, "mean": 120, "dark": 0, "sat": 0},
                           "hold": []})
            resources.append({"t_ns": (i + 1) * 100000000,
                              "phase": "warmup" if i == 0 else "measure", "plugged": True,
                              "battery_temp_c": 30, "thermal_status": 0, "battery_pct": 90,
                              "pss_kb": 1000 + i})
        footer = {"session_id": sid, "end_reason": "completed", "frames_processed": len(frames),
                  "frames_dropped_pacing": 0, "frames_dropped_camera": 0, "events_queued": 0,
                  "measured_frames": len(frames) - 1,
                  "end_wall": "2026-11-25T00:01:00Z"}
        self.sessions[sid] = {"header.json": json.dumps(header), "footer.json": json.dumps(footer),
                             "frames.jsonl": "\n".join(map(json.dumps, frames)),
                             "resources.jsonl": "\n".join(map(json.dumps, resources))}


def summarize_stages():
    return ("recv", "decode", "pre", "quality", "model", "post", "display", "e2e")


@pytest.fixture
def fake_adb(publication):
    return FakeAdb(publication["apk"])


@pytest.fixture
def job_args(tmp_path, publication):
    return job.parser().parse_args([
        "--publication", str(publication["root"]), "--publication-id", "pub", "--job-id", "job",
        "--apk", str(publication["apk"]), "--serial", "SECRET-SERIAL", "--out", str(tmp_path / "out"),
        "--n-images", "2", "--accels", "cpu", "--reps", "3"])

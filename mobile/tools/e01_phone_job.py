"""기존 S1 APK 측정 모드 전용 호스트 실행기. import/시험에서는 기기를 호출하지 않는다."""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from export.e01_common import digest, json_bytes, token
from mobile.tools import phone_session as phone
from mobile.tools import summarize
from mobile.tools.e01_phone_common import (
    approved_images,
    filename,
    image_manifest,
    read_json,
    redact,
    repetition_summary,
    sha,
    synthetic_files,
    verified_model,
    write_json,
)
from mobile.tools.measure_matrix import ACCELS, PRECISIONS, battery_temp_c, cool_down, plan

S1_APK_SHA16 = "0f4cac9d7ec84a41"
APP, PKG = phone.app_dir(), phone.PKG
SNAPSHOT = ("shell", "run-as", PKG, "sh", "-c",
            ("'find . -type f -not -path \"./cache/*\" -not -path \"./code_cache/*\" "
             "-exec sha256sum {} +'"))
PROPS = {"ro.kernel.qemu", "ro.product.model", "ro.build.version.release", "ro.build.version.sdk",
         "ro.soc.model"}


class GuardedAdb:
    """허용된 명령 모양만 실행. 삭제는 이 job의 전송 장부에 있는 파일만."""

    def __init__(self, serial, job_id, *, runner=None, adb="adb"):
        self.serial, self.job_id = serial, token(job_id)
        self.runner, self.adb = runner or subprocess.run, adb
        self.roots = (f"{APP}/inputs/{job_id}", f"{APP}/models/{job_id}")
        self.files, self.expected, self.owned = {}, {}, set()
        self.pids, self.apk_path = set(), None
        self.sent, self.refused = collections.Counter(), []

    def session_path(self, path):
        return bool(re.fullmatch(re.escape(APP) + r"/sessions/[A-Za-z0-9_-]+/"
                                 r"(?:header.json|frames.jsonl|resources.jsonl|footer.json)", path))

    def safe_path(self, path):
        return path in {APP, f"{APP}/inputs", f"{APP}/models", *self.roots} or self.file_path(path)

    def file_path(self, path):
        if path not in self.files:
            return False
        for root in self.roots:
            if path.startswith(root + "/"):
                try:
                    filename(path[len(root) + 1:])
                except ValueError:
                    return False
                return True
        return False

    def classify(self, a):
        if a == SNAPSHOT:
            return "private_snapshot"
        if len(a) == 3 and a[:2] == ("shell", "getprop") and a[2] in PROPS:
            return "getprop"
        if len(a) == 3 and a[:2] == ("shell", "dumpsys") and a[2] in {"window", "power", "battery"}:
            return "dumpsys_" + a[2]
        if a == ("shell", "pm", "path", PKG):
            return "apk_path"
        if a == ("shell", "pidof", PKG):
            return "app_pid"
        if a == ("shell", "am", "force-stop", PKG):
            return "stop_measurement"
        if (len(a) == 3 and a[0] == "push" and self.file_path(a[2])
                and a[1] == str(self.files[a[2]]) and a[2] in self.owned):
            return "push_owned_file"
        if (len(a) == 4 and a[:3] == ("shell", "rm", "-f") and a[3] in self.owned
                and self.file_path(a[3])):
            return "remove_owned_file"
        if len(a) == 4 and a[:3] == ("shell", "mkdir", "-p") and a[3] in self.roots:
            return "mkdir_job"
        if (len(a) == 4 and a[:2] == ("shell", "test") and a[2] in {"-e", "-f", "-d", "-L"}
                and (self.safe_path(a[3]) or self.session_path(a[3]))):
            return "test_path"
        if (len(a) == 3 and a[:2] == ("shell", "sha256sum")
                and (self.file_path(a[2]) or a[2] == self.apk_path)):
            return "file_sha256"
        if len(a) == 5 and a[:4] == ("shell", "stat", "-c", "%s") and self.file_path(a[4]):
            return "file_size"
        if (len(a) == 5 and a[:2] == ("shell", "find") and a[2] in self.roots
                and a[3:] == ("-mindepth", "1")):
            return "job_remaining"
        if (len(a) == 3 and a[:2] == ("shell", "cat")
                and (a[2] == f"{APP}/sessions/last_session.txt" or self.session_path(a[2]))):
            return "session_read"
        if (len(a) == 5 and a[:4] == ("logcat", "-d", "-v", "threadtime")
                and a[4].startswith("--pid=") and a[4][6:] in self.pids):
            return "app_logcat"
        if a == ("shell", "am", "start", "-n", f"{PKG}/.MainActivity"):
            return "open_app"
        prefix = ("shell", "am", "start", "-S", "-n", f"{PKG}/.MainActivity")
        if a[:6] == prefix and (len(a) - 6) % 3 == 0:
            extras = {}
            for flag, key, value in zip(a[6::3], a[7::3], a[8::3]):
                if (flag != "--es" or key in extras or key not in phone.ALLOWED_EXTRAS | {"autostart"}
                        or not phone.SAFE.fullmatch(value)):
                    return None
                extras[key] = value
            if (extras.get("autostart") == "true" and extras.get("mode") == "measure"
                    and extras.get("input") == "file_images" and extras.get("input_path") == self.job_id
                    and f"{APP}/models/{extras.get('model')}" in self.files
                    and extras.get("accel") in ACCELS and extras.get("save_event_frames") == "false"):
                return "start_measurement"
        return None

    def run(self, *args, check=True, timeout=300):
        if (not self.serial or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", self.serial)
                or self.serial.startswith("emulator-")):
            raise ValueError("physical device serial required; emulator refused")
        kind = self.classify(tuple(args))
        if kind is None:
            # 인수·경로·serial을 기록하지 않으며 실행되지 않은 명령은 sent에 세지 않는다.
            known = {"install", "uninstall", "reboot", "root", "logcat", "shell"}
            label = args[0] if args and args[0] in known else "unsupported"
            words = {"pm", "clear", "uninstall", "disable", "hide", "settings", "put", "svc",
                     "cmd", "package", "wipe", "rm", "-f", "-rf", "sh", "-c", "-d"}
            for word in args[1:3]:
                if word not in words:
                    break
                label += " " + word
            self.refused.append({"command": label,
                                 "reason": "not in E01 command allowlist"})
            raise ValueError("refused command outside E01 allowlist")
        self.sent[kind] += 1
        try:
            result = self.runner([self.adb, "-s", self.serial, *args], capture_output=True,
                                 text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"{kind} transport failure ({type(exc).__name__})") from None
        if check and result.returncode:
            raise RuntimeError(f"{kind} failed (exit {result.returncode})")
        if kind == "app_pid" and result.returncode == 0:
            self.pids = {p for p in result.stdout.split() if p.isdecimal()}
        return result

    def test(self, flag, path):
        result = self.run("shell", "test", flag, path, check=False)
        if result.returncode not in {0, 1}:
            raise RuntimeError("remote test failed")
        return result.returncode == 0

    def check_parents(self):
        for path in (APP, f"{APP}/inputs", f"{APP}/models", *self.roots):
            if self.test("-L", path):
                raise ValueError("remote job ancestor symlink refused")


def check_unlocked(adb):
    window = adb.run("shell", "dumpsys", "window").stdout
    power = adb.run("shell", "dumpsys", "power").stdout
    if (set(re.findall(r"isKeyguardShowing=(true|false)", window)) != {"false"}
            or set(re.findall(r"mWakefulness=([A-Za-z]+)", power)) != {"Awake"}):
        raise ValueError("phone locked, asleep, or lock state unknown")


def preflight(adb, apk):
    if not sha(apk).startswith(S1_APK_SHA16):
        raise ValueError("local APK does not match the frozen S1 APK")
    if adb.run("shell", "getprop", "ro.kernel.qemu").stdout.strip() == "1":
        raise ValueError("emulator refused")
    check_unlocked(adb)
    paths = adb.run("shell", "pm", "path", PKG).stdout.strip().splitlines()
    if len(paths) != 1 or not re.fullmatch(r"package:/[A-Za-z0-9_./=+~-]+\.apk", paths[0]):
        raise ValueError("single installed APK path required")
    adb.apk_path = paths[0][8:]
    installed = adb.run("shell", "sha256sum", adb.apk_path).stdout.split()
    if not installed or installed[0] != sha(apk):
        raise ValueError("installed APK differs from the S1 APK")
    return {"installed_apk_sha256": installed[0], **{
        name: adb.run("shell", "getprop", prop).stdout.strip() for name, prop in (
            ("model", "ro.product.model"), ("android", "ro.build.version.release"),
            ("sdk", "ro.build.version.sdk"), ("soc", "ro.soc.model"))}}


def private_snapshot(adb):
    text = adb.run(*SNAPSHOT, timeout=120).stdout
    snapshot = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+(\./.+)", line.strip())
        if not match or match[2] in snapshot:
            raise ValueError("private snapshot malformed; comparison unavailable")
        snapshot[match[2]] = match[1]
    return snapshot


def compare_snapshots(before, after):
    return {"available": True, "files_before": len(before), "files_after": len(after),
            "changed": sum(before[n] != after[n] for n in before.keys() & after.keys()),
            "added": len(after.keys() - before.keys()), "removed": len(before.keys() - after.keys())}


def remote_matches(adb, remote, local, expected=None):
    if adb.test("-L", remote):
        raise ValueError("remote file symlink refused")
    if not adb.test("-e", remote):
        return False
    if not adb.test("-f", remote):
        raise ValueError("remote target is not a regular file")
    size = adb.run("shell", "stat", "-c", "%s", remote).stdout.strip()
    checksum = adb.run("shell", "sha256sum", remote).stdout.split()
    if not size.isdecimal() or not checksum or not re.fullmatch(r"[0-9a-f]{64}", checksum[0]):
        raise ValueError("remote size/hash unreadable")
    expected = expected or {"bytes": local.stat().st_size, "sha256": sha(local)}
    return int(size) == expected["bytes"] and checksum[0] == expected["sha256"]


def transfer_state(adb, journal, binding, *, require_existing=False):
    """읽기만 수행한다. 장부 전체를 검증하기 전에는 소유권도 복원하지 않는다."""
    if any(not adb.file_path(remote) for remote in adb.files):
        raise ValueError("transfer destination outside flat job folders")
    expected = adb.expected or {remote: {"sha256": sha(local), "bytes": local.stat().st_size}
                               for remote, local in adb.files.items()}
    if set(expected) != set(adb.files):
        raise ValueError("sealed transfer inventory mismatch")
    fingerprint = digest(json_bytes({
        "schema": "nova508.e01.device_fingerprint/v1", "serial": adb.serial,
        "properties": {prop: adb.run("shell", "getprop", prop).stdout.strip()
                       for prop in ("ro.product.model", "ro.soc.model")}}))
    state = {"schema": "nova508.e01.phone_transfer/v1", "device_fingerprint": fingerprint,
             "binding": binding, "files": expected, "owned": []}
    if journal.is_symlink():
        raise ValueError("resume journal symlink refused")
    if journal.exists():
        saved = read_json(journal)
        if (not isinstance(saved, dict) or set(saved) != set(state)
                or saved.get("schema") != state["schema"]):
            raise ValueError("resume journal malformed or missing device fingerprint")
        if saved["device_fingerprint"] != fingerprint:
            raise ValueError("resume journal device fingerprint mismatch")
        if saved["binding"] != binding or saved["files"] != expected:
            raise ValueError("resume journal belongs to different inputs/model/job")
        owned = saved["owned"]
        if (not isinstance(owned, list) or any(not isinstance(p, str) for p in owned)
                or len(set(owned)) != len(owned) or not set(owned) <= expected.keys()):
            raise ValueError("resume journal owns malformed or unexpected paths")
        state["owned"] = owned
    elif require_existing:
        raise ValueError("resume requires an existing device-bound journal")
    return state


def transfer(adb, journal, binding):
    state = transfer_state(adb, journal, binding)
    expected = state["files"]
    adb.owned = set(state["owned"])
    write_json(journal, state)
    adb.check_parents()
    for root in adb.roots:
        adb.run("shell", "mkdir", "-p", root)
    check_remote_inventory(adb, complete=False)
    sent, reused = [], []
    for remote, local in adb.files.items():
        if (local.is_symlink() or sha(local) != expected[remote]["sha256"]
                or local.stat().st_size != expected[remote]["bytes"]):
            raise ValueError("local transfer source changed after verification")
        adb.check_parents()
        present = adb.test("-e", remote) or adb.test("-L", remote)
        if present and remote not in adb.owned:
            raise ValueError("existing remote file has no ownership journal; will not overwrite")
        if remote_matches(adb, remote, local, expected[remote]):
            reused.append(remote)
            continue
        adb.owned.add(remote)
        state["owned"] = sorted(adb.owned)
        write_json(journal, state)  # push 도중 연결이 끊겨도 부분 파일 소유권을 복원한다.
        adb.run("push", str(local), remote)
        if not remote_matches(adb, remote, local, expected[remote]):
            raise ValueError("push size/SHA verification failed")
        sent.append(remote)
    check_remote_inventory(adb, complete=True)
    return {"sent": len(sent), "reused_verified": len(reused), "verified_files": len(expected)}


def check_remote_inventory(adb, *, complete):
    adb.check_parents()
    found = set()
    for root in adb.roots:
        found.update(adb.run("shell", "find", root, "-mindepth", "1").stdout.splitlines())
    found.discard("")
    if not found <= adb.files.keys() or (complete and found != adb.files.keys()):
        raise ValueError("remote job inventory differs; unknown files will not be used or removed")


def cleanup(adb):
    errors = []
    for remote in sorted(adb.owned):
        try:
            adb.check_parents()
            if adb.test("-L", remote):
                raise ValueError("cleanup file replaced by symlink")
            adb.run("shell", "rm", "-f", remote)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(type(exc).__name__)
    remaining = None
    try:
        adb.check_parents()
        remaining = 0
        for root in adb.roots:
            if adb.test("-e", root):
                lines = adb.run("shell", "find", root, "-mindepth", "1").stdout.splitlines()
                remaining += len([s for s in lines if s.strip()])
    except (OSError, ValueError, RuntimeError) as exc:
        errors.append(type(exc).__name__)
        remaining = None
    return {"owned_files": len(adb.owned), "remaining_entries": remaining,
            "verified_zero": remaining == 0 and not errors, "errors": errors,
            "empty_job_directories_retained": True}


class SessionProvenanceError(ValueError):
    def __init__(self, message, provenance):
        super().__init__(message)
        self.provenance = provenance


def session_provenance(header, extras, inputs, model_sha):
    # 형식이 깨진 header는 사유가 남는 실패로 끝낸다(run_job이 TypeError를 기록하고 정리한다).
    if not isinstance(header, dict):
        raise TypeError("measurement header must be an object")
    for name in ("config", "model", "device"):
        if not isinstance(header.get(name), dict):
            raise TypeError(f"measurement header {name} must be an object")
    config, model = header["config"], header["model"]
    requested = {key: extras[key] for key in ("input_path", "data_origin", "tag", "accel")}
    requested.update(kind=inputs["kind"], model_sha256=model_sha)
    observed = {key: config.get(key) for key in ("input_path", "data_origin", "tag", "accel")}
    observed.update(kind={"synthetic": "synthetic", "aihub_71447": "real"}.get(
        observed["data_origin"]), model_sha256=model.get("artifact_sha256"))
    provenance = {"requested": requested, "observed": observed}
    mismatches = [key for key in requested if requested[key] != observed[key]]
    if mismatches:
        raise SessionProvenanceError("measurement session provenance mismatch: "
                                     + ", ".join(mismatches), provenance)
    if (header["device"].get("is_emulator") or header.get("measurement_eligible") is False
            or config.get("s1_analysis") or config.get("input") != "file_images"):
        raise SessionProvenanceError("measurement session mode mismatch", provenance)
    return provenance


def collect_session(adb, out, extras, inputs, model_sha, timeout):
    before = phone.latest_session(adb)
    phone.start(adb, **extras)  # 기존 도구. 전체 logcat을 비우는 run_session은 호출하지 않는다.
    sid, end = before, time.monotonic() + 60
    while sid == before and time.monotonic() < end:
        time.sleep(1)
        sid = phone.latest_session(adb)
    if not sid or sid == before:
        raise TimeoutError("measurement session did not start")
    token(sid)
    if not phone.wait_footer(adb, sid, timeout_s=timeout):
        raise TimeoutError("measurement footer timeout")
    footer = json.loads(adb.run("shell", "cat", f"{APP}/sessions/{sid}/footer.json").stdout)
    header = json.loads(adb.run("shell", "cat", f"{APP}/sessions/{sid}/header.json").stdout)
    provenance = session_provenance(header, extras, inputs, model_sha)
    if footer["end_reason"] != "completed":
        return {"end_reason": footer["end_reason"], "summary": None, "provenance": provenance}
    with tempfile.TemporaryDirectory(prefix="e01-phone-session-") as temp:
        directory = Path(temp)
        write_json(directory / "header.json", header)
        write_json(directory / "footer.json", footer)
        for name in ("frames.jsonl", "resources.jsonl"):
            raw = adb.run("shell", "cat", f"{APP}/sessions/{sid}/{name}").stdout
            (directory / name).write_text(raw)
        s = summarize.summarize(directory)
        frames = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()
                  if line.strip()]
        names = {row["file"] for row in inputs["images"]}
        selected = []
        for f in frames:
            if f.get("src", {}).get("ref") not in names:
                raise ValueError("session contains unknown input image")
            selected.append({k: f[k] for k in ("i", "warmup", "n_det", "src", "dets")})
        if inputs["kind"] == "real" and {f["src"]["ref"] for f in selected} != names:
            raise ValueError("real session did not log all 50 approved images")
        adb.run("shell", "pidof", PKG, check=False)
        delegation = {"effective": None, "source": "app PID unavailable"}
        if adb.pids:
            logs = "\n".join(adb.run("logcat", "-d", "-v", "threadtime", "--pid=" + pid).stdout
                             for pid in sorted(adb.pids))
            delegation = phone.parse_delegation(logs)
        summary = {"model_ms": {k: s["stages_ms"]["model"][k] for k in ("n", "p50", "p95", "mean")},
                   "stages_p50": {k: v["p50"] for k, v in s["stages_ms"].items()},
                   "pss_kb_max": s["memory"]["pss_kb_max"], "thermal": s["thermal"],
                   "runtime": s["runtime"], "frames": s["frames"], "delegation": delegation,
                   "provenance": provenance}
        if not summary["model_ms"]["n"]:
            raise ValueError("no measured frames after warmup")
        # 원본 세션/로그cat은 보존하지 않는다. 비교에 필요한 필드와 요약만 기록한다.
        write_json(out / "detections.json", {
            "schema": "nova508.e01.phone_detections/v1", "kind": provenance["observed"]["kind"],
            "provenance": provenance,
            "model_sha256": model_sha, "selection_sha256": inputs["selection_sha256"],
            "frames": selected}, serial=adb.serial)
        write_json(out / "summary.json", summary, serial=adb.serial)
        return {"end_reason": footer["end_reason"], "summary": summary, "provenance": provenance}


def _bind_transfer_files(adb, files, inputs, bundle):
    for path in files:
        remote = f"{adb.roots[0]}/{path.name}"
        adb.files[remote] = path
        row = next(r for r in inputs["images"] if r["file"] == path.name)
        expected_sha = row["sha256"]
        if inputs["kind"] == "real":
            expected_sha = next(r["image_sha256"] for r in bundle["selection"]["rows"]
                                if r["alias"] == path.name)
        adb.expected[remote] = {"sha256": expected_sha, "bytes": row["bytes"]}
    for item in bundle["artifacts"].values():
        for path, checksum in ((item["path"], item["sha256"]),
                               (item["sidecar_path"], item["sidecar_sha256"])):
            remote = f"{adb.roots[1]}/{path.name}"
            adb.files[remote] = path
            adb.expected[remote] = {"sha256": checksum, "bytes": path.stat().st_size}


def run_job(args, *, runner=None):
    out = Path(args.out)
    if out.is_symlink() or out.resolve().is_relative_to(Path(args.publication).resolve()):
        raise ValueError("output must be outside the verified publication and not a symlink")
    if out.exists() and not args.resume:
        raise ValueError("output exists; use explicit resume for this job only")
    attempt = 0
    if args.resume and (out / "result.json").exists():
        previous = read_json(out / "result.json")
        if previous["status"] == "ok":
            raise ValueError("completed job cannot be resumed")
        if previous["job_id"] != args.job_id:
            raise ValueError("resume output belongs to another job")
        attempt = previous.get("attempt", 0) + 1
        write_json(out / "attempts" / f"{attempt - 1}.json", previous, serial=args.serial)
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "nova508.e01.phone_job/v1", "status": "error", "kind": args.kind,
              "job_id": token(args.job_id), "attempt": attempt, "sessions": [],
              "claim": "no phone mAP; no J/frame"}
    adb, before, started = None, None, False
    try:
        if not 1 <= args.reps <= 100 or not 1 <= args.n_images <= 100 or args.duration_s <= 0:
            raise ValueError("invalid measurement bounds")
        precisions, accels = args.precisions.split(","), args.accels.split(",")
        if (not precisions or not set(precisions) <= set(PRECISIONS)
                or len(set(precisions)) != len(precisions) or not accels
                or not set(accels) <= set(ACCELS) or len(set(accels)) != len(accels)):
            raise ValueError("invalid measurement conditions")
        bundle = verified_model(args.publication, args.publication_id, args.model, precisions)
        if args.kind == "real":
            files = approved_images(bundle, args.approval, args.images)
        else:
            directory = out / "synthetic_inputs"
            files = synthetic_files(directory, args.n_images,
                                    create=not args.resume or not directory.exists())
        inputs = image_manifest(files, args.kind, bundle["selection_sha256"])
        if (args.resume and (out / "input_manifest.json").exists()
                and read_json(out / "input_manifest.json") != inputs):
            raise ValueError("resume input bytes changed")
        write_json(out / "input_manifest.json", inputs)
        adb = GuardedAdb(args.serial, args.job_id, runner=runner, adb=args.adb)
        result["device"] = preflight(adb, Path(args.apk))
        _bind_transfer_files(adb, files, inputs, bundle)
        binding = {
            "job_id": args.job_id, "publication_id": args.publication_id,
            "run_id": bundle["target"].run_id, "inputs": inputs}
        journal = out / "transfer_state.json"
        # 앱 실행도 기기 쓰기다. 재개 장부 검증이 반드시 그보다 먼저 끝나야 한다.
        state = transfer_state(adb, journal, binding, require_existing=args.resume)
        result["device"]["fingerprint"] = state["device_fingerprint"]
        before = private_snapshot(adb)
        phone.ensure_app_dirs(adb)
        result["transfer"] = transfer(adb, journal, binding)
        result["model"] = {"run_id": bundle["target"].run_id,
                           "deployment_precision": bundle["manifest"]["val"]["decision"]["deployment_precision"],
                           "selection_sha256": bundle["selection_sha256"]}
        conditions = plan(0, args.reps, precisions, accels)
        for c in conditions:
            entry = {**c, "status": "error", "temperature_start_c": cool_down(adb, 33, 20)}
            result["sessions"].append(entry)
            check_unlocked(adb)
            check_remote_inventory(adb, complete=True)
            # real은 50장 한 번을 모두 로그에 남긴다. 합성 지연 회차와 분리한다.
            extras = {"mode": "measure", "input": "file_images", "input_path": args.job_id,
                      "model": f"{args.job_id}/{bundle['artifacts'][c['precision']]['file']}",
                      "accel": c["accel"], "duration_s": args.duration_s if args.kind == "synthetic" else 0,
                      "measure_frames": 50, "warmup_frames": 10 if args.kind == "synthetic" else 0,
                      "warmup_min_s": 5 if args.kind == "synthetic" else 0,
                      "data_origin": "synthetic" if args.kind == "synthetic" else "aihub_71447",
                      "save_event_frames": False, "tag": f"{args.job_id}_{c['precision']}_{c['accel']}_r{c['rep']}"}
            started = True
            session_dir = f"sessions/attempt-{attempt}/{c['precision']}_{c['accel']}_r{c['rep']}"
            entry["session_output"] = session_dir
            got = collect_session(adb, out / session_dir,
                                  extras, inputs, bundle["artifacts"][c["precision"]]["sha256"],
                                  args.duration_s + 300)
            entry.update(got, temperature_end_c=battery_temp_c(adb))
            if entry["end_reason"] != "completed":
                raise RuntimeError("measurement stopped: " + entry["end_reason"])
            entry["status"] = "ok"
        result["status"] = "ok"
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        if result["sessions"] and result["sessions"][-1]["status"] == "error":
            result["sessions"][-1].setdefault("end_reason", "host_error")
            result["sessions"][-1]["reason"] = result["reason"]
            if isinstance(exc, SessionProvenanceError):
                result["sessions"][-1]["provenance"] = exc.provenance
    finally:
        if adb is not None:
            if started and result["status"] != "ok":
                try:
                    adb.run("shell", "am", "force-stop", PKG)
                except RuntimeError:
                    result["stop_error"] = "measurement stop unavailable"
            if adb.owned:
                result["cleanup"] = cleanup(adb)
                if not result["cleanup"]["verified_zero"]:
                    result["status"] = "error"
                    result["cleanup_reason"] = "owned job cleanup not verified zero"
            if before is not None:
                try:
                    result["private_store"] = compare_snapshots(before, private_snapshot(adb))
                except (OSError, ValueError, RuntimeError):
                    result["private_store"] = {"available": False}
                    result["status"] = "error"
            result["commands_sent_by_kind"] = dict(adb.sent)
            result["refused_commands"] = adb.refused
        else:
            result.update(commands_sent_by_kind={}, refused_commands=[])
        result["repetitions"] = repetition_summary(result["sessions"])
        write_json(out / "result.json", result, serial=args.serial)
    return redact(result, args.serial)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--publication", required=True)
    ap.add_argument("--publication-id", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--model", choices=("fedavg", "pooled"), default="fedavg")
    ap.add_argument("--precisions", default="fp16")
    ap.add_argument("--accels", default=",".join(ACCELS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kind", choices=("synthetic", "real"), default="synthetic")
    ap.add_argument("--approval")
    ap.add_argument("--images")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--duration-s", type=int, default=20)
    ap.add_argument("--apk", required=True)
    ap.add_argument("--serial", required=True)
    ap.add_argument("--adb", default=phone.default_adb())
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run_job(args)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "reason": redact(str(exc), args.serial)}))
        return 1
    print(json.dumps({"status": result["status"], "sessions": len(result["sessions"])}))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

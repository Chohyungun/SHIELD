"""Compare live-preview stability on one private own-capture MP4, without ground truth."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, deque
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

PACKAGE = "org.nova508.ondevice.demo"
SESSION = "/sdcard/Android/data/" + PACKAGE + "/files/sessions"
MODEL_DIR = "assets/embedded-model/"
OWN_ROOT = Path.home() / "nova508_data/own_capture"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timeline(video):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
        "frame=best_effort_timestamp_time,duration_time,pkt_duration_time:stream=start_time,duration", "-of", "json", video,
    ]))
    def us(value):
        return int((Decimal(value) * 1_000_000).to_integral_value())
    rows = data["frames"]
    pts = [us(row["best_effort_timestamp_time"]) for row in rows]
    if not pts or any(b <= a for a, b in pairwise(pts)):
        raise ValueError("video requires strictly increasing frame timestamps")
    end = rows[-1].get("duration_time") or rows[-1].get("pkt_duration_time")
    stop = pts[-1] + us(end) if end is not None else us(data["streams"][0]["duration"]) + pts[0]
    if stop <= pts[-1]:
        raise ValueError("unknown final frame duration")
    return pts, stop


def assignments(current, old):
    """Current score order, best unmatched same-class box, inclusive IoU 0.50."""
    unused = set(range(len(old)))
    found = {}
    for i, (x, y, w, h, _, cls) in enumerate(current):
        best = None
        high = 0.0
        for j, (ox, oy, ow, oh, _, oc) in enumerate(old):
            if j not in unused or oc != cls:
                continue
            area = max(0, min(x + w, ox + ow) - max(x, ox)) * max(0, min(y + h, oy + oh) - max(y, oy))
            overlap = area / (w * h + ow * oh - area)
            if overlap >= .5 and overlap > high:
                best, high = j, overlap
        if best is not None:
            found[i] = best
            unused.remove(best)
    return found


class Preview:
    def __init__(self, policy):
        self.enabled = policy == "2of3"
        self.history = deque(maxlen=2)
        self.size = None

    def frame(self, boxes, size):
        if not self.enabled:
            return boxes
        if self.size != size:
            self.history.clear()
            self.size = size
        votes = set()
        for old in self.history:
            votes.update(assignments(boxes, old))
        self.history.append(boxes)
        return [b for i, b in enumerate(boxes) if i in votes]


def summarize(rows, pts, end):
    """Every row is a processed source frame. Unknown tail is excluded, never counted as blank."""
    if len(rows) > len(pts):
        raise ValueError("more frames than video")
    durations = Counter()
    counts, blanks = [], []
    prev, lengths = [], []
    start = None
    last_size = None
    for i, (p, size, boxes) in enumerate(rows):
        if abs(p - pts[i]) > 1:
            raise ValueError(f"PTS mismatch at frame {i}: {p}, {pts[i]}")
        links = assignments(boxes, prev) if size == last_size else {}
        continued = set(links.values())
        durations.update(n for j, n in enumerate(lengths) if j not in continued)
        lengths = [lengths[links[j]] + 1 if j in links else 1 for j in range(len(boxes))]
        prev, last_size = boxes, size
        counts.append(len(boxes))
        if not boxes and start is None:
            start = pts[i]
        if boxes and start is not None:
            blanks.append([start, pts[i]])
            start = None
    # A track that is present at the clip boundary has no observed disappearance.
    if start is not None:
        blanks.append([start, pts[len(rows)] if len(rows) < len(pts) else end])
    return {"frames": len(rows), "source_frames": len(pts), "boxes": sum(counts),
            "boxes_per_frame": sum(counts) / len(counts) if counts else None, "counts": counts,
            "one_frame_tracks": durations[1], "two_frame_tracks": durations[2],
            "right_censored_tracks": len(lengths), "empty_intervals_us": blanks}


def host(video, pts, end, args):
    import cv2

    from export import manifest, nms, realdata
    from export.runners import LiteRtRunner

    def model(path):
        side = manifest.verify_sidecar(path, path.with_suffix(".json"))
        if side.get("precision") != "fp16" or side["output"]["kind"] != "raw":
            raise ValueError("expected a verified FP16 raw model")
        return LiteRtRunner(path), side

    paths = [path.resolve(strict=True) for path in args.models]
    models = {path: model(path) for path in dict.fromkeys(paths)}
    configs = [args.baseline, args.candidate]
    filters = [Preview(c[3]) for c in configs]
    rows = [[], []]
    capture = cv2.VideoCapture(str(video))
    try:
        for p in pts:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("decoder ended before the source timeline")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            raw = {}
            for k, path in enumerate(paths):
                runner, side = models[path]
                ih, iw = side["input"]["h"], side["input"]["w"]
                if path not in raw:
                    tensor, _ = realdata.letterbox_nchw(rgb, ih, iw)
                    raw[path], = runner.run(tensor)
                pct, iou, mode, _ = configs[k]
                boxes = nms.postprocess_raw(raw[path], pct / 100, iou, 300, w, h, iw, ih,
                                            manifest.output_coords(side["output"], side["sidecar_version"]), class_agnostic=mode == "agnostic")
                visible = [[*b["bbox_xywh"], b["score"], b["class_index"]] for b in boxes]
                rows[k].append((p, (w, h), filters[k].frame(visible, (w, h))))
        if capture.read()[0]:
            raise ValueError("decoder produced frames beyond the source timeline")
    finally:
        capture.release()
    return [dict(summarize(frames, pts, end), model_sha256=models[path][1]["artifact_sha256"],
                 policy=config, end_reason="completed", runtime="host_litert_cpu",
                 device_stop=None, device_fallback=None)
            for frames, path, config in zip(rows, paths, configs, strict=True)]


def packaged(apk):
    with ZipFile(apk) as z:
        names = [n for n in z.namelist() if n.startswith(MODEL_DIR) and n.endswith(".json")]
        name, = names
        side = json.loads(z.read(name))
        with z.open(MODEL_DIR + side["artifact_file"]) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != side["artifact_sha256"]:
                raise ValueError("packaged model SHA mismatch")
        return side


def device_rows(header, footer, frames, pts, end, name, size, model_sha):
    src, cfg = header["input"], header["config"]
    if (src["kind"], src["file"], src["bytes"], cfg["data_origin"], cfg["pacing"]) != (
            "own_rehearsal_video", name, size, "own_capture", "max"):
        raise ValueError("unexpected rehearsal source or pacing")
    if (header["model"]["artifact_sha256"] != model_sha or header["session_id"] != footer["session_id"]
            or footer["frames_dropped_pacing"] != 0 or footer["frames_processed"] != len(frames)):
        raise ValueError("session identity, model or frame count mismatch")
    meta = src["display_persistence"]
    opts = {(1, 1): "plain", (2, 3): "2of3"}
    profile = opts[(meta["n"], meta["m"])]
    if not meta["same_class"] or meta["iou"] != .5:
        raise ValueError("unsupported preview policy")
    preview = Preview(profile)
    threshold = src["display_threshold_percent"] / 100
    rows = []
    for i, f in enumerate(frames):
        ds = f["dets"]
        if f["i"] != i or len(ds) != f["n_det"]:
            raise ValueError("truncated or skipped detection record")
        dims = f["src"]["w"], f["src"]["h"]
        rows.append((f["pts_us"], dims, preview.frame([b for b in ds if b[4] >= threshold], dims)))
    if footer["end_reason"] == "completed" and len(rows) != len(pts):
        raise ValueError("incomplete video despite normal completion")
    runtime = header["runtime"]
    results = summarize(rows, pts, end)
    results.update(session=header["session_id"], app=header["app"], model_sha256=model_sha,
                   display_percent=src["display_threshold_percent"], persistence=profile,
                   nms=header["model"].get("demo_postprocess"),
                   runtime=runtime, end_reason=footer["end_reason"], budget_detail=footer.get("budget_detail"),
                   device_stop=footer["end_reason"] != "completed",
                   device_fallback=runtime["fallback_reason"], error=footer.get("error"))
    return results


def phone(video, pts, end, args, sha):
    adb = str(Path(os.environ.get("ANDROID_HOME", "/opt/homebrew/share/android-commandlinetools")) / "platform-tools/adb")
    if args.serial and (":" in args.serial or args.serial.startswith("emulator-")):
        raise ValueError("use a USB team phone serial")
    target = ["-s", args.serial] if args.serial else ["-d"]

    def call(*parts, check=True, timeout=90):
        return subprocess.run([adb, *target, *map(str, parts)], check=check, capture_output=True,
                              text=True, timeout=timeout)

    def read(path):
        res = call("shell", "cat", path, check=False)
        if res.returncode and "No such file" in (res.stdout + res.stderr):
            return None
        res.check_returncode()
        return res.stdout.strip()

    if call("get-state").stdout.strip() != "device":
        raise ValueError("no authorized rehearsal device")
    device = call("shell", "getprop", "ro.product.model").stdout.strip()
    if device.upper().startswith("SM-S906") or call("shell", "getprop", "ro.kernel.qemu").stdout.strip() == "1":
        raise ValueError("use the team rehearsal phone; S22+ and emulators are excluded")
    root = f"/sdcard/Android/data/{PACKAGE}/files/rehearsal"
    name = f"rehearsal-{sha}.mp4"
    remote = root + "/" + name
    result = []
    for apk in args.apks:
        side = packaged(apk)
        model_sha = side["artifact_sha256"]
        apk_sha = digest(apk)
        sdk = Path(adb).parent.parent
        badging = subprocess.check_output([sdk / "build-tools/36.0.0/aapt", "dump", "badging", apk], text=True)
        package = badging.splitlines()[0]
        version = re.search(r"versionName='([^']+-live-(?:plain|2of3))'", package)
        if f"name='{PACKAGE}'" not in package or not version:
            raise ValueError("both APKs must support the private own-rehearsal input (live-plain or live-2of3)")
        call("install", "-r", apk, timeout=180)
        path = call("shell", "pm", "path", PACKAGE).stdout.strip()
        if not re.fullmatch(r"package:/data/app/[a-zA-Z0-9_~+./=-]+/base\.apk", path):
            raise ValueError("expected a single installed base APK")
        if call("shell", "sha256sum", path[8:]).stdout.split()[0] != apk_sha:
            raise ValueError("installed APK differs from reviewed file")
        activity = PACKAGE + "/.DemoActivity"
        call("shell", "am", "start", "-W", "-n", activity)
        call("shell", "mkdir", "-p", root)
        if call("shell", "test", "-f", remote, check=False).returncode:
            call("push", video, remote, timeout=600)
        if call("shell", "sha256sum", remote).stdout.split()[0] != sha:
            raise ValueError("private device video differs from source")
        marker = SESSION + "/last_session.txt"
        before = read(marker)
        launched = call("shell", "am", "start", "-W", "--activity-single-top", "-n", activity, "--es",
                        "org.nova508.demo.extra.OWN_REHEARSAL_VIDEO", name)
        if "Status: ok" not in launched.stdout:
            raise RuntimeError("activity launch failed")
        started = time.monotonic()
        deadline = started + max(180, (end - pts[0]) / 1e6 * 6 + 90)
        entry = None
        while time.monotonic() < deadline:
            sid = read(marker)
            if sid == before or not sid:
                if time.monotonic() - started > 45:
                    break
            elif re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", sid):
                folder = f"{SESSION}/{sid}/"
                tail = read(folder + "footer.json")
                if tail:
                    try:
                        footer = json.loads(tail)
                    except json.JSONDecodeError:
                        time.sleep(.5)
                        continue
                    h = read(folder + "header.json")
                    if not h and footer["end_reason"] != "completed":
                        entry = {"frames": footer["frames_processed"], "end_reason": footer["end_reason"],
                                 "device_stop": True, "device_fallback": None, "error": footer.get("error")}
                    else:
                        header = json.loads(h)
                        if header["app"]["version"] != version[1]:
                            raise ValueError("session was written by a different APK version")
                        records = [json.loads(line) for line in (read(folder + "frames.jsonl") or "").splitlines()]
                        entry = device_rows(header, footer, records, pts, end, name, video.stat().st_size, model_sha)
                    if entry.get("nms") is None:
                        t = side["thresholds"]
                        entry["nms"] = {"mode": "aware", "score": t["score"], "iou": t["iou"], "max_det": t["max_det"]}
                    break
            time.sleep(.5)
        if entry is None:
            entry = {"frames": None, "end_reason": "start_blocked_or_timeout", "device_stop": None,
                     "device_fallback": None, "thermal": call("shell", "dumpsys", "thermalservice").stdout.splitlines()[:10],
                     "battery": call("shell", "dumpsys", "battery").stdout.strip()}
        result.append(dict(entry, apk_sha256=apk_sha, device_model=device))
        # A device that stopped or timed out must cool or finish before a second install.
        if entry["end_reason"] != "completed":
            break
    return result


def policy(value):
    try:
        score, iou, mode, persistence = value.split(",")
        score, iou = int(score), float(iou)
        if not (0 < score <= 100 and 0 < iou <= 1 and mode in ("aware", "agnostic") and persistence in ("plain", "2of3")):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("expected percent,iou,aware|agnostic,plain|2of3") from None
    return score, iou, mode, persistence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models", type=Path, nargs=2, help="two model files for host comparison")
    mode.add_argument("--apks", type=Path, nargs=2, help="install baseline then candidate on the rehearsal phone")
    parser.add_argument("--serial", help="adb serial of the connected phone used for both APKs")
    parser.add_argument("--baseline", type=policy, default="25,0.70,aware,plain", help="host policy")
    parser.add_argument("--candidate", type=policy, default="25,0.70,aware,2of3", help="host policy")
    parser.add_argument("--out", type=Path, help="new JSON file; no video frames are written")
    args = parser.parse_args()
    video = args.video.resolve(strict=True)
    if not video.is_relative_to(OWN_ROOT.resolve()) or video.suffix.lower() != ".mp4":
        parser.error("use an own-capture MP4 below ~/nova508_data/own_capture/")
    if args.out and args.out.exists():
        parser.error("output already exists")
    pts, end = timeline(video)
    sha = digest(video)
    if args.apks:
        results = phone(video, pts, end, args, sha)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        results = host(video, pts, end, args)
    result = {"video_sha256": sha, "pts_us": pts, "clip_end_us": end,
              "track_rule": "same class, greedy IoU >=0.50 in consecutive frames; terminal tracks censored",
              "baseline": results[0], "candidate": results[1] if len(results) > 1 else {"end_reason": "not_run"}}
    if args.out:
        with args.out.open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    if not args.out:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    for key in ("frames", "boxes_per_frame", "one_frame_tracks", "two_frame_tracks", "empty_intervals_us",
                "end_reason", "device_fallback"):
        print(f"{key}\t{result['baseline'].get(key)}\t{result['candidate'].get(key)}", file=sys.stderr)
    return int(any(result[k].get("end_reason") != "completed" for k in ("baseline", "candidate")))


if __name__ == "__main__":
    sys.exit(main())

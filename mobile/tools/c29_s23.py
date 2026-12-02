"""Inventory team phone sessions and process explicitly selected DCIM files through the phone app."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from datetime import datetime
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

PACKAGE = "org.nova508.ondevice.demo"
PHONE_MODEL = "SM-S911N"
APPROVED_PHONE_MODELS = (PHONE_MODEL, "SM-S906N")
FILES = f"/sdcard/Android/data/{PACKAGE}/files"
SESSIONS = f"{FILES}/sessions"
DETECTOR = "0c5fe5694e04d6309d00e7f9293c741dc78f4ac85b67a41ba290c116b8151f1f"
SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
EXTRA = "org.nova508.demo.extra."


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Phone:
    def __init__(self, serial: str, expected_model: str = PHONE_MODEL):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", serial) or serial.startswith("emulator-"):
            raise ValueError("Use the team phone's USB serial")
        if expected_model not in APPROVED_PHONE_MODELS:
            raise ValueError("Unsupported team phone model")
        sdk = Path(os.environ.get("ANDROID_HOME", "/opt/homebrew/share/android-commandlinetools"))
        self.prefix = [sdk / "platform-tools/adb", "-s", serial]
        self.model = self.shell("getprop ro.product.model").strip()
        if self.model != expected_model or self.shell("am get-current-user").strip() != "0":
            raise ValueError(f"Expected team phone {expected_model} on Android user 0")

    def adb(self, *args, timeout: int = 30) -> str:
        return subprocess.check_output([*self.prefix, *args], timeout=timeout, text=True)

    def shell(self, command: str) -> str:
        return self.adb("shell", command).replace("\r\n", "\n")

    def exists(self, path: str) -> bool:
        return self.shell(f"if test -e {shlex.quote(path)}; then echo yes; fi").strip() == "yes"

    def json(self, path: str) -> dict:
        return json.loads(self.shell("cat " + shlex.quote(path)))

    def sha(self, path: str) -> str:
        return self.shell("sha256sum " + shlex.quote(path)).split()[0]

    def sessions(self) -> set[str]:
        if not self.exists(SESSIONS):
            return set()
        return {name for name in self.shell(f"ls -1 {SESSIONS}").splitlines() if SESSION_ID.fullmatch(name)}


def inventory(phone: Phone, day: str) -> dict:
    seen = {}
    for sid in sorted(phone.sessions()):
        if not sid.startswith(day + "-"):
            continue
        location = f"{SESSIONS}/{sid}"
        header = phone.json(f"{location}/header.json")
        footer = phone.json(f"{location}/footer.json")
        if header["session_id"] != sid or footer["session_id"] != sid:
            raise ValueError("Mismatched session identity")
        contents = phone.shell(
            f'cd {location} && sha256sum header.json frames.jsonl footer.json && '
            'for f in frames/*.jpg; do if test -f "$f"; then sha256sum "$f" || exit 1; fi; done'
        )
        files = {name: sha for sha, name in (line.split(maxsplit=1) for line in contents.splitlines())}
        seen[sid] = {
            "kind": header["input"]["kind"],
            "capture_source": header["input"].get("capture_source"),
            "data_origin": header["config"].get("data_origin"),
            "events_queued": footer["events_queued"],
            "frames_processed": footer["frames_processed"],
            "jpeg_count": sum(name.startswith("frames/") for name in files),
            "files_sha256": files,
        }
    return seen


def photo_movie(photo: Path, output: Path) -> None:
    with TemporaryDirectory(dir=output.parent) as tmp:
        png = Path(tmp) / "oriented.png"
        with Image.open(photo) as image:
            if image.format != "JPEG":
                raise ValueError("Expected a JPEG source")
            ImageOps.exif_transpose(image).convert("RGB").save(png)
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-loop", "1", "-framerate", "4",
            "-i", png, "-t", "2", "-an", "-vf",
            "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output,
        ], check=True)


def original_metadata(source: Path) -> tuple[str | None, str | None]:
    def value(raw) -> str | None:
        return raw.strip() or None if isinstance(raw, str) else None

    if source.suffix.lower() in (".jpg", ".jpeg"):
        with Image.open(source) as photo:
            if photo.format != "JPEG":
                raise ValueError("Expected a JPEG source")
            exif = photo.getexif()
            return value(exif.get_ifd(34665).get(36867) or exif.get(36867)), value(exif.get(272))
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_format", "-show_streams", "-of", "json", source,
    ], timeout=30)
    result = json.loads(raw)
    if not result.get("streams") or "mp4" not in result["format"]["format_name"].split(","):
        raise ValueError("Expected an MP4 with a video stream")
    tags = {key.casefold(): val for node in [*result["streams"], result["format"]]
            for key, val in node.get("tags", {}).items()}
    model = next((val for key, val in tags.items() if key == "model" or key.endswith(".model")), None)
    captured = value(tags.get("creation_time"))
    if captured is not None:
        # ffprobe can merge the MP4 container and metadata-tag values with a semicolon.
        timestamps = [part.strip() for part in captured.split(";")]
        parsed = {datetime.fromisoformat(part) for part in timestamps}
        if len(parsed) != 1:
            raise ValueError("Conflicting MP4 creation_time tags")
        captured = timestamps[0]
    return captured, value(model)


def dcim_path(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if (not path.is_relative_to("/sdcard/DCIM") or ".." in path.parts
            or any(c in raw for c in ("\x00", "\n", "\r")) or path.suffix.lower() not in {".mp4", ".jpg", ".jpeg"}):
        raise ValueError("Specify an exact MP4 or JPEG below /sdcard/DCIM")
    return path


def finish_video(phone: Phone, original: set[str], filename: str, provenance: dict, timeout: int) -> dict:
    deadline = time.monotonic() + timeout
    sid = None
    while time.monotonic() < deadline:
        pending = phone.sessions() - original if sid is None else {sid}
        for candidate in sorted(pending):
            folder = f"{SESSIONS}/{candidate}"
            if not phone.exists(f"{folder}/header.json"):
                continue
            header = phone.json(f"{folder}/header.json")
            inp = header["input"]
            if (inp.get("kind"), inp.get("file")) != ("own_camera_video", filename):
                continue
            sid = candidate
            if (header["session_id"] != sid or inp.get("replay_source") != provenance or inp.get("capture_source") != "file_replay"
                    or header["config"].get("data_origin") != "own_capture" or header["config"].get("pacing") != "max"
                    or header["model"]["artifact_sha256"] != DETECTOR):
                raise ValueError("Unexpected replay provenance, model, or pacing")
            if phone.exists(f"{folder}/footer.json"):
                footer = phone.json(f"{folder}/footer.json")
                if (footer["session_id"] != sid or footer["end_reason"] != "completed"
                        or footer["frames_processed"] <= 0 or footer["frames_dropped_pacing"] != 0
                        or footer.get("events_rejected", 0)):
                    raise ValueError(f"Replay incomplete or events rejected: {sid}")
                return {"session_id": sid, "frames_processed": footer["frames_processed"], "events_queued": footer["events_queued"]}
        time.sleep(2)
    raise TimeoutError("Replay did not finish. Read the phone's live status before retrying.")


def import_video(phone: Phone, remote: PurePosixPath, out: Path, timeout: int) -> dict:
    out.mkdir(mode=0o700, exist_ok=False)
    original_hash = phone.sha(str(remote))
    original_bytes = int(phone.shell("stat -c %s " + shlex.quote(str(remote))))
    local = out / ("original" + remote.suffix.lower())
    phone.adb("pull", str(remote), local, timeout=timeout)
    if local.stat().st_size != original_bytes or original_bytes <= 0 or digest(local) != original_hash:
        raise ValueError("DCIM bytes changed during the copy")
    is_video = remote.suffix.lower() == ".mp4"
    media = "phone_dcim_mp4" if is_video else "phone_dcim_jpeg"
    captured_at, device_model = original_metadata(local)
    clip = local if is_video else out / "oriented.mp4"
    if not is_video:
        photo_movie(local, clip)
    clip_sha = digest(clip)
    provenance = {
        "media": media,
        "original_path": str(remote),
        "original_sha256": original_hash,
        "original_bytes": original_bytes,
        "captured_at": captured_at,
        "device_model": device_model,
        "replayed_sha256": clip_sha,
        "transform": "none" if is_video else "exif_rotate+fit_long1280_even+2s_4fps_h264",
    }
    filename = f"{media}-{clip_sha[:24]}.mp4"
    dest = f"{FILES}/own-camera/{filename}"
    phone.shell(f"mkdir -p {FILES}/own-camera")
    if not phone.exists(dest):
        phone.adb("push", clip, dest, timeout=timeout)
    if phone.sha(dest) != clip_sha:
        raise ValueError("Phone replay file has the wrong SHA-256")
    prior = phone.sessions()
    metadata = shlex.quote(json.dumps(provenance, ensure_ascii=False, separators=(",", ":")))
    phone.shell(f"am start -W -f 0x04000000 -n {PACKAGE}/org.nova508.ondevice.demo.DemoActivity "
                f"--es {EXTRA}OWN_CAMERA_VIDEO {filename} --es {EXTRA}OWN_CAMERA_PROVENANCE {metadata}")
    if device_model is None and not is_video:
        raise ValueError("사진 EXIF 기기 모델이 누락됐습니다")
    if device_model is not None and device_model != phone.model:
        raise ValueError("원본과 재분석 세션의 기기 모델이 다릅니다")
    receipt = finish_video(phone, prior, filename, provenance, timeout)
    receipt["replay_source"] = provenance
    (out / "replay.json").write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--model", choices=APPROVED_PHONE_MODELS, default=PHONE_MODEL)
    actions = parser.add_subparsers(dest="action", required=True)
    saved = actions.add_parser("inventory")
    saved.add_argument("--day", required=True)
    video = actions.add_parser("import")
    video.add_argument("--dcim", required=True)
    video.add_argument("--out", required=True, type=Path)
    video.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "inventory":
        if not re.fullmatch(r"[0-9]{8}", args.day):
            parser.error("--day must be YYYYMMDD")
        result = inventory(Phone(args.serial, args.model), args.day)
    else:
        out = args.out.resolve()
        allowed = (Path.home() / "nova508_data/own_capture").resolve()
        if not out.is_relative_to(allowed) or out == allowed or args.timeout <= 0:
            parser.error("Use a new directory below ~/nova508_data/own_capture")
        result = import_video(Phone(args.serial, args.model), dcim_path(args.dcim), out, args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

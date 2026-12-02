"""Observe a handheld demo session through its files and tap the preflight button position."""
import json
import re
import subprocess
import time

SID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
# Device-read sentinel for a missing file in a readable session directory.
MISSING = "C25_FILE_MISSING"
PENDING = object()


class CameraError(ValueError):
    pass


class ProtectiveStop(CameraError):
    pass


def marker(device, root):
    value = device.run("shell", "cat", root + "/last_session.txt").strip()
    if not SID.fullmatch(value):
        raise CameraError("촬영 세션 ID를 읽을 수 없습니다.")
    return value


def same_session(device, root, sid):
    if not SID.fullmatch(sid) or marker(device, root) != sid:
        raise CameraError("촬영 세션이 바뀌었습니다.")


def document(device, folder, name):
    # The parent is a fixed device path plus a validated session ID. The sentinel
    # differentiates absence in a readable directory from a failed USB read.
    path = f"{folder}/{name}.json"
    raw = device.run("shell", f"if [ -f {path} ]; then cat {path}; "
                     f"elif [ -r {folder} ] && [ -x {folder} ]; then echo {MISSING}; else exit 1; fi").strip()
    if raw == MISSING:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return PENDING  # writeText creates the file before all bytes become visible.
    if not isinstance(parsed, dict):
        raise CameraError("세션 파일 형식을 확인하세요.")
    return parsed


def handheld(header, sid):
    source, config = header.get("input", {}), header.get("config", {})
    if (not isinstance(source, dict) or not isinstance(config, dict)
            or header.get("session_id") != sid or source.get("kind") != "camera"
            or source.get("capture_source") != "phone_camera_handheld"
            or config.get("capture") != "handheld" or config.get("data_origin") != "own_capture"):
        raise CameraError("이번 직접 손촬영의 세션과 카메라 입력을 확인하세요.")


def lines(device, folder):
    path = folder + "/frames.jsonl"
    fields = device.run("shell", "wc", "-l", path).split()
    if len(fields) != 2 or not fields[0].isascii() or not fields[0].isdigit() or fields[1] != path:
        raise CameraError("촬영 프레임 줄 수를 읽을 수 없습니다.")
    return int(fields[0])


def tap(device, point):
    # Any outcome after dispatch is uncertain until confirmed by app files.
    try:
        device.run("shell", "input", "tap", str(point[0]), str(point[1]))
    except (ValueError, TimeoutError, subprocess.TimeoutExpired):
        pass


def bind_new(device, root, old, pin, *, tries):
    for _ in range(tries):
        try:
            candidate = marker(device, root)
        except ValueError:
            candidate = None
        if candidate is not None and candidate != old:
            with pin.open("x", encoding="ascii") as f:
                f.write(candidate + "\n")
            return candidate
        time.sleep(1)
    raise CameraError("시작 탭 이후 새 세션 ID를 확인할 수 없습니다.")


def start(device, root, old, point, pin):
    device.guard()
    if old:
        same_session(device, root, old)
    else:
        device.run("shell", "test", "!", "-e", root + "/last_session.txt")
    # A trap may interrupt the operator between dispatching input and seeing a new marker.
    pin.with_suffix(".requested").touch(exist_ok=False)
    tap(device, point)
    sid = bind_new(device, root, old, pin, tries=15)
    previous = None
    for _ in range(20):
        time.sleep(1)
        same_session(device, root, sid)
        folder = root + "/" + sid
        if document(device, folder, "footer") is not None:
            raise CameraError("시작 확인 중 촬영이 이미 끝났습니다.")
        header = document(device, folder, "header")
        if header is None or header is PENDING:
            continue
        handheld(header, sid)
        count = lines(device, folder)
        if previous is not None and count > previous:
            same_session(device, root, sid)
            if document(device, folder, "footer") is None:
                return sid
            raise CameraError("프레임 확인 중 촬영이 끝났습니다.")
        previous = count
    raise CameraError("새 손촬영의 처리 프레임 증가를 확인할 수 없습니다.")


def finished(device, root, sid):
    same_session(device, root, sid)
    footer = document(device, root + "/" + sid, "footer")
    same_session(device, root, sid)
    if footer is None or footer is PENDING:
        return footer
    if footer.get("session_id") != sid:
        raise CameraError("촬영 footer의 세션 ID가 다릅니다.")
    if footer.get("end_reason") == "safety_stop":
        raise ProtectiveStop("보호 정지로 끝난 촬영입니다.")
    if footer.get("end_reason") != "user_stop":
        raise CameraError("촬영 footer의 종료 사유가 user_stop과 다릅니다.")
    return True


def stop(device, root, sid, point, *, observe_only=False):
    same_session(device, root, sid)
    folder = root + "/" + sid
    header = document(device, folder, "header")
    if header is None or header is PENDING:
        raise CameraError("카메라 헤더를 확인할 수 없습니다.")
    handheld(header, sid)
    taps = advances = 0
    previous = None
    for poll in range(13):
        if poll:
            time.sleep(1)
        state = finished(device, root, sid)
        if state is True:
            return
        if state is PENDING or observe_only:
            continue
        count = lines(device, folder)
        if previous is not None and count > previous:
            advances += 1
        previous = count
        # A final buffer flush can increase the count once while the footer is delayed.
        # Require two distinct post-tap increases at least a second apart before retry.
        if taps >= 3 or (taps and advances < 2):
            continue
        device.guard()
        state = finished(device, root, sid)
        if state is True:
            return
        if state is None:
            tap(device, point)
            taps += 1
            advances = 0
    raise CameraError("이번 촬영의 정상 정지 footer를 확인할 수 없습니다.")

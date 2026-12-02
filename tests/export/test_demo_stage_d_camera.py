"""Host-only tests for camera control. Only session-file reads and cached-coordinate taps exist."""
import json
import re

import pytest

from mobile.tools import demo_stage_d_camera as camera

OLD = "20261130-130000-11111111"
SID = "20261130-130200-22222222"
OTHER = "20261130-130400-33333333"
ROOT = "/sessions"
POINT = (110, 390)


class Device:
    def __init__(self, monkeypatch):
        self.time = 0
        self.sid = SID
        self.header = {"session_id": SID, "config": {"capture": "handheld", "data_origin": "own_capture"},
                       "input": {"kind": "camera", "capture_source": "phone_camera_handheld"}}
        self.footer = None
        self.count = 7
        self.taps = []
        self.commands = []
        self.tick = lambda: None
        self.on_tap = lambda: None
        self.on_guard = lambda: None
        self.on_read_footer = lambda: None
        monkeypatch.setattr(camera.time, "sleep", self.sleep)

    def sleep(self, seconds):
        assert seconds == 1
        self.time += seconds
        self.tick()

    def guard(self):
        self.on_guard()

    def finish(self, reason="user_stop", sid=SID):
        self.footer = {"session_id": sid, "end_reason": reason}

    def run(self, *args):
        self.commands.append(args)
        assert args[0] == "shell"
        if args[1:] == ("cat", ROOT + "/last_session.txt"):
            if self.sid is None:
                raise ValueError("missing")
            return self.sid
        if args[1:] == ("test", "!", "-e", ROOT + "/last_session.txt"):
            assert self.sid is None
            return ""
        if args[1:] == ("wc", "-l", ROOT + "/" + SID + "/frames.jsonl"):
            return f"  {self.count} {args[-1]}\r\n"
        if args[1:] == ("input", "tap", *map(str, POINT)):
            self.taps.append(self.time)
            self.on_tap()
            return ""
        if len(args) == 2:
            m = re.fullmatch(r"if \[ -f (.+)/(header|footer)\.json \]; then cat (\S+); elif .*", args[1])
            if m and m[1] == ROOT + "/" + SID and m[3] == m[1] + "/" + m[2] + ".json":
                if m[2] == "footer":
                    self.on_read_footer()
                doc = getattr(self, m[2])
                if doc is None:
                    return camera.MISSING
                return doc if isinstance(doc, str) else json.dumps(doc)
        pytest.fail("Unexpected command (including any live UI dump): " + repr(args))


@pytest.mark.parametrize("old", [OLD, None])
def test_start_one_tap_binds_new_session_and_requires_growth(tmp_path, monkeypatch, old):
    d = Device(monkeypatch)
    d.sid = old
    def tick():
        if d.time == 3:
            d.sid = SID
        if d.time == 5:
            d.count += 1
    d.tick = tick
    pin = tmp_path / "pin"
    assert camera.start(d, ROOT, old or "", POINT, pin) == SID
    assert d.time == 5 and d.taps == [0] and pin.read_text().strip() == SID


def test_start_uncertain_ack_does_not_replay(tmp_path, monkeypatch):
    d = Device(monkeypatch)
    d.sid = OLD
    def tap():
        d.sid = SID
        raise ValueError("USB reply lost")
    d.on_tap = tap
    d.tick = lambda: setattr(d, "count", d.count + 1)
    assert camera.start(d, ROOT, OLD, POINT, tmp_path / "pin") == SID and d.taps == [0]


@pytest.mark.parametrize("why", ["never_new", "stalled", "swapped", "safety_stop", "video", "drone", "foreign"])
def test_start_rejects_unconfirmed_camera(tmp_path, monkeypatch, why):
    d = Device(monkeypatch)
    d.sid = OLD
    def tick():
        if why != "never_new":
            d.sid = OTHER if why == "swapped" and d.time >= 2 else SID
        if why == "safety_stop":
            d.finish(why)
        if why in ("video", "drone", "foreign"):
            if why == "video":
                d.header["input"]["kind"] = "video"
            elif why == "drone":
                d.header["input"]["capture_source"] = "phone_camera_airborne"
            else:
                d.header["config"]["data_origin"] = "foreign"
    d.tick = tick
    with pytest.raises(camera.CameraError):
        camera.start(d, ROOT, OLD, POINT, tmp_path / "pin")
    assert d.taps == [0]
    if why == "swapped":
        assert (tmp_path / "pin").read_text().strip() == SID


def test_delayed_footer_final_buffer_flush_does_not_tap_twice(monkeypatch):
    d = Device(monkeypatch)
    def tick():
        if d.time == 1:
            d.count += 40
        if d.time == 4:
            d.footer = '{"session_id":'
        if d.time == 5:
            d.finish()
    d.tick = tick
    camera.stop(d, ROOT, SID, POINT)
    assert d.taps == [0] and d.time == 5


@pytest.mark.parametrize("accepted", [1, 2, 3, None])
def test_only_live_frame_growth_justifies_up_to_three_taps(monkeypatch, accepted):
    d = Device(monkeypatch)
    d.tick = lambda: setattr(d, "count", d.count + 1)
    def tap():
        if len(d.taps) == accepted:
            d.finish()
    d.on_tap = tap
    if accepted:
        camera.stop(d, ROOT, SID, POINT)
        assert d.taps == [0, 2, 4][:accepted]
    else:
        with pytest.raises(camera.CameraError):
            camera.stop(d, ROOT, SID, POINT)
        assert d.taps == [0, 2, 4]


@pytest.mark.parametrize("phase", ["before", "during_guard", "during_footer_read"])
def test_session_replacement_never_taps_other_camera(monkeypatch, phase):
    d = Device(monkeypatch)
    if phase == "before":
        d.sid = OTHER
    elif phase == "during_guard":
        d.on_guard = lambda: setattr(d, "sid", OTHER)
    else:
        d.on_read_footer = lambda: setattr(d, "sid", OTHER)
    with pytest.raises(camera.CameraError, match="바뀌"):
        camera.stop(d, ROOT, SID, POINT)
    assert not d.taps


@pytest.mark.parametrize("sid,reason", [(SID, "user_stop"), (SID, "safety_stop"), (SID, "error"), (OLD, "user_stop")])
def test_existing_footer_never_tapped(monkeypatch, sid, reason):
    d = Device(monkeypatch)
    d.finish(reason, sid)
    if sid == SID and reason == "user_stop":
        camera.stop(d, ROOT, SID, POINT)
    else:
        with pytest.raises(camera.CameraError):
            camera.stop(d, ROOT, SID, POINT)
    assert not d.taps


def test_footer_arrives_inside_pre_tap_guard(monkeypatch):
    d = Device(monkeypatch)
    d.on_guard = d.finish
    camera.stop(d, ROOT, SID, POINT)
    assert not d.taps


def test_unreadable_footer_cannot_trigger_input(monkeypatch):
    d = Device(monkeypatch)
    d.footer = "{"
    with pytest.raises(camera.CameraError):
        camera.stop(d, ROOT, SID, POINT)
    assert not d.taps


def test_cleanup_after_stop_attempt_only_observes(monkeypatch):
    d = Device(monkeypatch)
    def tick():
        d.count += 1
        if d.time == 4:
            d.finish()
    d.tick = tick
    camera.stop(d, ROOT, SID, POINT, observe_only=True)
    assert not d.taps and d.time == 4


def test_safety_stop_after_first_tap_rejects_before_choose(monkeypatch):
    d = Device(monkeypatch)
    d.on_tap = lambda: d.finish("safety_stop")
    with pytest.raises(camera.CameraError, match="보호 정지"):
        camera.stop(d, ROOT, SID, POINT)
    assert d.taps == [0]


def test_recovery_waits_for_issued_start_and_cannot_replace_pinned_id(tmp_path, monkeypatch):
    d = Device(monkeypatch)
    d.sid = OLD
    def tick():
        if d.time == 2:
            d.sid = SID
    d.tick = tick
    pin = tmp_path / "camera.sid"
    assert camera.bind_new(d, ROOT, OLD, pin, tries=5) == SID
    d.sid = OTHER
    with pytest.raises(FileExistsError):
        camera.bind_new(d, ROOT, OLD, pin, tries=1)
    assert pin.read_text().strip() == SID and not d.taps


def test_marker_changed_between_preflight_and_start_no_input(tmp_path, monkeypatch):
    d = Device(monkeypatch)
    with pytest.raises(camera.CameraError, match="바뀌"):
        camera.start(d, ROOT, OLD, POINT, tmp_path / "camera.sid")
    assert not d.taps and not list(tmp_path.iterdir())


def test_protective_footer_of_another_session_does_not_confirm_shutdown(monkeypatch):
    d = Device(monkeypatch)
    d.finish("safety_stop", OTHER)
    with pytest.raises(camera.CameraError, match="세션 ID") as error:
        camera.stop(d, ROOT, SID, POINT, observe_only=True)
    assert not isinstance(error.value, camera.ProtectiveStop) and not d.taps

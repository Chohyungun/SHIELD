import copy
import json
from types import SimpleNamespace

import pytest

from mobile.tools import rehearse_video as replay


def box(x=0, cls=0):
    return [x, 0, 3, 3, .75, cls]


def test_stability_and_empty_intervals_include_terminal_time_not_unobserved_tail():
    frames = [[box()], [box(1)], [], [box()], [], [], [box(10)]]
    pts = [0, 20, 50, 75, 110, 140, 150]
    f = replay.Preview("2of3")
    rows = [(t, (16, 16), f.frame(bs, (16, 16))) for t, bs in zip(pts, frames, strict=True)]
    stats = replay.summarize(rows, pts, 177)
    assert stats["counts"] == [0, 1, 0, 1, 0, 0, 0]
    assert stats["one_frame_tracks"] == 2 and stats["two_frame_tracks"] == 0
    assert stats["empty_intervals_us"] == [[0, 20], [50, 75], [110, 177]]
    assert replay.summarize(rows[:1], pts, 177)["empty_intervals_us"] == [[0, 20]]
    plain = replay.summarize([(t, (16, 16), b) for t, b in zip(pts, frames, strict=True)], pts, 177)
    assert (plain["one_frame_tracks"], plain["two_frame_tracks"], plain["right_censored_tracks"]) == (1, 1, 1)


def test_matching_competition_boundary_class_and_coordinate_reset():
    f = replay.Preview("2of3")
    assert not f.frame([box()], (10, 10))
    assert f.frame([box(1), box(), box(cls=1)], (10, 10)) == [box(1)]
    assert not f.frame([box(1)], (11, 10))
    assert not f.frame([box(2.001)], (11, 10))


def session():
    h = {"input": {"kind": "own_rehearsal_video", "file": "test.mp4", "bytes": 10, "display_threshold_percent": 25,
                        "display_persistence": {"n": 2, "m": 3, "same_class": True, "iou": .5}},
             "config": {"data_origin": "own_capture", "pacing": "max"}, "session_id": "s", "model": {"artifact_sha256": "m"},
             "app": {"version": "candidate"}, "runtime": {"fallback_reason": "GPU init failed", "accelerator_create_ok": "cpu"}}
    foot = {"session_id": "s", "frames_processed": 1, "frames_dropped_pacing": 0, "end_reason": "safety_stop"}
    row = {"i": 0, "pts_us": 0, "n_det": 1, "dets": [box()], "src": {"w": 100, "h": 100}}
    return h, foot, row


def test_safety_stop_cpu_fallback_and_unseen_frames():
    h, foot, row = session()
    v = replay.device_rows(h, foot, [row], [0, 50], 100, "test.mp4", 10, "m")
    assert v["counts"] == [0] and v["empty_intervals_us"] == [[0, 50]]
    assert v["device_stop"] and v["device_fallback"] == "GPU init failed"


@pytest.mark.parametrize("bad", ["origin", "size", "model", "sid", "dropped", "truncated", "pts", "completed"])
def test_reject_incomparable_sessions(bad):
    h, foot, row = session()
    if bad == "origin":
        h["config"]["data_origin"] = "aihub_71447"
    elif bad == "size":
        h["input"]["bytes"] = 12
    elif bad == "model":
        h["model"]["artifact_sha256"] = "another"
    elif bad == "sid":
        foot["session_id"] = "other"
    elif bad == "dropped":
        foot["frames_dropped_pacing"] = 1
    elif bad == "truncated":
        row["n_det"] = 2
    elif bad == "pts":
        row["pts_us"] = 999
    else:
        foot["end_reason"] = "completed"
    with pytest.raises(ValueError):
        replay.device_rows(h, foot, [row], [0, 50], 100, "test.mp4", 10, "m")


def test_two_apks_run_same_private_clip_without_overwriting_it(tmp_path, monkeypatch):
    import hashlib
    from zipfile import ZipFile

    video = tmp_path / "test.mp4"
    video.write_bytes(b"own stream")
    sha = replay.digest(video)
    src = "rehearsal-" + sha + ".mp4"
    model = hashlib.sha256(b"weights").hexdigest()
    apks = [tmp_path / "first.apk", tmp_path / "second.apk"]
    for i, apk in enumerate(apks):
        with ZipFile(apk, "w") as z:
            z.comment = str(i).encode()
            z.writestr(replay.MODEL_DIR + "model.json", json.dumps({"artifact_sha256": model, "artifact_file": "x.tflite",
                        "thresholds": {"score": .25, "iou": .7, "max_det": 300}}))
            z.writestr(replay.MODEL_DIR + "x.tflite", b"weights")
    state = {"idx": -1, "launched": 0, "file": False}
    cmds = []

    def run(argv, **kw):
        cmd = list(map(str, argv[2:]))
        cmds.append(cmd)
        out, code = "", 0
        if cmd == ["get-state"]:
            out = "device"
        elif cmd[:2] == ["shell", "getprop"]:
            out = "SM-S911N" if cmd[-1] == "ro.product.model" else "0"
        elif cmd[:1] == ["install"]:
            state["idx"] += 1
        elif cmd[:3] == ["shell", "pm", "path"]:
            out = "package:/data/app/mock/base.apk"
        elif cmd[:2] == ["shell", "sha256sum"]:
            out = sha if cmd[-1].endswith(".mp4") else replay.digest(apks[state["idx"]])
        elif cmd[:2] == ["shell", "test"]:
            code = int(not state["file"])
        elif cmd[:1] == ["push"]:
            state["file"] = True
        elif cmd[:3] == ["shell", "am", "start"] and "--es" in cmd:
            state["launched"] += 1
            out = "Status: ok"
        elif cmd[:2] == ["shell", "cat"]:
            sid = f"20261130-000000-0000000{state['launched']}"
            h, foot, row = copy.deepcopy(session())
            h.update(session_id=sid)
            h["app"]["version"] = "test-live-plain"
            h["model"]["artifact_sha256"] = model
            h["input"].update(file=src, bytes=video.stat().st_size)
            foot.update(session_id=sid, end_reason="completed")
            out = (sid if cmd[-1].endswith("last_session.txt") else
                   json.dumps(foot if "footer.json" in cmd[-1] else h if "header.json" in cmd[-1] else row))
        return SimpleNamespace(stdout=out, stderr="", returncode=code, check_returncode=lambda: None)
    monkeypatch.setattr(replay.subprocess, "run", run)
    monkeypatch.setattr(replay.subprocess, "check_output", lambda *a, **kw: "package: name='org.nova508.ondevice.demo' versionName='test-live-plain'")
    res = replay.phone(video, [0], 50, SimpleNamespace(apks=apks, serial=None), sha)
    assert len(res) == 2 and res[0]["session"] != res[1]["session"]
    assert sum(cmd[:1] == ["push"] for cmd in cmds) == 1

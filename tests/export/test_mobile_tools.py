"""호스트 측정의 로그 스키마, 요약기, 합성 입력과 가짜 adb 세션을 시험한다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mobile.tools import phone_candidates, phone_gate, phone_session, summarize, synth_media

# 합성 세션 로그 fixture

def _write_session(d: Path, *, n_warm=5, n_meas=40, energy_mode="vi_integral", unit="uA", sign=-1,
                   plugged_in_measure=False, current=-500_000, idle_current=-200_000, voltage=4000,
                   pct_drop=False, end_reason="completed") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    header = {
        "schema": "nova508.c.session_header.v0", "session_id": "s1", "created_wall": "2026-10-24T13:00:00+09:00",
        "config": {"mode": "measure", "input": "file_video", "accel": "cpu"},
        "app": {"version": "0.1.0", "git_commit": "abc", "build_type": "release", "debuggable": False},
        "device": {"manufacturer": "x", "model": "y", "sdk_int": 35, "is_emulator": True},
        "model": {"model_id": "m-fp32", "model_version": "0.0.0-synth", "artifact_sha256": "a" * 64,
                  "class_map_version": "synth-cmap-0", "file": "m_fp32.tflite", "bytes": 10,
                  "precision": "fp32", "contract_version": "nova508.model_io/v0", "input_hw": [288, 640],
                  "output_kind": "raw"},
        "runtime": {"runtime": "litert", "accelerator_requested": "cpu", "accelerator_create_ok": "cpu"},
        "input": {"kind": "file_video", "capture_source": "file_replay"},
        "conditions": {"airplane_mode": True, "plugged_start": False},
        "battery_probe": {"energy_mode": energy_mode, "unit_guess": unit, "discharge_sign": sign},
    }
    (d / "header.json").write_text(json.dumps(header))
    rng = np.random.default_rng(0)
    t = 1_000_000_000
    lines = []
    for i in range(n_warm + n_meas):
        model = 20.0 + i if i < n_warm else float(10 + (i % 10))
        ms = {"recv": 0.5, "decode": 2.0, "pre": 3.0, "quality": 0.4, "model": model, "post": 1.0,
              "display": 4.0, "e2e": 0.5 + 2 + 3 + 0.4 + model + 1 + 4}
        lines.append({"i": i, "t_ns": t, "pts_us": i * 100_000, "warmup": i < n_warm, "n_det": int(rng.integers(0, 3)),
                      "dropped_before": 1 if i == 20 else 0, "ms": ms, "e2e_to": "display",
                      "quality": {"lap_var": 100.0, "mean": 120.0, "dark": 0.0, "sat": 0.0}, "hold": []})
        t += 100_000_000  # 10 fps
    (d / "frames.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    res = []
    t_meas0 = 1_000_000_000 + n_warm * 100_000_000
    t_end = 1_000_000_000 + (n_warm + n_meas) * 100_000_000
    # 200 ms 간격으로 표본을 만든다. idle은 첫 1초다.
    for k, tt in enumerate(range(0, t_end + 1, 200_000_000)):
        phase = "idle" if tt < 1_000_000_000 else ("warmup" if tt < t_meas0 else "measure")
        cur = idle_current if phase == "idle" else current
        rec = {"t_ns": tt, "phase": phase, "current_raw": cur, "voltage_mv": voltage, "plugged":
               plugged_in_measure and phase == "measure", "battery_temp_c": 30.0 + k * 0.01,
               "thermal_status": 0, "battery_pct": (90 - k) if pct_drop else 90,
               "charge_counter_uah": 3_000_000 - k}
        if k % 5 == 0:
            rec.update(pss_kb=150_000 + k, rss_kb=200_000, native_heap_kb=50_000)
        res.append(rec)
    (d / "resources.jsonl").write_text("\n".join(json.dumps(x) for x in res) + "\n")
    footer = {"session_id": "s1", "end_reason": end_reason, "frames_processed": n_warm + n_meas,
              "frames_dropped_pacing": 0, "frames_dropped_camera": 1, "events_queued": 3,
              "measured_frames": n_meas, "end_wall": "2026-10-24T13:01:00+09:00",
              "cold_start": {"sidecar_verify_ms": 1.0, "create_ms": 50.0, "first_infer_ms": 30.0}}
    (d / "footer.json").write_text(json.dumps(footer))
    return d


def test_schema_accepts_valid_and_rejects_broken(tmp_path):
    d = _write_session(tmp_path / "s")
    summarize.validate(summarize.load_session(d))
    bad = json.loads((d / "header.json").read_text())
    del bad["model"]["artifact_sha256"]
    (d / "header.json").write_text(json.dumps(bad))
    with pytest.raises(summarize.SchemaError):
        summarize.validate(summarize.load_session(d))


def test_candidate_gate_checks_gpu_temperature_and_three_session_medians(tmp_path):
    paths = []
    for index, offset in enumerate((80, 110, 130)):
        path = _write_session(tmp_path / str(index), n_meas=100)
        paths.append(path)
        header_path, footer_path = path / "header.json", path / "footer.json"
        header, footer = json.loads(header_path.read_text()), json.loads(footer_path.read_text())
        header["session_id"] = footer["session_id"] = f"session-{index}"
        header["device"].update(model="SM-S906N", is_emulator=False)
        header["model"].update(input_hw=[960, 960], precision="fp16")
        header["conditions"]["thermal_status_start"] = 0
        header["runtime"].update(accelerator_requested="gpu", accelerator_create_ok="gpu", fallback_reason=None)
        header_path.write_text(json.dumps(header))
        footer_path.write_text(json.dumps(footer))
        frames_path = path / "frames.jsonl"
        frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
        for frame in frames:
            if not frame["warmup"]:
                frame["ms"]["model"] += offset
        frames_path.write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
        (path / "logcat_filtered.txt").write_text(
            "Replacing 10 out of 10 node(s) with delegate (GPU) node, yielding 1 partitions\n"
        )
    result = phone_candidates.score("11s-960", "a" * 64, paths, 1)
    assert result["session_p50_median_ms"] == 124.5
    assert result["pass"]
    assert not phone_candidates.score("11s-960", "a" * 64, paths, 2)["pass"]
    header["conditions"]["thermal_status_start"] = 1
    header_path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="thermal status 0"):
        phone_candidates.score("11s-960", "a" * 64, paths, 1)


@pytest.mark.parametrize("include_640", [None, False, True])
def test_phone_gate_uses_three_measured_sessions_per_approved_candidate(tmp_path, include_640):
    names = ["11s-960", "11m-960", "11m-1280"]
    if include_640:
        names.insert(0, "11s-640")
    runs = []
    for index, name in enumerate(names, start=1):
        size = int(name.split("-")[1])
        sha = str(index) * 64
        group = [name, sha]
        for run in range(3):
            session = _write_session(tmp_path / f"{name}-{run}", n_meas=100)
            head = json.loads((session / "header.json").read_bytes())
            foot = json.loads((session / "footer.json").read_bytes())
            head["session_id"] = foot["session_id"] = session.name
            head["device"].update(model="SM-S906N", is_emulator=False)
            head["model"].update(input_hw=[size, size], precision="fp16", artifact_sha256=sha)
            head["runtime"].update(accelerator_requested="gpu", accelerator_create_ok="gpu")
            head["conditions"]["thermal_status_start"] = 0
            (session / "header.json").write_text(json.dumps(head))
            (session / "footer.json").write_text(json.dumps(foot))
            (session / "logcat_filtered.txt").write_text(LOGCAT_GPU)
            group.append(str(session))
        runs.append(group)
    output = tmp_path / "phone_gate_20261130.json"
    args = [arg for group in reversed(runs) for arg in ("--run", *group)]
    if include_640 is not None:
        approval = tmp_path / "approval.json"
        approval.write_text(json.dumps({"include_11s_640": include_640}))
        args.extend(["--approval", str(approval)])
    phone_gate.main(["--output", str(output), "--reference-image-size", "1080", "1920", *args])
    doc = json.loads(output.read_bytes())
    assert doc["schema"] == "nova508.e02v2.phone-gate/v1"
    assert doc["reference_image_size"] == [1080, 1920]
    assert list(doc["candidates"]) == (names if include_640 else sorted(names))
    if not include_640:
        # Frozen output from the original nine-session producer and this deterministic fixture.
        assert hashlib.sha256(output.read_bytes()).hexdigest() == (
            "b3ce1afa5d12161859812550369e978653fc92fb6865e7497be5408246c02416"
        )
    for name, row in doc["candidates"].items():
        assert row["tile_count"] == {"11s-640": 8, "11s-960": 6, "11m-960": 6, "11m-1280": 2}[name]
        assert row["p50_ms"] == 14.5
        assert row["session_p50_ms"] == [14.5] * 3
    with pytest.raises(ValueError, match="each gate candidate"):
        phone_gate.gate(runs[:-1], 1080, 1920, include_11s_640=bool(include_640))
    with pytest.raises(ValueError, match="each gate candidate"):
        phone_gate.gate(runs, 1080, 1920, include_11s_640=not include_640)
    with pytest.raises(ValueError, match="each gate candidate"):
        phone_gate.gate(runs + [runs[0]], 1080, 1920, include_11s_640=bool(include_640))


@pytest.mark.parametrize("value", ["false", "true", None, 0, 1])
def test_phone_gate_requires_a_boolean_opt_in(value):
    with pytest.raises(ValueError, match="include_11s_640"):
        phone_gate.gate([], 1080, 1920, include_11s_640=value)


def test_stage_stats_exclude_warmup_and_use_numpy_linear(tmp_path):
    s = summarize.summarize(_write_session(tmp_path / "s"))
    model = s["stages_ms"]["model"]
    meas = [float(10 + (i % 10)) for i in range(5, 45)]
    assert model["n"] == 40
    assert model["p50"] == float(np.percentile(meas, 50))
    assert model["p95"] == float(np.percentile(meas, 95))
    assert s["frames"]["warmup"] == 5 and s["frames"]["measured"] == 40
    assert s["frames"]["dropped_camera"] == 1
    assert s["fps_measured"] == pytest.approx(10.0, rel=0.03)


def test_energy_vi_integral_with_idle_baseline(tmp_path):
    s = summarize.summarize(_write_session(tmp_path / "s"))
    e = s["energy"]
    # 측정 구간 전력 = 4.0 V × 0.5 A = 2.0 W, idle = 4.0 × 0.2 = 0.8 W → 증분 1.2 W
    assert e["mode"] == "vi_integral"
    assert e["power_measure_w_mean"] == pytest.approx(2.0)
    assert e["power_idle_w_mean"] == pytest.approx(0.8)
    assert e["j_per_frame"] == pytest.approx(1.2 * e["measure_s"] / 40, rel=1e-6)


def test_energy_refused_when_unsupported_or_plugged(tmp_path):
    s = summarize.summarize(_write_session(tmp_path / "a", energy_mode="unsupported"))
    assert s["energy"]["j_per_frame"] is None and "unsupported" in s["energy"]["reason"]
    s = summarize.summarize(_write_session(tmp_path / "b", plugged_in_measure=True))
    assert s["energy"]["j_per_frame"] is None and "plugged" in s["energy"]["reason"]


def test_energy_never_uses_battery_percent(tmp_path):
    # 배터리 % 만 변하고 전류 원값이 없으면 J/frame 을 내지 않는다.
    d = _write_session(tmp_path / "s", energy_mode="charge_counter_only", pct_drop=True)
    s = summarize.summarize(d)
    assert s["energy"]["j_per_frame"] is None
    assert "battery_pct" not in json.dumps(s["energy"])


def test_energy_mA_positive_vendor_sign(tmp_path):
    s = summarize.summarize(_write_session(tmp_path / "s", unit="mA", sign=1, current=500, idle_current=200))
    assert s["energy"]["power_measure_w_mean"] == pytest.approx(2.0)


def test_long_run_windows_and_first_last(tmp_path):
    s = summarize.summarize(_write_session(tmp_path / "s", n_meas=400), window_s=10.0, edge_s=12.0)
    assert len(s["windows"]) >= 4
    assert {"t0_s", "fps", "model_p50", "model_p95", "e2e_p95", "battery_temp_c", "thermal_status_max"} <= set(
        s["windows"][0])
    assert s["first_vs_last"]["fps_ratio"] == pytest.approx(1.0, rel=0.05)


def _with_headroom(d, nan_at=(0,)):
    # 200 ms 표본 50개마다 호출로 표시한다. 사잇값은 null/not_sampled이며 nan_at은 NaN을 낼 호출 인덱스다.
    res = [json.loads(x) for x in (d / "resources.jsonl").read_text().splitlines()]
    calls = 0
    for k, r in enumerate(res):
        if k % 50:
            r.update(headroom=None, headroom_sampled=False, headroom_state="not_sampled")
        else:
            nan = calls in nan_at
            r.update(headroom=None if nan else 0.30 + 0.01 * calls, headroom_sampled=True,
                     headroom_state="nan" if nan else "ok")
            calls += 1
    (d / "resources.jsonl").write_text("\n".join(json.dumps(x) for x in res) + "\n")
    return res


def test_headroom_summary_counts_states_and_uses_only_ok_values(tmp_path):
    d = _write_session(tmp_path / "s", n_meas=400)
    res = _with_headroom(d)
    s = summarize.summarize(d)
    h = s["thermal"]["headroom"]
    n_calls = (len(res) + 49) // 50
    assert h["calls"] == n_calls and h["states"]["nan"] == 1 and h["states"]["ok"] == n_calls - 1
    assert h["states"]["not_sampled"] == len(res) - n_calls
    assert h["ok_n"] == n_calls - 1 and h["ok_min"] == pytest.approx(0.31)  # NaN(첫 호출) 은 값으로 들어가지 않는다
    old = _write_session(tmp_path / "old")  # 상태 칸 없는 예전 로그: 값이 있어도 집계하지 않는다
    assert summarize.summarize(old)["thermal"]["headroom"] == {
        "states": {"unrecorded": len((old / "resources.jsonl").read_text().splitlines())},
        "calls": 0, "ok_n": 0, "ok_min": None, "ok_max": None, "ok_last": None}


@pytest.mark.parametrize("bad", [
    {"headroom": 0.4, "headroom_sampled": False, "headroom_state": "not_sampled"},  # 이전 값 복제
    {"headroom": 0.4, "headroom_sampled": True, "headroom_state": "nan"},
    {"headroom": None, "headroom_sampled": True, "headroom_state": "ok"},
    {"headroom": 0.4, "headroom_sampled": False, "headroom_state": "ok"},
    {"headroom": None, "headroom_sampled": False, "headroom_state": "unknown"},
    {"headroom": None, "headroom_state": "unsupported_api"},
])
def test_schema_rejects_inconsistent_headroom(tmp_path, bad):
    d = _write_session(tmp_path / "s")
    res = [json.loads(x) for x in (d / "resources.jsonl").read_text().splitlines()]
    res[3] = {k: v for k, v in res[3].items() if not k.startswith("headroom")} | bad
    (d / "resources.jsonl").write_text("\n".join(json.dumps(x) for x in res) + "\n")
    with pytest.raises(summarize.SchemaError):
        summarize.validate(summarize.load_session(d))


def test_summary_written_with_provenance(tmp_path):
    d = _write_session(tmp_path / "s")
    out = summarize.write_summary(d)
    doc = json.loads(out.read_text())
    assert set(doc["provenance"]["files"]) == {"header.json", "frames.jsonl", "resources.jsonl", "footer.json"}
    assert all(len(v) == 64 for v in doc["provenance"]["files"].values())
    assert doc["identity"] == ["m-fp32", "0.0.0-synth", "a" * 64, "synth-cmap-0"]
    assert doc["labels"]["emulator"] is True  # 에뮬레이터 수치는 논리 확인용 표시


# 합성 입력

def test_synth_images_deterministic(tmp_path):
    a = synth_media.write_images(tmp_path / "a", n=3, w=160, h=72, seed=1)
    b = synth_media.write_images(tmp_path / "b", n=3, w=160, h=72, seed=1)
    assert [x["sha256"] for x in a] == [x["sha256"] for x in b]
    assert len({x["sha256"] for x in a}) == 3


def test_synth_video_readback(tmp_path):
    info = synth_media.write_video(tmp_path / "v.mp4", n=12, w=160, h=72, fps=10, seed=1)
    import cv2

    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    frames = 0
    while cap.read()[0]:
        frames += 1
    assert frames == 12 and info["frames"] == 12 and info["fourcc"] in {"avc1", "mp4v"}


# adb 세션(외부 호출은 mock)

class FakeRunner:
    def __init__(self, outputs=None):
        self.calls, self.outputs = [], outputs or {}

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        out = next((v for k, v in self.outputs.items() if k in " ".join(cmd)), "")

        class R:
            returncode, stdout, stderr = 0, out, ""
        return R()


def test_adb_start_command_and_paths():
    fr = FakeRunner()
    adb = phone_session.Adb(serial="emulator-5554", runner=fr)
    phone_session.start(adb, mode="measure", input="file_video", input_path="synth.mp4",
                        model="tiny_fp32.tflite", accel="gpu", measure_frames=30)
    cmd = fr.calls[-1]
    assert cmd[:3] == ["adb", "-s", "emulator-5554"]
    assert "am" in cmd and "start" in cmd and f"{phone_session.PKG}/.MainActivity" in cmd
    assert "-S" in cmd  # 떠 있는 앱에 extras 가 onNewIntent 로 새지 않게
    i = cmd.index("accel")
    assert cmd[i - 1] == "--es" and cmd[i + 1] == "gpu"
    assert ["--es", "autostart", "true"] == cmd[cmd.index("autostart") - 1: cmd.index("autostart") + 2]
    assert phone_session.app_dir() == f"/sdcard/Android/data/{phone_session.PKG}/files"


def test_adb_rejects_unknown_extra_and_shell_metachar():
    adb = phone_session.Adb(runner=FakeRunner())
    with pytest.raises(ValueError):
        phone_session.start(adb, model="x;rm -rf /")
    with pytest.raises(ValueError):
        phone_session.start(adb, unknown_key="1")


def test_ensure_app_dirs_starts_app_first():
    fr = FakeRunner()
    adb = phone_session.Adb(runner=fr)
    phone_session.ensure_app_dirs(adb, timeout_s=1, poll_s=0.01)
    assert "am" in fr.calls[0] and "start" in fr.calls[0]
    assert not any("mkdir" in c for c in fr.calls)  # adb 가 앱 디렉터리를 먼저 만들지 않는다


def test_push_model_requires_sidecar(tmp_path):
    adb = phone_session.Adb(runner=FakeRunner())
    (tmp_path / "m_fp32.tflite").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        phone_session.push_model(adb, tmp_path / "m_fp32.tflite")
    (tmp_path / "m_fp32.json").write_text("{}")
    phone_session.push_model(adb, tmp_path / "m_fp32.tflite")
    pushed = [c for c in adb.runner.calls if "push" in c]
    assert len(pushed) == 2
    assert not any("mkdir" in c for c in adb.runner.calls)


LOGCAT_NPU_REQ = """\
10-24 13:29:20.215  4304  4496 W litert  : [npu_registry.cc:34] NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound.
10-24 13:29:20.216  4304  4496 I tflite  : Replacing 69 out of 73 node(s) with delegate (TfLiteXNNPackDelegate) node, yielding 5 partitions for subgraph 0 (main).
"""
LOGCAT_GPU = """\
10-24 13:29:07.234  4304  4436 I litert  : [ml_drift_cl_gl_accelerator.cc:118] OpenCL not supported on this platform. Using OpenGL instead.
10-24 13:29:07.244  4304  4436 I tflite  : Replacing 91 out of 91 node(s) with delegate (LITERT_OPENGL) node, yielding 1 partitions for subgraph 0 (main).
"""


def test_preserve_logcat_reads_only_the_session_process_and_time(tmp_path):
    runner = FakeRunner({"pidof -s": "4304\n", "logcat -d": LOGCAT_GPU})
    path = phone_session.logcat(phone_session.Adb(runner=runner), tmp_path / "session.log",
                                since="1796000000.000")
    assert runner.calls[-1][-4:] == ["-T", "1796000000.000", "--pid", "4304"]
    assert not any("-c" in cmd for cmd in runner.calls)
    assert phone_session.parse_delegation(path.read_text())["effective"] == "gpu"


def test_delegation_parsed_from_logcat():
    # NPU 를 요청해도 생성은 성공하고 실제로는 XNNPACK(CPU) 이 맡는다 — 이 근거로 "실제 가속기" 를 적는다.
    d = phone_session.parse_delegation(LOGCAT_NPU_REQ)
    assert d["npu_registered"] is False
    assert d["replacements"] == [{"delegate": "TfLiteXNNPackDelegate", "kind": "cpu_xnnpack", "nodes": 69,
                                  "total": 73, "partitions": 5}]
    assert d["effective"] == "cpu_xnnpack"
    g = phone_session.parse_delegation(LOGCAT_GPU)
    assert g["effective"] == "gpu" and g["gpu_backend"] == "opengl"
    assert g["replacements"][0]["nodes"] == g["replacements"][0]["total"] == 91
    assert phone_session.parse_delegation("")["effective"] is None


def test_summary_includes_delegation_when_present(tmp_path):
    d = _write_session(tmp_path / "s")
    (d / "delegation.json").write_text(json.dumps(phone_session.parse_delegation(LOGCAT_NPU_REQ)))
    doc = json.loads(summarize.write_summary(d).read_text())
    assert doc["delegation"]["effective"] == "cpu_xnnpack"
    assert "delegation.json" in doc["provenance"]["files"]


def test_wait_and_pull_session(tmp_path):
    fr = FakeRunner({"last_session.txt": "20261024-130000-abcd1234\n", "test -f": ""})
    adb = phone_session.Adb(runner=fr)
    sid = phone_session.latest_session(adb)
    assert sid == "20261024-130000-abcd1234"
    assert phone_session.wait_footer(adb, sid, timeout_s=1, poll_s=0.01)
    phone_session.pull_session(adb, sid, tmp_path)
    assert any("pull" in c for c in fr.calls)


def test_push_images_flat_into_app_inputs(tmp_path):
    # 앱이 만든 inputs/ 에 평면으로 넣는다(adb 가 하위 디렉터리를 만들면 앱이 못 읽는다. EACCES).
    fr = FakeRunner()
    adb = phone_session.Adb(runner=fr)
    files = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for f in files:
        f.write_bytes(b"x")
    assert phone_session.push_images(adb, files) == ["a.jpg", "b.jpg"]
    pushed = [c for c in fr.calls if "push" in c]
    assert [c[-1] for c in pushed] == [f"{phone_session.app_dir()}/inputs/a.jpg",
                                       f"{phone_session.app_dir()}/inputs/b.jpg"]
    bad = tmp_path / "a b.jpg"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        phone_session.push_images(adb, [bad])


def test_frame_check_size_and_iou(tmp_path):
    from mobile.tools import frame_check

    d = _write_session(tmp_path / "s")
    lines = (d / "frames.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    rec["src"] = {"w": 4032, "h": 1816, "ref": "g.jpg"}
    rec["dets"] = [[1000.0, 500.0, 200.0, 140.0, 0.8, 0], [10.0, 10.0, 5.0, 5.0, 0.3, 0]]
    (d / "frames.jsonl").write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    summarize.validate(summarize.load_session(d))  # src · dets 는 스키마 안
    app = frame_check.app_frames(d)["g.jpg"]
    ref = [{"class_index": 0, "score": 0.82, "bbox_xywh": [1002.0, 501.0, 200.0, 140.0]}]
    assert frame_check.compare(app, (4032, 1816), ref, top_k=1)["pass"]  # 0.3 검출은 임계값 근처라 제외
    rotated = frame_check.compare(app, (1816, 4032), ref, top_k=1)  # 앱이 EXIF 회전을 적용했다면
    assert not rotated["size_ok"] and not rotated["pass"]
    assert not frame_check.compare(app, (4032, 1816), [], top_k=1)["pass"]  # 앱에만 확실한 검출


def test_measure_plan_shuffles_within_each_rep():
    from mobile.tools import measure_matrix

    p = measure_matrix.plan(seed=0, reps=3)
    assert len(p) == 18 and p == measure_matrix.plan(seed=0, reps=3)
    for r in range(3):
        block = [(c["precision"], c["accel"]) for c in p[r * 6:(r + 1) * 6]]
        assert sorted(block) == sorted((q, a) for q in ("fp16", "int8") for a in ("cpu", "gpu", "npu"))
        assert all(c["rep"] == r for c in p[r * 6:(r + 1) * 6])
    assert [c["accel"] for c in p[:6]] != [c["accel"] for c in p[6:12]] or \
        [c["precision"] for c in p[:6]] != [c["precision"] for c in p[6:12]]


def test_battery_temp_parsed_from_dumpsys():
    from mobile.tools import measure_matrix

    fr = FakeRunner({"dumpsys battery": "Current Battery Service state:\n  level: 80\n  temperature: 312\n"})
    assert measure_matrix.battery_temp_c(phone_session.Adb(runner=fr)) == 31.2


def test_results_table_groups_conditions_and_battery(tmp_path):
    from mobile.tools import results_table

    root = tmp_path / "m"
    for i, (prec, accel) in enumerate([("int8", "cpu"), ("int8", "cpu"), ("fp16", "gpu")]):
        d = _write_session(root / f"s{i}")
        h = json.loads((d / "header.json").read_text())
        h["model"]["precision"], h["config"]["accel"] = prec, accel
        (d / "header.json").write_text(json.dumps(h))
        (d / "delegation.json").write_text(json.dumps({"effective": "cpu_xnnpack" if accel == "cpu" else "gpu"}))
        summarize.write_summary(d)
    rows = results_table.condition_rows(results_table.sessions(root))
    assert [(r["precision"], r["accel_requested"], r["completed"]) for r in rows] == \
        [("fp16", "gpu", 1), ("int8", "cpu", 2)]
    assert rows[1]["accel_effective"] == ["cpu_xnnpack"] and rows[1]["model_p50"]["n"] == 2
    bat = results_table.battery_trend(root / "s0", step_s=1.0)
    assert bat["rows"] and bat["energy_valid"]
    plugged = _write_session(tmp_path / "p", plugged_in_measure=True)
    summarize.write_summary(plugged)
    bp = results_table.battery_trend(plugged, step_s=1.0)
    assert not bp["energy_valid"] and bp["rows"][0]["plugged_any"]
    md = results_table.markdown(rows, "x y", bp)
    assert results_table.LABEL in md and "내지 않음" in md
    hd = _write_session(tmp_path / "h", n_meas=400)
    _with_headroom(hd, nan_at=(1,))  # 측정 구간 첫 10 s 창의 호출(t = 10 s) 이 NaN
    summarize.write_summary(hd)
    bh = results_table.battery_trend(hd, step_s=10.0)
    assert [b["headroom_max"] for b in bh["rows"]][:3] == [None, pytest.approx(0.32), pytest.approx(0.33)]
    assert bh["rows"][0]["headroom_states"] == ["nan", "not_sampled"]
    assert "—(nan)" in results_table.markdown(rows, "x y", bh)
    out = tmp_path / "r.md"
    assert results_table.main(["--dir", str(root), "--battery-dir", str(plugged), "--out", str(out)]) == 0
    assert json.loads(out.with_suffix(".json").read_text())["label"] == results_table.LABEL

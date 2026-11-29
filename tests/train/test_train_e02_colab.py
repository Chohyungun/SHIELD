from pathlib import Path

import pytest

from training import e02_colab
from training.checkpoint import round_metrics_name
from training.config import load_config
from training.hashing import pretty_json_bytes
from training.store import publish_bytes

RUN = "e02-1129a-pooled-seed0"


def cfg(*overrides):
    return load_config(
        ["configs/train/base.yaml", "configs/train/e02_v1.yaml", "configs/train/e02_pooled.yaml"],
        overrides,
    )


def metric(work, run, round_number, scores, *, e01=False):
    fields = (
        [{"map50": s} for s in scores]
        if e01
        else [{"map50": 0.99, "map50_per_class": [s, 0.99]} for s in scores]
    )
    vals = dict(zip(e02_colab.SILOS, fields, strict=True))
    return publish_bytes(
        pretty_json_bytes({"epochs_done": 20, "val": {"per_silo": vals}}),
        work / "runs" / run,
        round_metrics_name(round_number),
        exclusive=True,
    )


def test_training_gpu_and_run_name_guard(tmp_path):
    gpu = {"cuda_available": True, "gpu": ["NVIDIA A100-SXM4-40GB, 40 GiB, 1"]}
    assert e02_colab.validate_training_session(cfg(), gpu, tmp_path, RUN, 1) is None
    with pytest.raises(ValueError, match="GPU"):
        e02_colab.validate_training_session(cfg("runtime.device=cpu"), gpu, tmp_path, RUN, 1)
    with pytest.raises(ValueError, match="GPU"):
        e02_colab.validate_training_session(
            cfg(), {**gpu, "gpu": ["NVIDIA H100"]}, tmp_path, RUN, 1
        )
    with pytest.raises(ValueError, match="GPU"):
        e02_colab.validate_training_session(
            cfg(), {**gpu, "cuda_available": False}, tmp_path, RUN, 1
        )
    with pytest.raises(ValueError, match="run ID"):
        e02_colab.validate_training_session(cfg(), gpu, tmp_path, "e01-existing-run", 1)
    with pytest.raises(ValueError, match="stop_after_round"):
        e02_colab.validate_training_session(cfg(), gpu, tmp_path, RUN, 0)


@pytest.mark.parametrize("scratch,passes", [([0.1, 0.3, 0.35], True), ([0.1, 0.2, 0.3], False)])
def test_epoch20_requires_three_silo_scratch_average(tmp_path, monkeypatch, scratch, passes):
    e01 = metric(tmp_path, e02_colab.E01_POOLED_SEED0, 20, [0.25, 0.5, 0.75], e01=True)
    monkeypatch.setattr(e02_colab, "E01_EPOCH20_SHA256", e01.sha256)
    gpu = {"cuda_available": True, "gpu": ["Tesla T4"]}
    with pytest.raises(ValueError, match="committed validation"):
        e02_colab.validate_training_session(cfg(), gpu, tmp_path, RUN, None)
    current = metric(tmp_path, RUN, 4, scratch)
    result = e02_colab.epoch20_check(tmp_path, RUN)
    assert result["threshold"] == 0.25 and result["passed"] is passes
    assert result["metrics_sha256"] == current.sha256
    assert result["scratch_ap50_mean"] == pytest.approx(sum(scratch) / 3)
    if passes:
        assert e02_colab.validate_training_session(cfg(), gpu, tmp_path, RUN, None) == result
    else:
        with pytest.raises(ValueError, match="preregistered"):
            e02_colab.validate_training_session(cfg(), gpu, tmp_path, RUN, None)


def test_log_redaction_strips_mount_roots_and_account_addresses():
    work = Path("/content/drive/example@example.test/프로젝트/nova508_work")
    text = f"Could not open {work}/runs/new/output.json for example@example.test"
    assert e02_colab.redact_mount(text, work) == (
        "Could not open nova508_work/runs/new/output.json for [account]"
    )


def test_shared_parallel_stop_is_visible_to_all_runs(tmp_path):
    pool = e02_colab.shared_stop_marker(tmp_path, "e02-1129a", RUN)
    fed = e02_colab.shared_stop_marker(tmp_path, "e02-1129a", "e02-1129a-fedavg-seed2")
    assert pool == fed
    assert not pool.exists()
    report = {"passed": False, "scratch_ap50_mean": 0.1, "threshold": 0.25}
    published = e02_colab.publish_parallel_stop(pool, RUN, report)
    assert published.path == fed and published.path.is_file()
    saved = published.path.read_bytes()
    assert b"epoch20_scratch_ap50_below_threshold" in saved
    with pytest.raises(ValueError, match="passed"):
        e02_colab.publish_parallel_stop(pool, RUN, {"passed": True})
    with pytest.raises(ValueError, match="campaign prefix"):
        e02_colab.shared_stop_marker(tmp_path, "e02-1129a", "e02-another-run")


def test_parallel_stop_terminates_only_the_spawned_child(tmp_path):
    import signal
    import subprocess
    import sys
    from threading import Timer

    from training.colab_entry import _wait_child

    marker = tmp_path / e02_colab.PARALLEL_STOP_NAME
    timer = Timer(0.1, marker.touch)
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    ) as child:
        timer.start()
        try:
            code, stopped = _wait_child(child, [], 0.05, marker)
        finally:
            timer.join()
    assert code == -signal.SIGTERM and stopped
    assert marker.is_file()

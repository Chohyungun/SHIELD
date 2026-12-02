import ast
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from training import e02v2_benchmark as benchmark
from training import e02v2_weights as weights
from training.config import LossCfg
from training.data import Item
from training.e02v2_benchmark import (
    CANDIDATES,
    GPU_TYPES,
    _publish_report,
    benchmark_gpu_class,
    largest_batch,
)
from training.e02v2_benchmark_notebooks import build_benchmark_notebooks
from training.e02v2_cache import RGBCache
from training.hashing import sha256_file
from training.model import build_model


def test_cache_exif_lossless_and_manifest_key(tmp_path):
    path = tmp_path / "image.png"
    raw = np.arange(8 * 16 * 3, dtype=np.uint8).reshape(8, 16, 3)
    exif = Image.Exif()
    exif[274] = 6  # Orientation: clockwise 90°
    Image.fromarray(raw).save(path, exif=exif)
    item = Item("image", path.name, 8, 16, "s1", "train", "g1", True, ())
    stamps = {path.name: sha256_file(path)}
    cached = RGBCache(tmp_path, (32, 32), stamps, tmp_path / "cache")
    direct = RGBCache(tmp_path, (32, 32), stamps)
    first = cached.read(item)
    assert first.shape == (48, 24, 3) and first.dtype == np.uint8
    assert np.array_equal(first, direct.read(item))
    assert np.array_equal(first, cached.read(item))
    entry, _, _ = cached.entry(item)
    entry.write_bytes(b"incomplete RGB cache")
    repaired = RGBCache(tmp_path, (32, 32), stamps, tmp_path / "cache", repair_invalid=True)
    assert np.array_equal(repaired.read(item), first)
    assert np.array_equal(cached.read(item), first)
    old_path, _, _ = cached.entry(item)
    stamps[path.name] = "0" * 64
    assert cached.entry(item)[0] != old_path
    with pytest.raises(ValueError, match="checksum"):
        cached.read(item)


@pytest.mark.parametrize(("limit", "fits", "expected"), [(55, 13, 13), (19, 900, 19)])
def test_largest_batch_search(limit, fits, expected):
    batch, history = largest_batch(limit, lambda n: n <= fits)
    assert batch == expected
    assert all(1 <= point["batch"] <= limit for point in history)


def test_largest_batch_rejects_single_image_oom():
    with pytest.raises(RuntimeError, match="One image"):
        largest_batch(100, lambda _: False)


@pytest.mark.parametrize("arch", ["yolo11s", "yolo11m"])
def test_candidate_architectures_build_with_two_classes_without_weights(arch):
    model = build_model(arch, 2, LossCfg(), total_epochs=10)
    assert model.yaml["scale"] == arch[-1]
    assert model.model[-1].nc == 2


def test_weight_receipt_and_reviewed_pin_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "local_cache_dir", lambda work, enabled: work / "image_cache")
    work, vm = tmp_path / "work", tmp_path / "vm"
    work.mkdir()
    calls = []

    def fake(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(b"synthetic placeholder; never deserialize")

    out = weights.fetch("yolo11s", vm, work, opener=fake)
    assert calls == [(f"{weights.RELEASE}/yolo11s.pt", 120)]
    local = vm / "weights/yolo11s.pt"
    with pytest.raises(ValueError, match="Missing reviewed"):
        weights.require_pin(work, local, "yolo11s")
    with pytest.raises(ValueError, match="Missing reviewed"):
        weights.fetch("yolo11s", tmp_path / "second-vm", work, opener=pytest.fail)
    (work / "approvals").mkdir()
    pins = work / "approvals" / weights.PIN_FILE
    pins.write_text(json.dumps({"yolo11s": {"sha256": out["sha256"], "bytes": out["bytes"]}}))
    assert weights.require_pin(work, local, "yolo11s") == (out["sha256"], out["bytes"])
    local.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="differs from the reviewed"):
        weights.require_pin(work, local, "yolo11s")


def test_candidate_notebook_download_cell_is_explicit_and_separate():
    path = Path("training/colab/e02v2_benchmark.ipynb")
    data = json.loads(path.read_bytes())
    code = ["".join(row["source"]) for row in data["cells"] if row["cell_type"] == "code"]
    assert data["metadata"]["accelerator"] == "GPU"
    assert data["metadata"]["colab"]["gpuType"] == "A100"
    assert code[-2].count('"training.e02v2_weights", "fetch"') == 1
    assert '"training.e02v2_benchmark"' in code[-1] and '"fetch"' not in code[-1]
    for source in code:
        if not source.startswith("!pip "):
            ast.parse(source)


def test_640_benchmark_requires_approval_before_gpu_and_resolves_official_asset(
    tmp_path, monkeypatch
):
    folder = tmp_path / "approvals"
    folder.mkdir()
    approval = folder / "e02v2_synthetic.json"
    plan = {
        "subset_id": "synthetic",
        "complete_sha256": "2" * 64,
        "approved_by": "synthetic",
        "approved_at": "2026-11-29",
        "ref": "candidate fixture",
    }
    monkeypatch.setattr(benchmark, "resolve_device", lambda *_: pytest.fail("GPU accessed"))
    for key in ({}, {"include_11s_640": False}):
        approval.write_text(json.dumps(plan | key))
        assert benchmark.benchmark_arch(tmp_path, approval, "11s-960") == "yolo11s"
        with pytest.raises(PermissionError, match="not enabled"):
            benchmark.benchmark_arch(tmp_path, approval, "11s-640")
        with pytest.raises(PermissionError, match="not enabled"):
            benchmark.run_candidate(
                tmp_path,
                tmp_path,
                Path.cwd(),
                "1" * 40,
                "11s-640",
                "synthetic",
                approval,
                tmp_path / "overlay",
                precision="fp32",
            )
    approval.write_text(json.dumps(plan | {"include_11s_640": True}))
    assert benchmark.benchmark_arch(tmp_path, approval, "11s-640") == "yolo11s"


@pytest.mark.parametrize("tuning", [{}, {"loss_box": 10, "scale_min": 0.75}])
def test_benchmark_measures_and_records_the_common_training_values(tmp_path, monkeypatch, tuning):
    approval = tmp_path / "approvals" / "e02v2_synthetic.json"
    approval.parent.mkdir()
    approval.write_text(
        json.dumps(
            {
                "subset_id": "synthetic",
                "complete_sha256": "2" * 64,
                "approved_by": "synthetic",
                "approved_at": "2026-11-29",
                "ref": "fixture",
                **({"training_policy": tuning} if tuning else {}),
            }
        )
    )
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("{}")
    item = Item(
        "synthetic", "scratch.jpg", 640, 640, "s1", "train", "g", False, ((0, 0, 0, 30, 30),)
    )
    monkeypatch.setattr(benchmark, "resolve_device", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA L4")
    monkeypatch.setattr(benchmark, "require_pin", lambda *_: ("3" * 64, 32))
    monkeypatch.setattr(benchmark, "sha256_file", lambda *_: benchmark.OVERLAY_SHA256)
    monkeypatch.setattr(benchmark, "local_cache_dir", lambda *_: tmp_path / "cache")
    monkeypatch.setattr(benchmark, "stage_splits", lambda *_: tmp_path)
    monkeypatch.setattr(benchmark, "require_training_subset", lambda *_: None)
    monkeypatch.setattr(benchmark, "load_index", lambda *_: None)
    monkeypatch.setattr(benchmark, "select", lambda *_: [item])
    monkeypatch.setattr(benchmark, "_read_rows", lambda *_: [])
    monkeypatch.setattr(
        benchmark,
        "RGBCache",
        lambda *_: SimpleNamespace(read=lambda _: None, entry=lambda _: (overlay,)),
    )
    monkeypatch.setattr(benchmark, "V2DetectionDataset", lambda items, cfg, cache: cfg)

    def build(_arch, _classes, loss, **_):
        assert loss.box == tuning.get("loss_box", 7.5)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(benchmark, "build_model", build)
    monkeypatch.setattr(benchmark, "transfer_backbone", lambda *_, **kw: None)

    def measure(dataset, cfg, *args):
        assert dataset is cfg and cfg.augment.scale_min == tuning.get("scale_min", 0.5)
        return {"physical_batch": 8}

    monkeypatch.setattr(benchmark, "_measure", measure)
    monkeypatch.setattr(benchmark, "_publish_report", lambda _, report: report)
    report = benchmark.run_candidate(
        tmp_path,
        tmp_path,
        Path.cwd(),
        "1" * 40,
        "11s-960",
        "synthetic",
        approval,
        overlay,
        precision="fp32",
    )
    assert report.get("training_tuning", {}) == tuning
    assert ("training_tuning" in report) is bool(tuning)


@pytest.mark.parametrize("value", [0, 1, "true", None, []])
def test_640_opt_in_requires_boolean(value):
    with pytest.raises(ValueError, match="must be a boolean"):
        benchmark.approved_candidates({"include_11s_640": value})


@pytest.mark.parametrize(
    ("name", "gpu_class"),
    [
        ("NVIDIA H100 80GB HBM3", "h100"),
        ("NVIDIA A100-SXM4-40GB", "a100"),
        ("NVIDIA L4", "l4"),
    ],
)
def test_benchmark_gpu_class(name, gpu_class):
    assert benchmark_gpu_class(name) == gpu_class


@pytest.mark.parametrize("name", ["Tesla T4", "NVIDIA H200", "NVIDIA L40S", "NVIDIA A1000", "CPU"])
def test_benchmark_refuses_other_gpu_classes(name):
    with pytest.raises(ValueError, match="requires H100, A100 or L4"):
        benchmark_gpu_class(name)


def test_benchmark_publication_separates_actual_gpu_classes(tmp_path):
    for name in ("NVIDIA H100 PCIe", "NVIDIA A100-PCIe-40GB", "NVIDIA L4"):
        gpu_class = benchmark_gpu_class(name)
        report = _publish_report(
            tmp_path, {"candidate": "11m-960", "gpu": name, "gpu_class": gpu_class}
        )
        assert report["report"] == f"benchmark_11m-960_{gpu_class}.json"
        target = tmp_path / "e02v2" / "status" / report["report"]
        raw = json.loads(target.read_bytes())
        assert raw["run_id"] == f"e02v2-bench-11m-960-{gpu_class}"
        assert raw["gpu"] == name and raw["gpu_class"] == gpu_class
        assert report["report_sha256"] == sha256_file(target)
    amp = _publish_report(
        tmp_path, {"candidate": "11m-960", "gpu_class": "h100", "precision": "amp_bf16"}
    )
    assert amp["report"] == "benchmark_11m-960_h100_amp_bf16.json"
    assert amp["run_id"] == "e02v2-bench-11m-960-h100-amp-bf16"


@pytest.mark.parametrize("precision", ["fp32", "amp_bf16"])
def test_nine_benchmark_notebooks_share_fixed_cells(tmp_path, precision):
    template = Path("training/colab/e02v2_benchmark.ipynb")
    params = {
        "code_commit": "1" * 40,
        "code_sha256": "2" * 64,
        "drive_work_rel": "course/project",
        "subset_id": "synthetic",
        "approval_rel": "approvals/e02v2_synthetic.json",
        "overlay_rel": "synthetic/train_exclude.json",
    }
    output = tmp_path / "notebooks"
    created = build_benchmark_notebooks(template, output, params, precision=precision)
    assert len(created) == 9
    baseline = json.loads(template.read_bytes())
    for candidate in CANDIDATES:
        for gpu in GPU_TYPES:
            suffix = "" if gpu == "A100" else f"_{gpu}"
            if precision == "amp_bf16":
                suffix += "_AMP_BF16"
            doc = json.loads((output / f"E02v2_benchmark_{candidate}{suffix}.ipynb").read_bytes())
            assert doc["metadata"]["accelerator"] == "GPU"
            assert doc["metadata"]["colab"]["gpuType"] == gpu
            instructions = [line.replace("A100", gpu) for line in baseline["cells"][0]["source"]]
            if precision == "amp_bf16":
                instructions.insert(1, "BF16 혼합 정밀도로 학습 속도를 측정합니다.\n")
            assert doc["cells"][0]["source"] == instructions
            assignment = ast.parse("".join(doc["cells"][1]["source"])).body[0]
            assert ast.literal_eval(assignment.value) == {
                **params,
                "candidate": candidate,
                "precision": precision,
            }
            assert doc["cells"][2:] == baseline["cells"][2:]
            for cell in doc["cells"][1:]:
                assert cell["outputs"] == [] and cell["execution_count"] is None


def test_benchmark_generator_adds_one_candidate_per_gpu(tmp_path):
    template = Path("training/colab/e02v2_benchmark.ipynb")
    approval = tmp_path / "e02v2_synthetic.yaml"
    params = {"code_commit": "1" * 40, "code_sha256": "2" * 64}
    base = build_benchmark_notebooks(template, tmp_path / "base", params, precision="amp_bf16")
    for enabled in (False, True):
        approval.write_text(json.dumps({"include_11s_640": enabled}))
        paths = build_benchmark_notebooks(
            template, tmp_path / str(enabled), params, precision="amp_bf16", approval=approval
        )
        extra = {
            "E02v2_benchmark_11s-640_AMP_BF16.ipynb",
            "E02v2_benchmark_11s-640_L4_AMP_BF16.ipynb",
            "E02v2_benchmark_11s-640_H100_AMP_BF16.ipynb",
        }
        assert {p.name for p in paths} == {p.name for p in base} | (extra if enabled else set())

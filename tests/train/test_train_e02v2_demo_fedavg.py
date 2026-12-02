import ast
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training import e02v2_demo_fedavg as demo


@pytest.mark.parametrize(("training_precision", "off"), [("fp32", 10), ("amp_bf16", 13)])
def test_three_silos_weighted_aggregation_uses_raw_and_reports_the_same_local_probe(
    monkeypatch,
    tmp_path,
    training_precision,
    off,
):
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.zero_()
    cfg = SimpleNamespace(
        seed=0,
        optim=None,
        eval=SimpleNamespace(max_det_eval=10),
        e02_augment=SimpleNamespace(mosaic=0.4, mosaic_off_epochs=off),
    )
    datasets = {
        s: SimpleNamespace(mosaic_until=100 - off, delta=i) for i, s in enumerate(demo.SILOS, 1)
    }

    class Subset:
        def __init__(self, ds):
            self.mosaic_until = ds.mosaic_until
            self.delta = ds.delta

        def __len__(self):
            return self.delta

    datasets = {s: Subset(ds) for s, ds in datasets.items()}
    seen = []
    clock = [80.0]
    monkeypatch.setattr(demo.time, "perf_counter", lambda: clock[0])

    def local_epoch(net, dataset, _cfg, _device, optimizer, e, _total, precision, scaler=None):
        seen.append((dataset.delta, e, net.weight.item(), precision, optimizer, scaler))
        clock[0] += 10
        with torch.no_grad():
            net.weight.add_(dataset.delta)
        return {
            "epoch": e + 1,
            "precision": precision.removeprefix("amp_"),
            "mosaic_on": e < dataset.mosaic_until,
            "epoch_wall_seconds": [10, 4][e % 2] if precision == "fp32" else [8, 2][e % 2],
        }

    monkeypatch.setattr(demo, "_local_epoch", local_epoch)
    monkeypatch.setattr(demo, "build_optimizer", lambda *_: object())

    def predictions(model, *_):
        clock[0] += 140
        return model.weight.item()

    monkeypatch.setattr(demo, "_predictions", predictions)
    monkeypatch.setattr(demo, "coco_map", lambda _, weight, *_args: {"map50": weight / 100})
    device = torch.device("cpu")
    rng = torch.random.get_rng_state()
    log = io.StringIO()
    result = demo._fp32_probe(model, datasets, cfg, device, log, "synthetic")
    assert [(rec["silo"], rec["precision"], rec["epoch"]) for rec in result] == [
        ("s1", "fp32", 1),
        ("s1", "fp32", 2),
    ]
    assert model.weight.item() == 0 and torch.equal(torch.random.get_rng_state(), rng)

    raw, shadow, last, first = demo._fit(
        model,
        datasets,
        [],
        Path("."),
        cfg,
        {"ema_decay": 0.9},
        device,
        log,
        0,
        training_precision,
        "synthetic",
        tmp_path,
        2300,
    )
    assert seen[0][:4] == (1, 0, 0.0, "fp32")
    assert seen[1][:4] == (1, 1, 1.0, "fp32")
    assert seen[0][-2] is seen[1][-2]
    assert seen[2][:4] == (1, 0, 0.0, training_precision)
    assert [seen[i][0] for i in (2, 7, 12)] == [1, 2, 3]
    assert seen[17][2] == pytest.approx(5 * 14 / 6)
    assert all(rec[-1] is None for rec in seen)
    assert last["round"] == last["round_goal"] == 6
    assert [(rec["silo"], rec["epoch"]) for rec in first] == [("s1", 1), ("s1", 2)]
    assert raw["weight"].item() == pytest.approx(6 * (5 * 14 / 6))
    assert shadow["weight"].item() == pytest.approx((13 / 3) * (5 * 14 / 6))
    cutoff = 30 - off
    assert all(dataset.mosaic_until == cutoff for dataset in datasets.values())
    records = [json.loads(row) for row in log.getvalue().splitlines()]
    summary = demo._comparison(result, first, training_precision)
    assert summary["reference_precision"] == "fp32"
    assert summary["training_precision"] == training_precision
    assert summary["fp32"] == result
    assert [rec["phase"] for rec in records[:2]] == ["comparison"] * 2
    if training_precision == "fp32":
        assert [rec["phase"] for rec in records[2:4]] == ["training_comparison"] * 2
        assert summary["training"] == first
        assert "amp" not in summary and "speedup_second_epoch" not in summary
    else:
        assert [rec["phase"] for rec in records[2:4]] == ["amp_comparison"] * 2
        assert summary["amp"] == first
        assert summary["speedup_second_epoch"] == pytest.approx(2)
    assert records[-1]["n_train"] == {"s1": 1, "s2": 2, "s3": 3}
    training = records[4:]
    for row in [*training, last]:
        start = (row["round"] - 1) * demo.LOCAL_EPOCHS
        flags = [e < cutoff for e in range(start, start + demo.LOCAL_EPOCHS)]
        assert row["mosaic_on"] is any(flags)
        assert all(
            [item["mosaic_on"] for item in history] == flags for history in row["clients"].values()
        )
    assert [row["round"] for row in training if row["raw_val_map50"] is not None] == [2, 4]
    assert [row["round"] for row in training if row["ema_val_map50"] is not None] == [2, 4]
    assert training[1]["round_wall_seconds"] == 430
    assert training[1]["raw_val_map50"] == pytest.approx((2 * 5 * 14 / 6) / 100)
    assert training[1]["ema_val_map50"] == pytest.approx(((5 / 3) * 5 * 14 / 6) / 100)
    snapshots = tmp_path / "snapshots"
    assert {f.name for f in snapshots.glob("*.pt")} == {
        f"round_{r:04d}_{kind}.pt" for r in (2, 4, 6) for kind in ("raw", "ema")
    }
    for kind, value in (("raw", 2), ("ema", 5 / 3)):
        state = torch.load(snapshots / f"round_0002_{kind}.pt", weights_only=True)
        assert state["weight"].item() == pytest.approx(value * (5 * 14 / 6))


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [
        ("amp_bf16", torch.bfloat16),
        ("amp_fp16", torch.float16),
    ],
)
def test_local_amp_forward_and_fp32_criterion(precision, dtype, monkeypatch):
    class Probe(torch.nn.Linear):
        def forward(self, img):
            output = super().forward(img.reshape(-1, 1))
            assert torch.is_autocast_enabled("cpu") and output.dtype == dtype
            return {"prediction": [(output,)], "index": torch.ones(2, dtype=torch.long)}

        def loss(self, batch, preds):
            assert not torch.is_autocast_enabled("cpu")
            assert preds["index"].dtype == torch.long
            (prediction,) = preds["prediction"][0]
            assert prediction.dtype == torch.float32
            loss = prediction.square().mean()
            return loss, {"loss": loss.detach()}

    batch = {
        "img": torch.full((2, 1, 1, 1), 127, dtype=torch.uint8),
        "cls": torch.empty(0, 1),
        "bboxes": torch.empty(0, 4),
        "batch_idx": torch.empty(0),
    }
    monkeypatch.setattr(demo, "epoch_loader", lambda *_: [batch])
    monkeypatch.setattr("training.engine.set_loss_epoch", lambda *_: None)
    cfg = demo.load_config([Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")])
    model = Probe(1, 1)
    device = torch.device("cpu")
    scaler = torch.amp.GradScaler("cpu", init_scale=8) if precision == "amp_fp16" else None
    record = demo._local_epoch(
        model,
        SimpleNamespace(mosaic_until=90),
        cfg,
        device,
        demo.build_optimizer(model, cfg.optim),
        0,
        100,
        precision,
        scaler,
    )
    assert record["training"]["optimizer_steps"] == 1
    assert record["mosaic_on"] is True
    assert model.weight.grad.dtype == torch.float32


def test_notebook_checks_approval_before_fetch_and_launch():
    notebook = json.loads(Path("training/colab/e02v2_demo_fedavg.ipynb").read_bytes())
    code = ["".join(cell["source"]) for cell in notebook["cells"][1:]]
    assert notebook["metadata"]["colab"]["gpuType"] == "H100"
    assert "drive.mount" in code[2] and "extract_code" in code[3]
    assert '"training.e02v2_demo_fedavg", "plan"' in code[4] and 'p["run_tag"]' in code[4]
    assert 'p["time_limit_hours"]' in code[4] and 'p["num_workers"]' in code[4]
    assert 'p["arch"]' in code[4] and 'p["imgsz"]' in code[4] and 'p["precision"]' in code[4]
    assert '"training.e02v2_weights", "fetch"' in code[5] and 'p["arch"]' in code[5]
    assert '"training.e02v2_demo_fedavg", "run"' in code[6]
    assert "training.e02v2_demo_diagnosis" in code[7] and '"demo_interim_fedavg"' in code[7]
    for i, cell in enumerate(code):
        if i != 1:
            ast.parse(cell)


@pytest.mark.parametrize("precision", [{}, {"precision": None}, {"precision": "amp_bf16"}])
def test_notebook_only_passes_explicit_precision_to_plan_and_run(precision):
    notebook = json.loads(Path("training/colab/e02v2_demo_fedavg.ipynb").read_bytes())
    calls = []
    ns = {
        "p": {
            "run_tag": "b",
            "time_limit_hours": 3.5,
            "num_workers": 8,
            "arch": "yolo11s",
            "imgsz": 960,
        }
        | precision,
        "work": "work",
        "vm": "vm",
        "code": "code",
        "commit": "commit",
        "run_module": lambda *args: calls.append(args),
    }
    for i in (5, 7):
        exec("".join(notebook["cells"][i]["source"]), ns)  # noqa: S102 -- repo cells, stubbed runner
    p = precision.get("precision")
    assert [args[1] for args in calls] == ["plan", "run"]
    for args in calls:
        if p is None:
            assert "--precision" not in args
        else:
            assert args[-2:] == ("--precision", p)


def test_larger_input_reaches_config_weights_and_report(monkeypatch, tmp_path):
    work, vm = tmp_path / "work", tmp_path / "vm"
    pins, built, seen = [], [], {}
    monkeypatch.setattr(demo, "require_demo_approval", lambda _w: {})
    monkeypatch.setattr(demo, "local_cache_dir", lambda *_: vm / "cache")
    monkeypatch.setattr(
        demo, "require_pin", lambda _w, f, arch: pins.append((f.name, arch)) or ("a" * 64, 8)
    )
    monkeypatch.setattr(
        demo, "_require_gpu", lambda: (torch.device("cpu"), "NVIDIA L4 synthetic", "l4")
    )
    checked = []
    monkeypatch.setattr(demo, "check_precision_device", lambda p, _d: checked.append(p))
    monkeypatch.setattr(demo, "_amp_precision", lambda _d: "amp_fp16")
    cache = SimpleNamespace(read=lambda _i: None)

    def prepare(_w, _v, cfg, *_):
        seen["cfg"] = cfg
        items = [SimpleNamespace(bucket=s) for s in demo.SILOS]
        return SimpleNamespace(items=items, rgb_cache=cache, calibration=None), ["val"], work

    monkeypatch.setattr(demo, "_prepare", prepare)
    monkeypatch.setattr(demo, "FieldNoiseDataset", lambda items, *_: items)

    def build(arch, _nc, loss, **kwargs):
        built.append(arch)
        seen["build_loss"] = loss
        seen["build_seed"] = torch.initial_seed()
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(demo, "build_model", build)
    monkeypatch.setattr(
        demo, "transfer_backbone", lambda *a, approved_asset: built.append(approved_asset)
    )

    def probe(_model, _datasets, cfg, *_):
        seen["probe_loss"] = cfg.loss
        seen["probe_scale"] = cfg.augment.scale_min
        seen["probe_seed"] = cfg.seed
        return [{"epoch_wall_seconds": 2.0}] * 2

    monkeypatch.setattr(demo, "_fp32_probe", probe)

    def fit(model, _d, _v, _r, _c, _p, _dev, _log, _b, precision, *_):
        seen["precision"] = precision
        return (
            model.state_dict(),
            model.state_dict(),
            {"round": 20},
            [{"epoch_wall_seconds": 1.0}] * 2,
        )

    monkeypatch.setattr(demo, "_fit", fit)
    monkeypatch.setattr(
        demo,
        "final_weights_report",
        lambda *a, **k: {"by_checkpoint": {k: {"val": {"map50": 0.5}} for k in ("raw", "ema")}},
    )
    pub = demo.run_demo_fedavg(
        work,
        vm,
        Path.cwd(),
        "test",
        "c",
        arch="yolo11m",
        side=960,
        precision="amp_bf16",
        mosaic=0.4,
        mosaic_off_epochs=17,
        loss_box=10.0,
        scale_min=0.75,
        seed=1,
    )
    report = json.loads(pub.path.read_bytes())
    assert pub.path.parent == work / "e02v2/demo_interim_fedavg/c"
    assert pins == [("yolo11m.pt", "yolo11m")] and built == ["yolo11m", ("yolo11m", 8)]
    assert (seen["cfg"].model.arch, tuple(seen["cfg"].model.imgsz)) == ("yolo11m", (960, 960))
    assert seen["precision"] == "amp_bf16" and checked == ["amp_bf16"]
    assert (report["arch"], report["input_wh"], report["precision"]) == (
        "yolo11m",
        [960, 960],
        "bf16",
    )
    assert report["precision_arg"] == "amp_bf16"
    assert (seen["cfg"].e02_augment.mosaic, seen["cfg"].e02_augment.mosaic_off_epochs) == (0.4, 17)
    assert (report["mosaic"], report["mosaic_off_epochs"]) == (0.4, 17)
    assert report["loss_box"] == 10.0
    assert report["seed"] == seen["cfg"].seed == seen["probe_seed"] == seen["build_seed"] == 1
    assert report["scale_min"] == seen["cfg"].augment.scale_min == seen["probe_scale"] == 0.75
    assert seen["cfg"].augment.scale_max == 1.5
    assert seen["build_loss"] == seen["probe_loss"] == seen["cfg"].loss
    assert seen["build_loss"].model_dump() == {"box": 10.0, "cls": 0.5, "dfl": 1.5}
    pub = demo.run_demo_fedavg(work, vm, Path.cwd(), "test", "d")
    report = json.loads(pub.path.read_bytes())
    assert seen["precision"] == "amp_fp16" and checked == ["amp_bf16"]
    assert (report["arch"], report["input_wh"], report["precision"]) == (
        "yolo11s",
        [640, 640],
        "fp16",
    )
    assert report["precision_arg"] == "amp_fp16"
    assert (report["mosaic"], report["mosaic_off_epochs"]) == (1.0, 10)
    assert "loss_box" not in report and seen["cfg"].loss.box == 7.5
    assert "scale_min" not in report and seen["cfg"].augment.scale_min == 0.5
    assert (
        "seed" not in report and seen["cfg"].seed == seen["probe_seed"] == seen["build_seed"] == 0
    )
    pub = demo.run_demo_fedavg(work, vm, Path.cwd(), "test", "e", precision="fp32")
    report = json.loads(pub.path.read_bytes())
    assert report["precision"] == report["precision_arg"] == "fp32"
    assert "speedup_second_epoch" not in report["first_epoch_comparison"]
    with pytest.raises(ValueError, match="approved architecture"):
        demo.run_demo_fedavg(work, vm, Path.cwd(), "test", "e", side=800)


def test_default_plan_preserves_original_stdout_hash(monkeypatch, capsys, tmp_path):
    from hashlib import sha256

    calls = []
    monkeypatch.setattr(
        demo, "require_demo_approval", lambda work: calls.append(("approval", work))
    )
    monkeypatch.setattr(demo, "reviewed_pin", lambda work, arch: calls.append((work, arch)))
    monkeypatch.setattr(demo, "_require_gpu", lambda: ("device", "L4", "l4"))
    args = [
        "plan",
        "--work",
        str(tmp_path),
        "--vm",
        str(tmp_path),
        "--code",
        ".",
        "--commit",
        "test",
    ]
    demo.main(args)
    stdout = capsys.readouterr().out
    assert sha256(stdout.encode()).hexdigest() == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert calls == [("approval", tmp_path), (tmp_path, "yolo11s")]
    with pytest.raises(SystemExit, match="1"):
        demo.main([*args, "--silos", "s2", "--run-tag", "local_s1"])


def test_local_fit_uses_one_silo_exact_weights_and_all_rounds(monkeypatch, tmp_path):
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()

    class Dataset:
        def __len__(self):
            return 9

    dataset = Dataset()
    cfg = SimpleNamespace(
        seed=0,
        optim=None,
        eval=SimpleNamespace(max_det_eval=10),
        e02_augment=SimpleNamespace(mosaic=1.0, mosaic_off_epochs=40),
    )
    seen = []
    val = ["s1", "s2", "s3"]
    scored = []

    def epoch(net, data, _cfg, _device, _opt, index, total, precision, _scaler=None):
        assert data is dataset and total == 100 and precision == "amp_bf16"
        seen.append((index, index < data.mosaic_until))
        with torch.no_grad():
            net.weight.add_(1 + 2**-30)
        return {
            "epoch": index + 1,
            "training": {"samples_processed": 9, "optimizer_steps": 1},
            "peak_memory": {"device_allocated_peak_bytes": index + 1},
        }

    def predictions(_model, items, *_):
        assert items is val
        scored.append(items)
        return {}

    monkeypatch.setattr(demo, "_local_epoch", epoch)
    monkeypatch.setattr(demo, "build_optimizer", lambda *_: None)
    monkeypatch.setattr(demo, "publish_weights", lambda *_: None)
    monkeypatch.setattr(demo, "_predictions", predictions)
    monkeypatch.setattr(demo, "coco_map", lambda *_: {"map50": 0.5})
    monkeypatch.setattr(demo, "demo_budget", lambda *a, **k: 20)
    raw, _, last, first = demo._fit(
        model,
        {"s2": dataset},
        val,
        tmp_path,
        cfg,
        {"ema_decay": 0.9},
        torch.device("cpu"),
        io.StringIO(),
        0,
        "amp_bf16",
        "L4",
        tmp_path,
        4 * 3600,
    )
    assert seen == [(i, i < 60) for i in range(100)]
    assert raw["weight"].item() == 100 * (1 + 2**-30)
    assert len(scored) == 18
    assert [event["silo"] for event in first] == ["s2", "s2"]
    assert last["round"] == last["round_goal"] == 20
    assert last["n_train"] == {"s2": 9}
    assert last["training_total"] == {"samples_processed": 900, "optimizer_steps": 100}
    assert last["training_peak_memory"] == {"device_allocated_peak_bytes": 100}

import ast
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import e02v2_demo as demo
from training import e02v2_demo_fedavg as fedavg
from training import e02v2_noise, e02v2_rounds
from training.config import config_sha256
from training.data import Item
from training.e02_augment import E02DetectionDataset
from training.e02v2_weights import PIN_FILE, require_pin, reviewed_pin
from training.evaluate import Detections
from training.hashing import pretty_json_bytes, sha256_bytes, sha256_file
from training.store import publish_bytes


def _val():
    return [Item("v", "v.jpg", 640, 640, "s1", "val", "g", False, ((0, 10, 10, 16, 16),))]


@pytest.fixture
def approved(tmp_path, monkeypatch):
    folder = tmp_path / "approvals"
    folder.mkdir()
    blob = pretty_json_bytes(
        {
            "subset_id": demo.SUBSET,
            "complete_sha256": demo.COMPLETE,
            "allowed_splits": ["train", "val"],
        }
    )
    (folder / demo.APPROVAL).write_bytes(blob)
    monkeypatch.setattr(demo, "APPROVAL_SHA256", sha256_bytes(blob))
    return tmp_path


@pytest.mark.parametrize("split", ["test", "R0", "r0", "holdout", "final_holdout", "holdout_v2"])
def test_scope_blocks_other_splits_before_the_approval_path_is_opened(tmp_path, split):
    with pytest.raises(PermissionError, match="train and val exclusively"):
        demo.require_demo_approval(tmp_path, ("train", split))


def test_approval_and_pin_checks(approved):
    assert demo.require_demo_approval(approved).name == demo.APPROVAL
    asset = approved / "weights.pt"
    asset.write_bytes(b"synthetic")
    receipt = {"sha256": sha256_file(asset), "bytes": asset.stat().st_size}
    pin_path = approved / "approvals" / PIN_FILE
    pin_path.write_bytes(pretty_json_bytes({"yolo11s": receipt}))
    publish_bytes(pretty_json_bytes(receipt), approved / "e02v2/status", "pretrained_yolo11s.json")
    assert reviewed_pin(approved, "yolo11s") == require_pin(approved, asset, "yolo11s")
    pin_path.write_bytes(pretty_json_bytes({"yolo11s": receipt | {"bytes": 1}}))
    with pytest.raises(ValueError, match="first-download receipt"):
        reviewed_pin(approved, "yolo11s")
    (approved / "approvals" / demo.APPROVAL).write_text("{}")
    with pytest.raises(PermissionError, match="approval checksum"):
        demo.require_demo_approval(approved)


def test_staging_requests_train_and_val_only(approved, monkeypatch):
    train = Item("t", "t.jpg", 640, 640, "s1", "train", "g", True, ())
    test = Item("secret", "no", 640, 640, "s1", "test", "g", True, ())
    opened = []

    def stage(_w, _v, _s, _a, _c, splits, *, reuse):
        assert reuse
        opened.extend(splits)
        return approved

    monkeypatch.setattr(demo, "stage_splits", stage)
    monkeypatch.setattr(
        demo, "load_index", lambda *_: SimpleNamespace(items=[train, *_val(), test])
    )
    monkeypatch.setattr(demo, "_read_rows", lambda *_: [])
    monkeypatch.setattr(demo, "local_cache_dir", lambda *_: None)
    cached = []
    monkeypatch.setattr(demo, "RGBCache", lambda root, imgsz, *a, **k: cached.append(imgsz))
    monkeypatch.setattr(demo, "FieldNoiseDataset", lambda train, *_: train)
    profile = {"calibration": {}}
    train_loaded, val, _ = demo._prepare(
        approved,
        approved / "vm",
        SimpleNamespace(
            data=SimpleNamespace(scheme="noniid"), model=SimpleNamespace(imgsz=(960, 960))
        ),
        demo.require_demo_approval(approved),
        profile,
    )
    assert opened == ["train", "val"] and train_loaded == [train] and val == _val()
    assert cached == [(960, 960)]
    with pytest.raises(PermissionError, match="only approved validation"):
        demo._predictions(None, [test], approved, None, None)


@pytest.mark.parametrize(
    ("raw_wins", "representative"), [(False, None), (True, None), (True, "ema")]
)
def test_same_val_threshold_counts_and_exclusive_publication(
    approved,
    monkeypatch,
    raw_wins,
    representative,
):
    vm = approved / "vm"
    monkeypatch.setattr(demo, "require_pin", lambda *_: ("a" * 64, 8))
    monkeypatch.setattr(demo, "local_cache_dir", lambda *_: vm / "cache")
    monkeypatch.setattr(
        demo, "_require_gpu", lambda: (torch.device("cpu"), "NVIDIA L4 synthetic", "l4")
    )
    monkeypatch.setattr(demo, "_prepare", lambda *a: (["train"], _val(), approved))
    monkeypatch.setattr(demo, "build_model", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(demo, "transfer_backbone", lambda *a, **k: None)

    def fit(
        model, _data, _val, _root, cfg, _profile, _device, log, _begin, _output, limit, precision
    ):
        assert cfg.budget.batch_size == 16 and cfg.runtime.num_workers == 8
        assert cfg.loss.box == 7.5
        assert cfg.seed == 0
        assert (cfg.augment.scale_min, cfg.augment.scale_max) == (0.5, 1.5)
        assert limit == 3.5 * 3600
        assert (cfg.model.arch, tuple(cfg.model.imgsz), precision) == (
            "yolo11s",
            (640, 640),
            "fp32",
        )
        log.write('{"epoch": 1}\n')
        with torch.no_grad():
            model.weight.fill_(1)
        return model.state_dict() | {"weight": torch.zeros(1, 1)}, {"epoch": 100}

    monkeypatch.setattr(demo, "_fit", fit)
    pred = Detections(
        np.array([[10, 10, 26, 26], [70, 70, 80, 80]]), np.array([0.6, 0.3]), np.array([0, 0])
    )
    empty = Detections(np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))
    monkeypatch.setattr(
        demo,
        "_predictions",
        lambda model, *a: {"v": empty if raw_wins and not model.weight.item() else pred},
    )
    monkeypatch.setattr(demo, "_baseline", lambda *a: (None, "missing"))
    if representative:
        approval = approved / "approvals" / demo.PILOT_APPROVAL
        approval.write_bytes(
            pretty_json_bytes(
                {
                    "campaign": demo.CAMPAIGN,
                    "phase": "pilot",
                    "subset_complete": demo.COMPLETE,
                    "representative_weights": representative,
                }
            )
        )
        approval_sha = sha256_file(approval)
        with pytest.raises(PermissionError, match="checksum"):
            demo.run_demo(approved, vm, Path.cwd(), "test", policy_approval_sha256="0" * 64)
    else:
        approval_sha = None
    pub = demo.run_demo(approved, vm, Path.cwd(), "test", policy_approval_sha256=approval_sha)
    report = json.loads(pub.path.read_bytes())
    assert pub.path.parent == approved / "e02v2/demo_interim/a"
    assert report["run_tag"] == "a"
    assert report["precision"] == report["precision_arg"] == "fp32"
    assert "loss_box" not in report
    assert "scale_min" not in report
    assert "seed" not in report
    assert (report["mosaic"], report["mosaic_off_epochs"]) == (1.0, 10)
    assert report["time_limit_hours"] == 3.5 and report["num_workers"] == 8
    assert (report["arch"], report["input_wh"], report["precision"]) == (
        "yolo11s",
        [640, 640],
        "fp32",
    )
    assert report["checkpoint"]["arch_yaml"] == "yolo11s.yaml"
    assert report["checkpoint"]["input_wh"] == [640, 640]
    assert report["epochs_done"] == 100
    last = json.loads((pub.path.parent / "epochs.jsonl").read_text().splitlines()[-1])
    assert last["raw_val_map50"] == report["by_checkpoint"]["raw"]["val"]["map50"]
    assert report.get("representative_weights") == representative
    selected = representative or ("raw" if raw_wins else "ema")
    assert report["selected_checkpoint"] == f"demo_last_{selected}.pt"
    assert report["val"] == report["by_checkpoint"][selected]["val"]
    raw = report["by_checkpoint"]["raw"]["val"]
    assert raw["operating"]["0.25"]["fp"] == 1
    assert raw["operating"]["0.5"]["tp"] == 1
    assert raw["operating"]["0.7"]["fn"] == 1
    assert raw["selected_conf"] == 0.5
    assert report["scratch_same_val"]["e01_fedavg_seed0"] is None
    assert report["checkpoint"]["aihub_ids_in_output_order"] == [302, 303]
    assert set(report["by_checkpoint"]) == {"raw", "ema"}
    for kind, value in (("raw", 1), ("ema", 0)):
        entry = report["checkpoints"][kind]
        ckpt = pub.path.parent / entry["path"]
        assert sha256_file(ckpt) == entry["sha256"]
        state = torch.load(ckpt, weights_only=True)
        assert set(state) == {"weight", "bias"} and state["weight"].item() == value
        assert report["by_checkpoint"][kind]["scratch"]["operating"]["0.5"]["tp"] == (
            0 if raw_wins and kind == "ema" else 1
        )
    with pytest.raises(FileExistsError, match="already exist"):
        demo.run_demo(approved, vm, Path.cwd(), "test")
    assert sha256_file(pub.path) == pub.sha256
    new = pub.path.parent.with_name("b2")
    new.mkdir()
    assert demo.demo_output(approved, "demo_interim", "b2") == new
    (new / "unexpected").touch()
    with pytest.raises(FileExistsError, match="choose a new run tag"):
        demo.demo_output(approved, "demo_interim", "b2")


@pytest.mark.parametrize("tag", ["", "../a", "A", "a_1", "한글", "a\n"])
def test_run_tag_rejects_non_ascii_path_components(tmp_path, tag):
    with pytest.raises(ValueError, match="lowercase ASCII"):
        demo.demo_output(tmp_path, "demo_interim", tag)


@pytest.mark.parametrize(("mosaic", "off"), [(1.0, 10), (0.35, 13), (1.0, 0), (0.0, 0)])
def test_fit_saves_pairs_and_logs_the_replanned_mosaic_window(tmp_path, monkeypatch, mosaic, off):
    cfg = demo.load_config(
        [Path("configs/train/base.yaml"), Path("configs/train/e02_v1.yaml")],
        demo.demo_mosaic_overrides(mosaic, off, demo.PLAN),
    )
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(demo, "demo_budget", lambda *a, **k: 21)
    monkeypatch.setattr(demo, "_predictions", lambda *a: {})
    monkeypatch.setattr(demo, "coco_map", lambda *a: {"map50": 0})
    active = []

    def train(model, *, counters, **kwargs):
        counters.optimizer_steps += 1
        epoch = kwargs["epochs"][0]
        dataset = kwargs["loader_for_epoch"].args[0]
        active.append(mosaic > 0 and epoch < dataset.mosaic_until)
        with torch.no_grad():
            model.weight.fill_(kwargs["epochs"][0] + 1)

    monkeypatch.setattr(demo, "train_epochs", train)
    profile = {"ema_decay": 0.9}
    log = io.StringIO()
    _, last = demo._fit(
        model,
        SimpleNamespace(),
        _val(),
        tmp_path,
        cfg,
        profile,
        torch.device("cpu"),
        log,
        time.perf_counter(),
        tmp_path,
        3600,
    )
    rows = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [row["epoch"] for row in rows if row["raw_val_map50"] is not None] == [5, 10, 15, 20]
    assert last["epoch"] == 21
    assert (
        [row["mosaic_on"] for row in [*rows, last]]
        == active
        == [mosaic > 0 and epoch < 21 - off for epoch in range(21)]
    )
    snapshots = tmp_path / "snapshots"
    assert {f.name for f in snapshots.glob("*.pt")} == {
        f"epoch_{epoch:04d}_{kind}.pt" for epoch in (10, 20) for kind in ("raw", "ema")
    }
    for epoch in (10, 20):
        raw = torch.load(snapshots / f"epoch_{epoch:04d}_raw.pt", weights_only=True)
        ema = torch.load(snapshots / f"epoch_{epoch:04d}_ema.pt", weights_only=True)
        assert raw["weight"].item() == epoch and ema["weight"].item() < epoch
    with pytest.raises(FileExistsError, match="already exist"):
        demo.publish_weights(snapshots, "epoch_0020", raw, ema)


def test_budget_reserves_final_scores():
    # Probe: 5 x 64 seconds training + 140 seconds validation. Startup: 200 more.
    kwargs = {"cadence": 5, "planned": 100, "val_passes": 1}
    assert demo.demo_budget(12600, 660, 460, 140, **kwargs) == 100
    assert demo.demo_budget(7200, 660, 460, 140, **kwargs) == 65
    with pytest.raises(ValueError, match="two more training blocks"):
        demo.demo_budget(2100, 660, 460, 140, **kwargs)
    with pytest.raises(ValueError, match="positive finite"):
        demo.demo_limits(float("inf"), 8)
    with pytest.raises(ValueError, match="nonnegative integer"):
        demo.demo_limits(2, -1)


@pytest.mark.parametrize(
    ("mosaic", "off"),
    [(-0.1, 10), (1.1, 10), (float("nan"), 10), (0.5, -1), (0.5, 101), (0.5, 1.5)],
)
def test_invalid_mosaic_parameters(mosaic, off):
    with pytest.raises(ValueError, match="Mosaic"):
        demo.demo_mosaic_overrides(mosaic, off, 100)


def test_replan_cannot_change_a_mosaic_schedule_already_used():
    augment = SimpleNamespace(mosaic=0.5, mosaic_off_epochs=17)
    assert demo.replanned_mosaic_until(augment, 22, 5, 83) == 5
    for goal in (16, 21):
        with pytest.raises(ValueError, match="mosaic-off window"):
            demo.replanned_mosaic_until(augment, goal, 5, 83)


@pytest.mark.parametrize("main", [demo.main, fedavg.main])
@pytest.mark.parametrize("action", ["plan", "run"])
def test_cli_rejects_out_of_range_mosaic_before_opening_inputs(main, action, capsys):
    args = [
        action,
        "--work",
        "missing",
        "--vm",
        "missing",
        "--code",
        "missing",
        "--commit",
        "synthetic",
        "--mosaic-off-epochs",
        "101",
    ]
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    assert exit_info.value.code == 1
    assert "Mosaic-off epochs" in capsys.readouterr().err


@pytest.mark.parametrize("main", [demo.main, fedavg.main])
@pytest.mark.parametrize("action", ["plan", "run"])
@pytest.mark.parametrize("loss_box", ["0", "-2", "nan", "inf"])
def test_cli_rejects_invalid_box_weight_before_opening_inputs(main, action, loss_box, capsys):
    args = [
        action,
        "--work",
        "missing",
        "--vm",
        "missing",
        "--code",
        "missing",
        "--commit",
        "synthetic",
        "--loss-box",
        loss_box,
    ]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1 and "Box loss weight" in capsys.readouterr().err


@pytest.mark.parametrize("main", [demo.main, fedavg.main])
@pytest.mark.parametrize("action", ["plan", "run"])
@pytest.mark.parametrize("scale_min", ["0", "-0.1", "nan", "inf", "1.501"])
def test_cli_rejects_invalid_scale_before_opening_inputs(main, action, scale_min, capsys):
    args = [
        action,
        "--work",
        "absent",
        "--vm",
        "absent",
        "--code",
        ".",
        "--commit",
        "synthetic",
        "--scale-min",
        scale_min,
    ]
    with pytest.raises(SystemExit) as exc:
        main(args)
    message = capsys.readouterr().err
    assert exc.value.code == 1
    assert (
        "Minimum geometry scale" if scale_min != "1.501" else "scale_min ≤ scale_max"
    ) in message


def test_opt_in_scale_changes_only_lower_bound_and_keeps_a_short_box_at_the_endpoint(monkeypatch):
    code = Path.cwd()
    configs = [code / name for name in demo.DEMO_CONFIG_FILES]
    baseline = demo.load_config(configs)
    default = demo.load_config(configs, demo.demo_scale_override(code, None))
    adjusted = demo.load_config(configs, demo.demo_scale_override(code, 0.75))
    expected = baseline.model_dump(mode="json")
    expected["augment"]["scale_min"] = 0.75
    assert adjusted.model_dump(mode="json") == expected
    assert config_sha256(baseline) == config_sha256(default) != config_sha256(adjusted)

    thin = Item(
        "synthetic", "unused.png", 640, 640, "s1", "train", "g", False, ((0, 100, 100, 30, 3),)
    )
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(E02DetectionDataset, "_source", lambda *args: image)
    rng = SimpleNamespace(uniform=lambda low, high: low, integers=lambda low, high: 0)
    before = E02DetectionDataset(code, [thin], default)
    after = E02DetectionDataset(code, [thin], adjusted)
    clipped, _ = before._tile(image.copy(), 0, rng)
    preserved, classes = after._tile(image.copy(), 0, rng)
    assert len(clipped) == 0
    assert preserved[0, 3] - preserved[0, 1] == pytest.approx(2.25)
    assert classes.tolist() == [[0.0]]


@pytest.mark.parametrize("main", [demo.main, fedavg.main])
@pytest.mark.parametrize("action", ["plan", "run"])
@pytest.mark.parametrize("seed", ["-1", str(2**64)])
def test_cli_rejects_out_of_range_seed_before_opening_inputs(main, action, seed, capsys):
    args = [action, "--work", "absent", "--vm", "absent", "--code", "absent", "--commit", "test"]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--seed", seed])
    assert exc.value.code == 1 and "Training seed" in capsys.readouterr().err


@pytest.mark.parametrize(("module", "run_name"), [(demo, "run_demo"), (fedavg, "run_demo_fedavg")])
def test_cli_passes_the_seed_to_the_selected_demo(module, run_name, monkeypatch):
    seen = []
    monkeypatch.setattr(
        module, run_name, lambda *a, **kw: seen.append(kw["seed"]) or SimpleNamespace(sha256="a")
    )
    args = ["run", "--work", ".", "--vm", ".", "--code", ".", "--commit", "test"]
    module.main(args)
    module.main([*args, "--seed", "1"])
    assert seen == [None, 1]


def test_explicit_seed_only_changes_config_seed_and_rotates_training_draws(monkeypatch):
    configs = [Path(name) for name in demo.DEMO_CONFIG_FILES]
    baseline = demo.load_config(configs)
    omitted = demo.load_config(configs, demo.demo_seed_override(None))
    explicit_zero = demo.load_config(configs, demo.demo_seed_override(0))
    explicit_one = demo.load_config(configs, demo.demo_seed_override(1))
    assert config_sha256(omitted) == config_sha256(explicit_zero) == config_sha256(baseline)
    assert explicit_one.model_dump() == baseline.model_dump() | {"seed": 1}
    items = [
        Item(str(i), "unused.jpg", 640, 640, "s1", "train", str(i), True, ()) for i in range(20)
    ]
    cache = SimpleNamespace(root=Path.cwd())
    empty = torch.zeros((0, 4))
    seen = []

    def sample(_dataset, key):
        seen.append(key)
        return {"img": torch.zeros((3, 1, 1)), "bboxes": empty, "cls": torch.zeros((0, 1))}

    monkeypatch.setattr(e02v2_noise.V2DetectionDataset, "__getitem__", sample)
    monkeypatch.setattr(e02v2_noise, "plan_noise", lambda *a: ())
    monkeypatch.setattr(
        e02v2_rounds,
        "DataLoader",
        lambda dataset, *, sampler, **kw: [{"order": sampler, "field_dropped_boxes": {}}],
    )

    def read(cfg):
        dataset = e02v2_noise.FieldNoiseDataset(items, cfg, cache, {}, {})
        order = next(iter(demo.epoch_loader(dataset, cfg, torch.device("cpu"), {}, 0)))["order"]
        dataset[0, 0, 0]
        return [index for index, _, _ in order], seen[-1]

    old_order, old_draw = read(omitted)
    new_order, new_draw = read(explicit_one)
    assert (new_order, new_draw) == read(explicit_one)
    assert new_order != old_order and set(new_order) == set(old_order)
    assert new_draw != old_draw and (new_draw[0], new_draw[2]) == (old_draw[0], old_draw[2])


def test_larger_model_and_input_reach_config_weights_cache_and_report(approved, monkeypatch):
    vm = approved / "vm"
    pins = []
    monkeypatch.setattr(
        demo, "require_pin", lambda _w, f, arch: pins.append((f.name, arch)) or ("a" * 64, 8)
    )
    monkeypatch.setattr(demo, "local_cache_dir", lambda *_: vm / "cache")
    monkeypatch.setattr(
        demo, "_require_gpu", lambda: (torch.device("cpu"), "NVIDIA L4 synthetic", "l4")
    )
    monkeypatch.setattr(demo, "_prepare", lambda *a: (["train"], _val(), approved))
    built, losses = [], []

    def build(arch, _nc, loss, **kwargs):
        built.append(arch)
        losses.append(loss)
        assert torch.initial_seed() == 1
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(demo, "build_model", build)
    monkeypatch.setattr(
        demo, "transfer_backbone", lambda *a, approved_asset: built.append(approved_asset)
    )
    seen = {}

    def fit(model, *a, precision):
        seen.update(cfg=a[3], precision=precision)
        a[6].write('{"epoch": 1}\n')
        return model.state_dict(), {"epoch": 100}

    monkeypatch.setattr(demo, "_fit", fit)
    sizes = []
    empty = Detections(np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))

    def predict(model, items, *, root, imgsz, posts, device, batch_size):
        sizes.append(imgsz)
        return [{it.image_key: empty for it in items}]

    monkeypatch.setattr(demo, "predict", predict)
    monkeypatch.setattr(demo, "_baseline", lambda *a: (None, "missing"))
    pub = demo.run_demo(
        approved,
        vm,
        Path.cwd(),
        "test",
        "c",
        arch="yolo11m",
        side=960,
        precision="amp_bf16",
        mosaic=0.25,
        mosaic_off_epochs=23,
        loss_box=10.0,
        scale_min=0.75,
        seed=1,
    )
    report = json.loads(pub.path.read_bytes())
    assert pins == [("yolo11m.pt", "yolo11m")] and built == ["yolo11m", ("yolo11m", 8)]
    assert (seen["cfg"].model.arch, tuple(seen["cfg"].model.imgsz)) == ("yolo11m", (960, 960))
    assert seen["precision"] == "amp_bf16" and set(sizes) == {(960, 960)}
    assert (report["arch"], report["input_wh"], report["precision"]) == (
        "yolo11m",
        [960, 960],
        "amp_bf16",
    )
    assert report["checkpoint"]["arch_yaml"] == "yolo11m.yaml"
    assert report["precision_arg"] == "amp_bf16"
    assert report["checkpoint"]["input_wh"] == [960, 960]
    assert (seen["cfg"].e02_augment.mosaic, seen["cfg"].e02_augment.mosaic_off_epochs) == (0.25, 23)
    assert (report["mosaic"], report["mosaic_off_epochs"]) == (0.25, 23)
    assert report["loss_box"] == 10.0
    assert report["seed"] == seen["cfg"].seed == 1
    assert report["scale_min"] == 0.75
    assert (seen["cfg"].augment.scale_min, seen["cfg"].augment.scale_max) == (0.75, 1.5)
    assert losses == [seen["cfg"].loss]
    assert losses[0].model_dump() == {"box": 10.0, "cls": 0.5, "dfl": 1.5}
    for bad in ({"arch": "yolo11n"}, {"side": 800}, {"precision": "amp_fp16"}):
        with pytest.raises(ValueError, match="approved architecture"):
            demo.run_demo(approved, vm, Path.cwd(), "test", "d", **bad)

    calls = []
    monkeypatch.setattr(demo, "predict", lambda *a, **k: calls.append(k["imgsz"]) or [{}])
    monkeypatch.setattr(demo, "find_by_sha", lambda *a: None)
    cfg = seen["cfg"]
    assert demo._predictions(None, _val(), approved, cfg, None, demo.INPUT) == {}
    assert calls == [(640, 640)]


def test_notebook_cell_order():
    note = json.loads(Path("training/colab/e02v2_demo_interim.ipynb").read_bytes())
    assert note["metadata"]["colab"]["gpuType"] == "H100"
    code = ["".join(c["source"]) for c in note["cells"][1:]]
    assert code[1].startswith("!pip install") and "drive.mount" in code[2]
    assert "extract_code" in code[3] and '"plan"' in code[4] and 'p["run_tag"]' in code[4]
    assert 'p["time_limit_hours"]' in code[4] and 'p["num_workers"]' in code[4]
    assert 'p["arch"]' in code[4] and 'p["imgsz"]' in code[4] and 'p["precision"]' in code[4]
    assert '"fetch"' in code[5] and 'p["arch"]' in code[5] and '"run"' in code[6]
    assert "training.e02v2_demo_diagnosis" in code[7] and 'p["run_tag"]' in code[7]
    for i, src in enumerate(code):
        if i != 1:
            ast.parse(src)


@pytest.mark.parametrize("name", ["e02v2_demo_interim", "e02v2_demo_fedavg"])
@pytest.mark.parametrize(
    "overrides", [{}, {"mosaic_off_epochs": 0, "mosaic": 0.0, "loss_box": 10.0, "scale_min": 0.75}]
)
def test_notebook_forwards_only_present_demo_options(name, overrides):
    notebook = json.loads(Path(f"training/colab/{name}.ipynb").read_bytes())
    calls = []
    env = {key: "synthetic" for key in ("work", "vm", "code", "commit")}
    env["p"] = {
        "run_tag": "test",
        "time_limit_hours": 3.5,
        "num_workers": 8,
        "arch": "yolo11s",
        "imgsz": 960,
        "precision": "fp32",
    } | overrides
    env["run_module"] = lambda *args: calls.append(args)
    for i in (5, 7):
        exec("".join(notebook["cells"][i]["source"]), env)  # noqa: S102 -- repo cells, stubbed runner
    assert [args[1] for args in calls] == ["plan", "run"]
    for args in calls:
        for key in ("mosaic_off_epochs", "mosaic", "loss_box", "scale_min"):
            flag = "--" + key.replace("_", "-")
            if key in overrides:
                assert args[args.index(flag) + 1] == overrides[key]
            else:
                assert flag not in args

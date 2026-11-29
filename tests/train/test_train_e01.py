from pathlib import Path

import pytest

from training.config import load_config
from training.data import Item, check_normal_fraction
from training.paths import load_approval
from training.run import _index_and_sets

ROOT = Path(__file__).resolve().parents[2]
BASE = str(ROOT / "configs/train/base.yaml")
E01 = {a: str(ROOT / f"configs/train/e01_pilot_{a}.yaml") for a in ("yolo11n", "yolo26n")}
FAKE_SHA = "ab" * 32


@pytest.mark.parametrize("arch", ["yolo11n", "yolo26n"])
def test_e01_refuses_to_load_before_pretrained_approval(arch):
    with pytest.raises(ValueError, match="init_file_sha256"):
        load_config([BASE, E01[arch]])


@pytest.mark.parametrize("arch", ["yolo11n", "yolo26n"])
def test_e01_keeps_base_recipe_and_isolates_eval_assets(arch):
    base = load_config([BASE])
    cfg = load_config([BASE, E01[arch]], [f"model.init_file_sha256={FAKE_SHA}"])
    assert (cfg.experiment, cfg.arm, cfg.seed, cfg.model.arch) == ("E01", "pooled", 0, arch)
    assert cfg.model.init == "file" and cfg.model.imgsz == (640, 640)
    for section in ("optim", "augment", "loss", "eval", "data"):
        assert getattr(cfg, section) == getattr(base, section), section  # 레시피는 base.yaml 한 곳
    assert cfg.runtime.device == "cuda"
    # test · 공통 보류는 학습 경로에서 열지 않는다 — 최종 평가 규칙은 test_train_final_eval(이전 검토)


def test_e01_candidates_share_budget_and_recipe():
    over = [f"model.init_file_sha256={FAKE_SHA}"]
    a, b = (load_config([BASE, E01[x]], over) for x in ("yolo11n", "yolo26n"))
    assert a.model_dump(exclude={"model"}) == b.model_dump(exclude={"model"})
    assert not b.model.export_shape_confirmed


def _approved_root(tmp_path):
    root = tmp_path / "real"
    root.mkdir()
    (root / "COMPLETE").write_text("c" * 64 + "\n")
    approval = tmp_path / "approval.yaml"
    approval.write_text(
        "subset_id: 'sub-1'\ncomplete_sha256: '" + "c" * 64 + "'\napproved_by: 'operator'\n"
        "approved_at: '2026-10-24T12:00:00+09:00'\nref: 'docs/REPRODUCIBILITY.md'\n"
    )
    load_approval(approval)
    return root, approval


def test_yolo26n_real_data_needs_export_confirmation(tmp_path, imported_subset):
    """게이트 Important 3: 승인 경로에서는 거부, 합성 smoke 는 허용."""
    over = [f"model.init_file_sha256={FAKE_SHA}"]
    cfg = load_config([BASE, E01["yolo26n"]], over)
    root, approval = _approved_root(tmp_path)
    with pytest.raises(ValueError, match="Important 3"):
        _index_and_sets(cfg, root, approval)
    smoke = load_config([BASE, E01["yolo26n"]], [*over, "model.imgsz=[64,64]"])
    kind, _, val_sets = _index_and_sets(smoke, imported_subset.root, None)
    assert kind == "synthetic" and set(val_sets) == {"s1", "s2", "s3"}


# ---- E01 v1(평가 계약 v1 · 실행 조건) ------------------------------------------------

V1 = str(ROOT / "configs/train/e01_v1.yaml")
ARMS = {a: str(ROOT / f"configs/train/e01_{a}.yaml") for a in ("local", "pooled", "fedavg")}


def _v1(arm, seed, silo=None):
    over = [f"seed={seed}"] + ([f"local_silo={silo}"] if silo else [])
    return load_config([BASE, V1, ARMS[arm]], over)


def _v1_all():
    for seed in (0, 1, 2):
        for silo in ("s1", "s2", "s3"):
            yield _v1("local", seed, silo)
        yield _v1("pooled", seed)
        yield _v1("fedavg", seed)


def test_e01_v1_grid_matches_contract():
    from training.model import APPROVED_PRETRAINED

    cfgs = list(_v1_all())
    assert len(cfgs) == 15  # (Local × 3 + Pooled + FedAvg) × 시드 3
    base = load_config([BASE])
    for c in cfgs:
        assert c.experiment == "E01"
        assert (c.model.arch, c.model.nc, c.model.init) == ("yolo11n", 1, "file")
        assert APPROVED_PRETRAINED[c.model.init_file_sha256][0] == "yolo11n"
        assert c.data.det_classes == (302,)
        assert c.budget.local_epochs * c.budget.rounds == 100  # E×R 동등
        e = c.eval
        assert (e.conf_deploy, e.nms_iou, e.max_det_eval, e.max_det_deploy, e.match_iou) == (
            0.25,
            0.7,
            300,
            300,
            0.5,
        )
        assert e.report_checkpoint == "last"
        for section in ("optim", "augment", "loss"):
            assert getattr(c, section) == getattr(base, section), section
    fed = [c for c in cfgs if c.arm == "fedavg"]
    assert all((c.budget.local_epochs, c.budget.rounds) == (5, 20) for c in fed)
    rest = [c for c in cfgs if c.arm != "fedavg"]
    assert all(
        (c.budget.local_epochs, c.budget.rounds) == (1, 100) for c in rest
    )  # 에포크마다 체크포인트


def test_e01_v1_arms_differ_only_in_arm_silo_and_budget_split():
    ignore = {"arm": True, "local_silo": True, "budget": {"local_epochs", "rounds"}}
    for seed in (0, 1, 2):
        dumps = [
            c.model_dump(exclude=ignore)
            for c in (_v1("local", seed, "s2"), _v1("pooled", seed), _v1("fedavg", seed))
        ]
        assert dumps[0] == dumps[1] == dumps[2]


REAL_W = Path.home() / "nova508_data/weights/yolo11n.pt"


@pytest.mark.skipif(not REAL_W.is_file(), reason="승인 가중치 파일이 이 기기에 없다")
def test_e01_v1_local_smoke_with_approved_weights(tmp_path, no_network):
    """합성 입력 · 64 px · 1 라운드로 E01 v1 경로(승인 가중치 이식 → 학습 → last 보고)가 막힘없이 도는지."""
    import json

    from train_fixtures import DET_AIHUB, make_synthetic_subset

    from training.importer import import_subset
    from training.run import run_training

    sub = make_synthetic_subset(tmp_path / "s", dets=(DET_AIHUB.index(302),))
    imp = import_subset(sub["root"], tmp_path / "imp")

    cfg = load_config(
        [BASE, V1, ARMS["local"]],
        [
            "seed=0",
            "local_silo=s1",
            "model.imgsz=[64,64]",
            "budget.rounds=1",
            "budget.batch_size=4",
            "runtime.device=cpu",
            "runtime.num_workers=0",
        ],
    )
    out = run_training(
        cfg,
        data_root=imp.root,
        work=tmp_path / "w",
        run_id="e01-smoke",
        init_file=REAL_W,
    )
    res = json.loads(out.result_path.read_text())
    assert res["inputs"]["init"]["source_format"] == "ultralytics_checkpoint"
    assert res["inputs"]["init"]["transferred"] == 378
    assert res["selection"]["report"] == "last" and res["arch"] == "yolo11n"
    assert res["inputs"]["det_classes"] == [302]
    assert "contract" in res["evaluation"]["val_per_round"][0]["per_silo"]["s1"]


# ---- E01-lite(실행 조건, Mac MPS) ---------------------------------------------------------

LITE, LITE_FED = (str(ROOT / f"configs/train/{n}.yaml") for n in ("e01_lite", "e01_lite_fedavg"))


def _lite(arm, silo=None):
    files = [BASE, V1, ARMS[arm], LITE] + ([LITE_FED] if arm == "fedavg" else [])
    return load_config(files, [f"local_silo={silo}"] if silo else [])


def test_e01_lite_grid_keeps_v1_contract_and_equal_exposure():
    cfgs = [_lite("local", s) for s in ("s1", "s2", "s3")] + [_lite("pooled"), _lite("fedavg")]
    for c in cfgs:
        assert c.seed == 0 and c.runtime.device == "mps"
        assert c.budget.local_epochs * c.budget.rounds == 50
        v1 = _v1(c.arm, 0, c.local_silo)
        assert c.model == v1.model and c.eval == v1.eval and c.data == v1.data and c.io == v1.io
        for section in ("optim", "augment", "loss"):
            assert getattr(c, section) == getattr(v1, section)
    assert (cfgs[-1].budget.local_epochs, cfgs[-1].budget.rounds) == (5, 10)


# 데이터 모듈 구현 규약 의 lite train 칸(정상, 스크래치) — 조립 전 수, 조립 meta counts 가 정본
LITE_TRAIN = {"s1": (135, 292), "s2": (127, 231), "s3": (38, 60)}


def _items(n_normal, n_scratch):
    return [
        Item(f"k{i}", "", 1, 1, "s", "train", "g", i < n_normal, ())
        for i in range(n_normal + n_scratch)
    ]


def test_e01_lite_silo_normal_fractions_fit_cap():
    """s1 0.316 · s2 0.355 · s3 0.388 ≤ 상한 0.40(실행 조건) — 모든 lite 설정에서 같은 상한."""
    caps = {
        c.data.max_normal_fraction for c in [_lite("local", "s1"), _lite("pooled"), _lite("fedavg")]
    }
    assert caps == {0.40}
    for n_normal, n_scratch in LITE_TRAIN.values():
        check_normal_fraction(_items(n_normal, n_scratch), 0.40)
    # s3 여유: 스크래치가 조립 때 4장 이상 빠지면(EXIF · 크기 제외) 38/94 = 0.404 → 실행 시작에서 거부
    check_normal_fraction(_items(38, 57), 0.40)
    with pytest.raises(ValueError, match="상한"):
        check_normal_fraction(_items(38, 56), 0.40)


@pytest.mark.skipif(not __import__("torch").backends.mps.is_available(), reason="MPS 없는 기기")
def test_e01_lite_local_runs_on_mps(tmp_path):
    """MPS 장치로 학습 · val(계약 채점) · 기록이 막힘없이 도는지(64 px · 1 라운드, 랜덤 초기화)."""
    import json

    from train_fixtures import DET_AIHUB, make_synthetic_subset

    from training.importer import import_subset
    from training.run import run_training

    sub = make_synthetic_subset(tmp_path / "s", dets=(DET_AIHUB.index(302),))
    imp = import_subset(sub["root"], tmp_path / "imp")
    cfg = load_config(
        [BASE, V1, ARMS["local"], LITE],
        [
            "local_silo=s1",
            "model.imgsz=[64,64]",
            "budget.rounds=1",
            "budget.batch_size=4",
            "runtime.num_workers=0",
            "model.init=random",
            "model.init_file_sha256=null",
        ],
    )
    out = run_training(cfg, data_root=imp.root, work=tmp_path / "w", run_id="lite-mps")
    res = json.loads(out.result_path.read_text())
    assert res["runtime"]["device"] == "mps" and res["selection"]["report"] == "last"
    assert res["budget"]["peak_memory_by_round"][0]["device_method"] == "step_sampled"
    assert "contract" in res["evaluation"]["val_per_round"][0]["per_silo"]["s1"]

import json
from pathlib import Path

import pytest
from train_fixtures import DET_AIHUB, make_synthetic_subset

from fl.client_app import ClientEnv
from training.config import load_config
from training.data import load_index
from training.importer import import_subset
from training.run import run_training

ROOT = Path(__file__).resolve().parents[2]
BASE = str(ROOT / "configs/train/base.yaml")
SMOKE = str(ROOT / "configs/train/smoke_synthetic.yaml")
SCRATCH = str(ROOT / "configs/train/scratch_nc1.yaml")
SCRATCH_DET = DET_AIHUB.index(302)


def test_scratch_overlay_config():
    cfg = load_config([BASE, SMOKE, SCRATCH])
    assert cfg.model.nc == 1 and cfg.data.det_classes == (302,)
    with pytest.raises(ValueError, match="det_classes"):
        load_config([BASE, SMOKE, SCRATCH], ["model.nc=8"])
    with pytest.raises(ValueError, match="det_classes"):
        load_config([BASE, SMOKE], ["data.det_classes=[302,302]", "model.nc=2"])
    assert load_config([BASE]).data.det_classes is None  # 기본은 서브셋 클래스 매핑 그대로


def test_class_selection_remaps_and_excludes_other_classes(imported_subset):
    full = load_index(imported_subset.root, "noniid")
    sel = load_index(imported_subset.root, "noniid", det_classes=(302,))
    assert sel.class_map.det_aihub_ids == (302,) and sel.class_map.nc == 1
    assert sel.class_map.version == f"{full.class_map.version}+select[302]"
    assert sel.class_map.digest == full.class_map.digest
    keep = [it for it in full.items if it.is_normal or {b[0] for b in it.boxes} == {SCRATCH_DET}]
    assert [it.image_key for it in sel.items] == [it.image_key for it in keep]
    assert all(b[0] == 0 for it in sel.items for b in it.boxes)
    assert sum(it.is_normal for it in sel.items) == sum(it.is_normal for it in full.items)
    assert sel.n_excluded_other_class == len(full.items) - len(keep) > 0
    assert full.n_excluded_other_class == 0


def test_unknown_selected_class_is_rejected(imported_subset):
    with pytest.raises(ValueError, match="999"):
        load_index(imported_subset.root, "noniid", det_classes=(999,))


def test_scratch_nc1_pooled_smoke_and_fl_client_index(tmp_path):
    sub = make_synthetic_subset(tmp_path / "s", dets=(SCRATCH_DET,))  # 결함 = 스크래치만 + 정상
    imp = import_subset(sub["root"], tmp_path / "imp")
    cfg = load_config([BASE, SMOKE, SCRATCH])
    out = run_training(cfg, data_root=imp.root, work=tmp_path / "w", run_id="scr")
    assert out.status == "complete" and out.rounds_done == 2
    res = json.loads(out.result_path.read_text())
    assert res["inputs"]["class_map_version"].endswith("+select[302]")
    m = json.loads((tmp_path / "w/runs/scr/metrics_round_0002.json").read_text())
    for silo_metrics in m["val"]["per_silo"].values():
        assert len(silo_metrics["map50_95_per_class"]) == 1
    spec = {
        "configs": [BASE, SMOKE, SCRATCH],
        "overrides": ["arm=fedavg"],
        "data_root": str(imp.root),
    }
    assert ClientEnv(spec).get().index.class_map.nc == 1  # FedAvg 클라이언트도 같은 선택

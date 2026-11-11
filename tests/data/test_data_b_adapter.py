"""서브셋 → 학습 입력 형식 어댑터.

학습 모듈은 classes.yaml · 상자 행별 det_index · aihub_id · bbox_xywh 를 요구한다. 어댑터는 정본 aihub_id 와
과제 안 det_index 를 구분해 그 파일을 쓰고 다시 봉인한다. 통합 시험은 학습 코드를 고치지 않고 import 한다
(학습 패키지가 없으면 건너뛴다 — 브랜치 단독 실행 때 `NOVA508_B_ROOT` 로 학습 워크트리를 가리킬 수 있다).
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from data.audit import run_label_audit
from data.b_adapter import adapt_for_b
from data.build_subset import build_subset
from data.fixtures import FixtureSpec, make_synthetic_dataset
from data.importer import verify_subset
from data.manifest import write_manifest
from data.split import build_split, load_split_config
from data.subset import SubsetConfig

NOW = datetime(2026, 1, 1)
EIGHT = SubsetConfig(det_train_per_class=20, normal_val_per_split=10, calib_n=10,
                     shard_max_bytes=64 * 1024)
SCRATCH = SubsetConfig(det_classes=(302,), det_train_per_class=20, normal_train_count=0,
                       normal_val_per_split=4, calib_n=5, shard_max_bytes=64 * 1024)


@pytest.fixture(scope="module")
def subsets(tmp_path_factory):
    root = tmp_path_factory.mktemp("adapter")
    make_synthetic_dataset(root / "fx", FixtureSpec(n_ships=80, sessions_per_ship=10,
                                                    make_images=True), seed=13)
    audit = run_label_audit(sorted((root / "fx" / "labels").glob("*.zip")))
    res = build_split(audit.images, load_split_config(), audit_summary=audit.summary)
    write_manifest(res, root / "m", now=NOW, code_commit="x")
    out = {}
    for name, cfg in (("eight", EIGHT), ("scratch", SCRATCH)):
        out[name] = build_subset(root / "m", root / "fx" / "labels", root / "fx" / "images",
                                 root / name, cfg, now=NOW, staging_root=root / f"{name}-st")
    return root, out


def test_adapter_writes_b_files_and_reseals(subsets, tmp_path):
    _, sub = subsets
    out = adapt_for_b(sub["scratch"], tmp_path / "b", synthetic=True)
    verify_subset(out)  # 다시 봉인됐다(데이터 검사기)
    sums = (out / "SHA256SUMS").read_text().splitlines()
    listed = {line.split("  ", 1)[1] for line in sums}
    assert {"classes.yaml", "annotations.jsonl", "subset_images.csv", "meta.json",
            ".nova508_synthetic"} <= listed
    cls = yaml.safe_load((out / "classes.yaml").read_text(encoding="utf-8"))
    assert cls["class_map_version"] == "aihub71447-cmap-v0" and cls["index_space"] == "task"
    assert cls["classes"] == [{"aihub_id": 302, "det_index": 0, "name_en": "scratch",
                               "name_ko": "스크래치"}]
    rows = [json.loads(x) for x in (out / "annotations.jsonl").read_text().splitlines()]
    assert rows and all(set(r) == {"image_key", "det_index", "aihub_id", "bbox_xywh"} for r in rows)
    assert {(r["det_index"], r["aihub_id"]) for r in rows} == {(0, 302)}
    a_rows = [json.loads(x) for x in (out / "annotations_images.jsonl").read_text().splitlines()]
    assert sum(len(r["boxes"]) for r in a_rows) == len(rows)  # 상자 수 보존
    meta = json.loads((out / "meta.json").read_text())
    assert meta["b_adapter"]["source_complete"] == (sub["scratch"] / "COMPLETE").read_text().strip()


def test_eight_class_indices_equal_canonical(subsets, tmp_path):
    _, sub = subsets
    out = adapt_for_b(sub["eight"], tmp_path / "b", synthetic=True)
    cls = yaml.safe_load((out / "classes.yaml").read_text(encoding="utf-8"))
    assert [(c["aihub_id"], c["det_index"]) for c in cls["classes"]] == list(
        zip((202, 203, 204, 205, 206, 301, 302, 303), range(8)))
    assert (out / ".nova508_synthetic").exists()


def test_adapter_is_deterministic_and_refuses_overwrite(subsets, tmp_path):
    _, sub = subsets
    a = adapt_for_b(sub["scratch"], tmp_path / "a", synthetic=True)
    b = adapt_for_b(sub["scratch"], tmp_path / "b", synthetic=True)
    for name in ("SHA256SUMS", "COMPLETE", "classes.yaml", "annotations.jsonl", "meta.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    with pytest.raises(FileExistsError):
        adapt_for_b(sub["scratch"], tmp_path / "a", synthetic=True)


def test_adapter_refuses_unverified_source(subsets, tmp_path):
    import shutil

    from data.importer import SubsetVerificationError

    _, sub = subsets
    copy = tmp_path / "copy"
    shutil.copytree(sub["scratch"], copy)
    (copy / "COMPLETE").unlink()
    with pytest.raises(SubsetVerificationError):
        adapt_for_b(copy, tmp_path / "b", synthetic=True)


# --------------------------------------------------------------------------- 경로 검사


def test_real_mode_is_refused_without_approval_before_any_write(subsets, tmp_path):
    from data.paths import DataPaths, RealDataAccessDenied

    _, sub = subsets
    with pytest.raises(RealDataAccessDenied):
        adapt_for_b(sub["scratch"], tmp_path / "b")  # 합성 선언 없음 = 실데이터 → 승인 없으면 거부
    paths = DataPaths(mode="real", runtime="colab", approval={}, label_root=tmp_path,
                      image_root=tmp_path, work_root=tmp_path)
    with pytest.raises(RealDataAccessDenied):
        adapt_for_b(sub["scratch"], tmp_path / "subsets" / "b", data_paths=paths)
    with pytest.raises(RealDataAccessDenied):  # Drive · 데이터셋 폴더 경로는 읽기 전에 거부
        adapt_for_b(tmp_path / "194.선박 도장 품질 측정 데이터" / "s", tmp_path / "c",
                    synthetic=True, env={}, content_dir=tmp_path / "none")
    assert not any((tmp_path / n).exists() for n in ("b", "c", "subsets"))


def test_synthetic_marker_requires_verified_synthetic_source(subsets, tmp_path):
    import hashlib
    import io
    import shutil
    import tarfile

    _, sub = subsets
    copy = tmp_path / "copy"
    shutil.copytree(sub["scratch"], copy)
    # 라벨 문서 하나에서 SYNTHETIC 표식을 지우고 다시 봉인한다(봉인은 맞지만 합성 출처가 아니다).
    tar = copy / "labels-0000.tar"
    with tarfile.open(tar) as tf:
        members = [(m, tf.extractfile(m).read()) for m in tf.getmembers()]
    m0, d0 = members[0]
    doc = json.loads(d0)
    doc["info"]["description"] = "not synthetic"
    members[0] = (m0, json.dumps(doc, ensure_ascii=False).encode("utf-8"))
    with tarfile.open(tar, "w", format=tarfile.PAX_FORMAT) as tf:
        for m, data in members:
            m.size = len(data)
            tf.addfile(m, io.BytesIO(data))
    lines = (copy / "SHA256SUMS").read_text().splitlines()
    sums = "".join((f"{hashlib.sha256(tar.read_bytes()).hexdigest()}  labels-0000.tar\n"
                    if line.endswith("  labels-0000.tar") else line + "\n") for line in lines)
    (copy / "SHA256SUMS").write_text(sums)
    (copy / "COMPLETE").write_text(hashlib.sha256(sums.encode()).hexdigest() + "\n")
    verify_subset(copy)
    with pytest.raises(ValueError, match="SYNTHETIC"):
        adapt_for_b(copy, tmp_path / "b", synthetic=True)
    assert not (tmp_path / "b").exists()


# --------------------------------------------------------------------------- 학습 통합(코드 수정 없이)


def _b_root():
    env = os.environ.get("NOVA508_B_ROOT")
    if env and env not in sys.path:
        sys.path.insert(0, env)
    pytest.importorskip("training.run", reason="학습 패키지(training) 없음 — 병합 뒤 또는 NOVA508_B_ROOT")
    import training

    return Path(training.__file__).resolve().parent.parent


@pytest.mark.parametrize("name,configs,nc", [
    ("scratch", ("base.yaml", "scratch_nc1.yaml"), 1),
    ("scratch", ("base.yaml",), None),  # 과제 보기 서브셋을 det_classes 없이 읽으면 nc = 1 맵
    ("eight", ("base.yaml",), 8),
])
def test_a_output_passes_b_import_index_and_nc_check(subsets, tmp_path, name, configs, nc):
    b_root = _b_root()
    from training.config import load_config
    from training.data import load_index
    from training.importer import import_subset
    from training.run import _index_and_sets

    _, sub = subsets
    adapted = adapt_for_b(sub[name], tmp_path / "adapted", synthetic=True)
    imported = import_subset(adapted, tmp_path / "imported")
    assert imported.kind == "synthetic" and imported.n_images > 0
    cfg = load_config([b_root / "configs" / "train" / c for c in configs])
    if nc is None:
        cfg = load_config([b_root / "configs" / "train" / c for c in configs],
                          overrides=["model.nc=1"])
        nc = 1
    index = load_index(imported.root, cfg.data.scheme, cfg.data.det_classes)
    assert index.class_map.nc == nc == cfg.model.nc
    kind, index2, val_sets = _index_and_sets(cfg, imported.root, None)  # run.py 의 nc 검사
    assert kind == "synthetic" and index2.class_map.nc == nc and val_sets

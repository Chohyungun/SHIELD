"""합성 전용 E01 fixture. 동결 코드는 git show 바이트를 임시 폴더에서 재사용한다."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import tarfile
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from export.e01_common import digest, json_bytes, new_bytes, new_json
from export.e01_training import PINS, TRAINING_COMMIT, activate


@pytest.fixture(scope="session")
def frozen_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("e01-frozen-code")
    pins = json.loads(PINS.read_text())
    repo = os.environ.get("E01_TRAINING_REPO")
    if not repo:
        pytest.skip("E01_TRAINING_REPO requires a separately supplied frozen training checkout")
    for name, sha in pins["files"].items():
        data = subprocess.check_output(["git", "-C", repo, "show", f"{TRAINING_COMMIT}:{name}"])
        assert digest(data) == sha
        new_bytes(root / name, data)
    new_json(root / "SNAPSHOT.json", pins)
    os.environ.update(YOLO_OFFLINE="1", YOLO_AUTOINSTALL="0",
                      YOLO_CONFIG_DIR=str(root / "yolo-config"))
    activate(root)
    return root


@pytest.fixture(scope="session")
def train_cfg(frozen_root):
    from training.config import load_config

    return load_config([frozen_root / "configs/train/base.yaml",
                        frozen_root / "configs/train/e01_v1.yaml",
                        frozen_root / "configs/train/e01_fedavg.yaml"],
                       ["model.init=random", "seed=0"])


def published(path, data):
    new_bytes(path, data)
    sha = digest(data)
    new_bytes(path.with_name(path.name + ".sha256"), f"{sha}  {path.name}\n".encode())
    new_json(path.with_name(path.name + ".complete.json"),
             {"name": path.name, "size": len(data), "sha256": sha})


@pytest.fixture(scope="session")
def random_state(train_cfg):
    import torch
    from training.model import build_model

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = build_model("yolo11n", 1, train_cfg.loss, 100)
    return model.state_dict()


@pytest.fixture
def checkpoint_factory(tmp_path, train_cfg, random_state):
    from training.checkpoint import checkpoint_bytes, model_state_sha256
    from training.config import config_sha256

    from export.e01_checkpoint import TARGETS

    def make(mutate=None, state=None):
        sd = random_state if state is None else state
        target = TARGETS[0]
        payload = {"schema": "nova508.train.checkpoint/v1", "run_id": target.run_id,
                   "round": 20, "config_sha256": config_sha256(train_cfg),
                   "model_state": sd, "model_state_sha256": model_state_sha256(sd), "inputs": {}}
        if mutate:
            mutate(payload)
        data = checkpoint_bytes(payload)
        directory = tmp_path / str(len(list(tmp_path.iterdir())))
        directory.mkdir()
        ckpt, cfg = directory / target.filename, directory / "config.json"
        published(ckpt, data)
        published(cfg, json_bytes({"config": train_cfg.model_dump(mode="json"),
                                   "config_sha256": config_sha256(train_cfg)}))
        return ckpt, cfg, replace(target, file_sha256=digest(data),
                                  state_sha256=model_state_sha256(sd))
    return make


@pytest.fixture
def subset_factory(tmp_path, frozen_root):
    def make(mutate=None, *, val_counts=(20, 21, 20)):
        root = tmp_path / ("source-" + str(len(list(tmp_path.iterdir()))))
        root.mkdir()
        rows, annotations, images = [], [], {}
        val_silos = [s for s, n in zip(("s1", "s2", "s3"), val_counts) for _ in range(n)]
        for i, split in enumerate(["train"] * 128 + ["val"] * len(val_silos)
                                  + ["test", "holdout"]):
            key = f"synthetic-{i:04d}"
            arr = np.zeros((8, 8, 3), np.uint8)
            arr[:, :, 0] = i % 256
            arr[:, :, 1] = i // 256
            stream = io.BytesIO()
            Image.fromarray(arr).save(stream, format="PNG")
            member = f"images/{key}.png"
            images[member] = stream.getvalue()
            normal = i % 4 == 0
            rows.append({"image_key": key, "width": "8", "height": "8",
                         "category_ids": "101" if normal else "302", "task_det": "1",
                         "quarantine": "", "scheme": "noniid", "split": split,
                         "bucket": ("holdout" if split == "holdout" else
                                    val_silos[i - 128] if split == "val" else f"s{i % 3 + 1}"),
                         "group_id": f"g-{i}", "tar_shard": "images.tar", "tar_member": member,
                         "image_sha256": digest(images[member])})
            if not normal:
                annotations.append({"image_key": key, "det_index": 0, "aihub_id": 302,
                                    "bbox_xywh": [1, 1, 4, 4]})
        excluded = next(r for r in rows if r["split"] == "val" and r["bucket"] == "s2")
        rows[-2]["image_sha256"] = excluded["image_sha256"]
        if mutate:
            mutate(rows)
        # 표뿐 아니라 합성 tar의 이미지 바이트도 지정 SHA와 일치시킨다.
        by_sha = {digest(data): data for data in images.values()}
        images = {r["tar_member"]: by_sha[r["image_sha256"]] for r in rows}
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        new_bytes(root / "subset_images.csv", text.getvalue().encode())
        new_bytes(root / "annotations.jsonl", b"".join(json.dumps(a).encode() + b"\n"
                                                        for a in annotations))
        new_json(root / "classes.yaml", {"class_map_version": "synthetic-cmap",
                 "classes": [{"aihub_id": 302, "det_index": 0}]})
        new_json(root / "meta.json", {"synthetic": True})
        new_json(root / ".nova508_synthetic", {"synthetic": True})
        with tarfile.open(root / "images.tar", "w") as tf:
            for member, data in images.items():
                info = tarfile.TarInfo(member)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        sums = "".join(f"{digest(p.read_bytes())}  {p.name}\n"
                       for p in sorted(root.iterdir())).encode()
        new_bytes(root / "SHA256SUMS", sums)
        new_bytes(root / "COMPLETE", (digest(sums) + "\n").encode())
        return root, rows
    return make

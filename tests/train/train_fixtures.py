"""모듈 합성 서브셋 생성기(시험 전용). 모듈 이름을 고유하게 둬 다른 모듈 conftest 와 부딪히지 않게 한다.

A 1판(구현 규약) 서브셋 형식을 흉내 낸다: tar shard + subset_images.csv +
annotations.jsonl + classes.yaml + meta.json + SHA256SUMS + COMPLETE. 픽셀 · 파일명 · 좌표는
전부 seed RNG 로 만든 합성이며 실데이터와 무관하다.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import tarfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DET_AIHUB = (202, 203, 204, 205, 206, 301, 302, 303)
CSV_COLUMNS = (
    "image_key",
    "official_split",
    "width",
    "height",
    "category_ids",
    "n_annotations",
    "group_id",
    "task_det",
    "task_cls",
    "quarantine",
    "scheme",
    "bucket",
    "split",
    "tar_shard",
    "tar_member",
    "image_sha256",
)
PALETTE = [
    (220, 40, 40),
    (40, 200, 40),
    (40, 40, 220),
    (220, 220, 40),
    (220, 40, 220),
    (40, 220, 220),
    (250, 140, 0),
    (120, 0, 200),
]


def classes_yaml(version: str = "synthetic-cmap-v0") -> str:
    lines = [f"class_map_version: {version}", "classes:"]
    for aid in (101, 201, 207):
        lines.append(f"  - {{aihub_id: {aid}, det_index: null}}")
    for i, aid in enumerate(DET_AIHUB):
        lines.append(f"  - {{aihub_id: {aid}, det_index: {i}}}")
    return "\n".join(lines) + "\n"


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = size, 0, 0, 0, "", "", 0o644
    return ti


def _jpeg(rng: random.Random, wh, boxes) -> bytes:
    w, h = wh
    noise = np.random.default_rng(rng.getrandbits(32)).integers(90, 140, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(noise, "RGB")
    draw = ImageDraw.Draw(img)
    for det, x, y, bw, bh in boxes:
        draw.rectangle([x, y, x + bw - 1, y + bh - 1], fill=PALETTE[det])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def reseal(root: Path) -> str:
    """SHA256SUMS · COMPLETE 를 다시 쓴다(시험에서 내용 변조 뒤 '일관된' 서브셋을 만들 때)."""
    root = Path(root)
    for name in ("SHA256SUMS", "COMPLETE"):
        (root / name).unlink(missing_ok=True)
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            lines.append(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}"
            )
    sums = ("\n".join(lines) + "\n").encode()
    (root / "SHA256SUMS").write_bytes(sums)
    complete = hashlib.sha256(sums).hexdigest()
    (root / "COMPLETE").write_text(complete + "\n")
    return complete


def make_synthetic_subset(
    root: Path,
    *,
    seed: int = 0,
    per_split: dict | None = None,
    normals_train: int = 2,
    holdout: int = 3,
    wh=(128, 64),
    marker: bool = True,
    extra_tar_members: list[tuple[tarfile.TarInfo, bytes | None]] | None = None,
    wrong_image_sha: bool = False,
    dets: tuple[int, ...] | None = None,
) -> dict:
    per_split = per_split or {"train": 6, "val": 2, "test": 2}
    root = Path(root)
    root.mkdir(parents=True)
    rng = random.Random(seed)
    rows, anns, blobs = [], [], {}
    w, h = wh

    def add(aihub, silo, split, boxes, *, task_det=1, quarantine="", bucket=None):
        key = f"{aihub}_{rng.randint(1, 30)}_{uuid.UUID(int=rng.getrandbits(128))}.jpg"
        data = _jpeg(rng, wh, boxes)
        blobs[key] = data
        cats = "101" if aihub == 101 else str(aihub)
        base = {
            "image_key": key,
            "official_split": "Training" if rng.random() < 0.9 else "Validation",
            "width": w,
            "height": h,
            "category_ids": cats,
            "n_annotations": max(len(boxes), 1),
            "group_id": f"g_{rng.getrandbits(48):012x}",
            "task_det": task_det,
            "task_cls": 1,
            "quarantine": quarantine,
            "image_sha256": hashlib.sha256(data).hexdigest(),
        }
        bucket = bucket or silo
        rows.append({**base, "scheme": "noniid", "bucket": bucket, "split": split})
        iid_bucket = bucket if bucket == "holdout" else f"s{(int(bucket[1]) % 3) + 1}"
        rows.append({**base, "scheme": "iid", "bucket": iid_bucket, "split": split})
        for det, x, y, bw, bh in boxes:
            anns.append(
                {
                    "image_key": key,
                    "aihub_id": DET_AIHUB[det],
                    "det_index": det,
                    "bbox_xywh": [float(x), float(y), float(bw), float(bh)],
                    "polygons": [],
                }
            )
        return key

    def boxes_for(det):
        out = []
        for _ in range(rng.randint(1, 2)):
            bw, bh = rng.randint(12, 36), rng.randint(10, 24)
            out.append((det, rng.randint(0, w - bw), rng.randint(0, h - bh), bw, bh))
        return out

    cycle = dets or tuple(range(len(DET_AIHUB)))  # 결함 이미지가 돌아가며 쓸 det_index
    for si, silo in enumerate(("s1", "s2", "s3")):
        for split, n in per_split.items():
            for i in range(n):
                det = cycle[(i + 3 * si) % len(cycle)]
                add(DET_AIHUB[det], silo, split, boxes_for(det))
        for _ in range(normals_train):
            add(101, silo, "train", [])
        add(101, silo, "val", [])
    for i in range(holdout):
        add(DET_AIHUB[i % 8], None, "holdout", boxes_for(i % 8), bucket="holdout")
    add(201, "s1", "train", [], task_det=0)  # 이미지 단위 라벨: 검출 제외
    add(DET_AIHUB[0], "s1", "train", boxes_for(0), quarantine="A09")  # 격리

    keys = sorted(blobs)
    shards = {"shard_000.tar": keys[: len(keys) // 2], "shard_001.tar": keys[len(keys) // 2 :]}
    member_of = {}
    for shard, ks in shards.items():
        with tarfile.open(root / shard, "w", format=tarfile.PAX_FORMAT) as tf:
            for k in ks:
                tf.addfile(_tarinfo(f"images/{k}", len(blobs[k])), io.BytesIO(blobs[k]))
                member_of[k] = (shard, f"images/{k}")
            if shard == "shard_000.tar":
                label = b'{"synthetic": true}'
                tf.addfile(_tarinfo("labels/example.json", len(label)), io.BytesIO(label))
                for ti, payload in extra_tar_members or []:
                    tf.addfile(ti, io.BytesIO(payload) if payload is not None else None)
    for r in rows:
        r["tar_shard"], r["tar_member"] = member_of[r["image_key"]]
        if wrong_image_sha:
            r["image_sha256"] = "0" * 64
    with open(root / "subset_images.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["scheme"], r["image_key"])))
    with open(root / "annotations.jsonl", "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps(a, sort_keys=True) + "\n"
            for a in sorted(anns, key=lambda a: (a["image_key"], a["det_index"], a["bbox_xywh"]))
        )
    (root / "classes.yaml").write_text(classes_yaml())
    (root / "meta.json").write_text(
        json.dumps(
            {"subset_id": root.name, "synthetic": True, "class_map_version": "synthetic-cmap-v0"}
        )
        + "\n"
    )
    if marker:
        (root / ".nova508_synthetic").write_text(json.dumps({"synthetic": True}) + "\n")
    complete = reseal(root)
    return {"root": root, "complete": complete, "n_images": len(keys), "rows": rows}

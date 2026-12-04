"""서브셋 → 학습 입력 형식 어댑터.

B(training/importer · data.load_index)가 읽는 꼴로 바꿔 새 폴더에 쓰고 다시 봉인한다.
- `classes.yaml`: class_map_version(정본 문자열) · class_map_digest · task_classes · `index_space: task` ·
  classes[{aihub_id, det_index, name_en, name_ko}]. det_index 는 **과제 안 순번**(v0 det_index 순)이다.
  8종 과제면 v0 det_index 와 같고, 스크래치 과제면 302 → 0. 정본 식별자는 aihub_id 다.
- `annotations.jsonl`: 상자마다 한 행 {image_key, det_index(과제), aihub_id(정본), bbox_xywh(원본 픽셀)}.
  데이터 의 이미지별 원본은 `annotations_images.jsonl` 로 보존한다.
- `meta.json` 에 `b_adapter`(판 · 원 서브셋 COMPLETE · index_space)를 더하고, SHA256SUMS · COMPLETE 를 새로 쓴다.
- `synthetic=True` 면 학습 의 합성 표지(`.nova508_synthetic`)를 넣는다(봉인 목록 포함). 실데이터에는 넣지 않는다.

경로 검사: 첫 읽기 전에 경로 검사(Colab 밖 Drive · 데이터셋 폴더 거부). 합성 선언
(`synthetic=True`)은 서브셋 라벨 tar 의 모든 문서가 fixture 의 SYNTHETIC 표식을 가질 때만 받아들인다 —
호출자의 선언만으로 표지를 만들지 않는다. 합성 선언이 없으면 실데이터로 보고, 승인된 `data_paths`
(mode real · 승인 · Colab)가 있어야 열며 출력은 work_root/{subsets,runs} 의 새 폴더로만 쓴다.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

import yaml

from data.class_map import load_class_map
from data.fixtures import SYNTHETIC_DESCRIPTION
from data.importer import verify_subset
from data.paths import (
    DataPaths,
    RealDataAccessDenied,
    check_linux_work_path,
    check_new_output_dir,
    check_read_path,
    require_real_access,
)

ADAPTER_VERSION = "a-b-adapter-v1"
SYNTHETIC_MARKER = ".nova508_synthetic"
UNSEALED = ("COMPLETE", "SHA256SUMS", "provenance.json", "SHA256SUMS.provenance")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _all_labels_synthetic(src: Path) -> bool:
    with tarfile.open(src / "labels-0000.tar") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        if not members:
            return False
        for m in members:
            try:
                info = json.loads(tf.extractfile(m).read()).get("info") or {}
            except (ValueError, UnicodeDecodeError):
                return False
            if info.get("description") != SYNTHETIC_DESCRIPTION:
                return False
    return True


def adapt_for_b(subset_dir: str | Path, out_dir: str | Path, *, synthetic: bool = False,
                data_paths: DataPaths | None = None, env=None, content_dir=None) -> Path:
    src, out = Path(subset_dir), Path(out_dir)
    if not synthetic:
        if data_paths is None or data_paths.mode != "real":
            raise RealDataAccessDenied("실데이터 어댑터는 승인된 data_paths(mode real) 가 필요하다")
        require_real_access(data_paths, env=env, content_dir=content_dir)
        out = check_new_output_dir(out, data_paths.work_root)
    src = check_read_path(src, env=env, content_dir=content_dir)
    if not synthetic and data_paths.runtime == "linux":
        check_linux_work_path(src, data_paths)
    out = check_read_path(out, env=env, content_dir=content_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists — adapted subsets are never overwritten")
    meta = verify_subset(src)
    if synthetic and not _all_labels_synthetic(src):
        raise ValueError("synthetic=True 이지만 라벨 문서에 SYNTHETIC 표식이 없다 — 합성 표지를 만들지 않는다")
    cmap = load_class_map()
    if meta["class_map_digest"] != cmap.digest():
        raise ValueError("subset class map digest differs from data/class_map_v0.yaml")
    task = sorted(meta.get("task_classes") or cmap.detection_ids,
                  key=lambda c: cmap.by_id[c].det_index)
    task_index = {c: i for i, c in enumerate(task)}
    det_to_aihub = {cmap.by_id[c].det_index: c for c in cmap.detection_ids}

    rows = []
    a_lines = (src / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    for line in a_lines:
        rec = json.loads(line)
        for det, x, y, w, h in rec["boxes"]:
            aihub = det_to_aihub[det]
            if aihub not in task_index:
                raise ValueError(f"{rec['image_key']}: box of class {aihub} outside task {task}")
            rows.append({"image_key": rec["image_key"], "det_index": task_index[aihub],
                         "aihub_id": aihub, "bbox_xywh": [x, y, w, h]})
    rows.sort(key=lambda r: (r["image_key"], r["det_index"], r["bbox_xywh"]))

    out.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in ("COMPLETE", "SHA256SUMS", "annotations.jsonl", "meta.json"):
            continue
        try:  # 같은 디스크면 하드링크(이미지 shard 를 두 번 들지 않는다), 아니면 복사
            os.link(p, out / p.name)
        except OSError:
            shutil.copyfile(p, out / p.name)
    (out / "annotations_images.jsonl").write_text("".join(x + "\n" for x in a_lines),
                                                  encoding="utf-8")
    (out / "annotations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                for r in rows), encoding="utf-8")
    classes = {"class_map_version": cmap.version, "class_map_digest": cmap.digest(),
               "index_space": "task", "task_classes": task,
               "classes": [{"aihub_id": c, "det_index": task_index[c],
                            "name_en": cmap.by_id[c].name_en, "name_ko": cmap.by_id[c].name_ko}
                           for c in task]}
    (out / "classes.yaml").write_text(yaml.safe_dump(classes, allow_unicode=True, sort_keys=False),
                                      encoding="utf-8")
    meta["b_adapter"] = {"version": ADAPTER_VERSION, "index_space": "task",
                         "source_complete": (src / "COMPLETE").read_text().strip(),
                         "boxes": len(rows)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1)
                                   + "\n", encoding="utf-8")
    if synthetic:
        (out / SYNTHETIC_MARKER).write_text(json.dumps({"synthetic": True}) + "\n",
                                            encoding="utf-8")
    sealed = sorted(p.name for p in out.iterdir() if p.name not in UNSEALED)
    sums = "".join(f"{_sha(out / n)}  {n}\n" for n in sealed)
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    (out / "COMPLETE").write_text(hashlib.sha256(sums.encode("utf-8")).hexdigest() + "\n")
    return out

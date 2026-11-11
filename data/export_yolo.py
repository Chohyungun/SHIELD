"""서브셋 정규화 주석 → YOLO txt(승인 조건).

입력은 verify_subset 을 통과한 서브셋의 annotations.jsonl. 상자는 원본 픽셀 COCO xywh(좌상단 원점,
검증 항목)이고, 선언 W · H(서브셋 생성 때 실제 JPEG 크기와 같음을 확인)로 나눠 정규화한다. 클래스 번호는
class_map 의 det_index. 정상(배경) 이미지는 빈 txt.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from data.class_map import load_class_map
from data.importer import verify_subset


def _clip(v: float) -> float:
    return min(max(v, 0.0), 1.0)


def yolo_lines(boxes, width: int, height: int) -> list[str]:
    out = []
    for det_index, x, y, w, h in boxes:
        cx, cy = _clip((x + w / 2) / width), _clip((y + h / 2) / height)
        out.append(f"{int(det_index)} {cx:.6f} {cy:.6f} {_clip(w / width):.6f} "
                   f"{_clip(h / height):.6f}")
    return out


def export_yolo(subset_dir: str | Path, dest: str | Path, task_classes=None) -> dict:
    """task_classes(aihub_id) 를 주지 않으면 서브셋 meta 의 과제 보기, 그것도 없으면 8종 전부.

    YOLO 번호 = 과제 안 순번(det_index 순). 과제 밖 클래스 상자가 있으면 거부한다.
    """
    from data.build_subset import task_view

    subset_dir, dest = Path(subset_dir), Path(dest)
    meta = verify_subset(subset_dir)
    cmap = load_class_map()
    if meta["class_map_digest"] != cmap.digest():
        raise ValueError("subset class map digest differs from data/class_map_v0.yaml")
    if dest.exists():
        raise FileExistsError(f"{dest} exists")
    task = list(task_classes or meta.get("task_classes") or cmap.detection_ids)
    view = task_view(cmap, task)
    remap = {cmap.by_id[c].det_index: i for c, i in view["index_map"].items()}
    recs = [json.loads(x) for x in
            (subset_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    for rec in recs:
        outside = {b[0] for b in rec["boxes"]} - set(remap)
        if outside:
            raise ValueError(f"{rec['image_key']}: boxes outside task classes (det_index {outside})")
    n_files = n_boxes = 0
    for rec in recs:
        txt = dest / "labels" / rec["split"] / (rec["image_key"].rsplit(".", 1)[0] + ".txt")
        txt.parent.mkdir(parents=True, exist_ok=True)
        boxes = [(remap[b[0]], *b[1:]) for b in rec["boxes"]]
        lines = yolo_lines(boxes, rec["width"], rec["height"])
        txt.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        n_files += 1
        n_boxes += len(lines)
    (dest / "data.yaml").write_text(yaml.safe_dump(view, allow_unicode=True, sort_keys=True),
                                    encoding="utf-8")
    return {"files": n_files, "boxes": n_boxes}

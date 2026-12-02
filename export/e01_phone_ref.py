"""봉인된 val 50장만 추출하고 단계 A의 운영점 경로로 폰 비교 기준을 만든다."""
from __future__ import annotations

import re
import shutil
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from export.e01_checkpoint import TARGETS
from export.e01_common import (
    check_deadline,
    digest,
    new_bytes,
    new_json,
    safe_rel,
    sha256_file,
    strict_json,
)
from export.e01_data import META, alias, check_isolation, read_assignments
from export.e01_evaluate import checked_raw, input_stream
from export.e01_publish import verify

PUBLICATION_ID = "e01-reference-conversion"
SELECTION_SHA256 = "27818db4f940b5fba17bff5c0df68d83cfc679bd12843a0790cee6f5f84f40a4"
SUBSET_ID = "e01-frozen-subset"
PRECISIONS = ("fp16", "int8")
THRESHOLDS = {"score": .25, "iou": .7, "max_det": 300}
TARGET = TARGETS[0]


def source_file(root: Path, name: str) -> Path:
    """루트와 그 아래 성분만 링크 검사한다. 루트 위 조상(마운트 경로)은 호출자가 정한 값이다."""
    root = Path(root)
    parts = Path(safe_rel(name)).parts
    path = root.joinpath(*parts)
    below = [root, *(root.joinpath(*parts[:i + 1]) for i in range(len(parts)))]
    if (any(p.is_symlink() for p in below)
            or not path.resolve().is_relative_to(root.resolve()) or not path.is_file()):
        raise ValueError("source must be a regular file inside its root")
    return path


def read_publication(root: Path, expected_sums: str) -> dict:
    marker = verify(root, PUBLICATION_ID)
    if marker["sha256sums_sha256"] != expected_sums:
        raise ValueError("source publication SHA256SUMS mismatch")
    selection_path = source_file(root, "private/selection_private.json")
    selection_bytes = selection_path.read_bytes()
    if digest(selection_bytes) != SELECTION_SHA256:
        raise ValueError("frozen phone selection SHA mismatch")
    selection = strict_json(selection_bytes)
    if selection.get("schema") != "nova508.e01.selection/v1" or selection.get("seed") != 0:
        raise ValueError("phone selection schema/seed mismatch")
    names = selection["selected"]["phone"]
    if (not isinstance(names, list) or len(names) != 50 or len(set(names)) != 50
            or any(not isinstance(n, str) or not re.fullmatch(r"[0-9a-f]{64}\.(jpg|jpeg|png)", n)
                   for n in names)):
        raise ValueError("exactly 50 sealed phone aliases required")
    rows = selection["rows"]
    if len({r["alias"] for r in rows}) != len(rows):
        raise ValueError("duplicate selection aliases")
    by_alias = {r["alias"]: r for r in rows}
    if (not set(names) <= by_alias.keys()
            or any(by_alias[n]["split"] != "val" or by_alias[n]["bucket"] not in {"s1", "s2", "s3"}
                   for n in names)):
        raise ValueError("phone selection must contain only val rows")
    chosen = [by_alias[n] for n in names]
    if len({r["image_sha256"] for r in chosen}) != 50:
        raise ValueError("duplicate selected image SHA")
    manifest = strict_json(source_file(root, f"{TARGET.run_id}/export_manifest.json").read_bytes())
    source = manifest["source"]
    if (manifest.get("schema") != "nova508.e01.export/v1"
            or source["run_id"] != TARGET.run_id
            or source["checkpoint_sha256"] != TARGET.file_sha256
            or source["model_state_sha256"] != TARGET.state_sha256
            or manifest["data"]["selection_sha256"] != SELECTION_SHA256
            or manifest["val"]["decision"]["deployment_precision"] != "fp16"):
        raise ValueError("frozen FedAvg publication identity mismatch")
    artifacts = {}
    for precision in PRECISIONS:
        matches = [a for a in manifest["artifacts"] if a["precision"] == precision]
        if len(matches) != 1:
            raise ValueError("missing or duplicate reference precision")
        a = matches[0]
        if (Path(a["file"]).name != a["file"] or Path(a["sidecar"]).name != a["sidecar"]
                or Path(a["file"]).suffix != ".tflite"
                or Path(a["file"]).with_suffix(".json").name != a["sidecar"]):
            raise ValueError("invalid artifact names")
        model = source_file(root, f"{TARGET.run_id}/{a['file']}")
        side = source_file(root, f"{TARGET.run_id}/{a['sidecar']}")
        if sha256_file(model) != a["sha256"] or sha256_file(side) != a["sidecar_sha256"]:
            raise ValueError("model/sidecar SHA mismatch")
        doc = strict_json(side.read_bytes())
        # 게시된 sidecar의 thresholds에는 status 등 다른 키가 더 있다. 운영점 세 값만 대조한다
        # (폰 도구 verified_model과 같은 규칙).
        if (doc["artifact_sha256"] != a["sha256"] or doc["precision"] != precision
                or doc["model_id"] != a["model_id"] or not isinstance(doc["thresholds"], dict)
                or any(doc["thresholds"].get(k) != v for k, v in THRESHOLDS.items())):
            raise ValueError("model operating point/identity mismatch")
        artifacts[precision] = {**a, "path": model}
    return {"selection": selection, "rows": chosen, "manifest": manifest,
            "artifacts": artifacts, "publication_sha256sums_sha256": expected_sums}


def approval(path: Path, expected_sha: str, bundle: dict) -> dict:
    """일곱 필드 JSON 한 파일을 Colab과 폰에서 같이 사용한다. 발급은 하지 않는다."""
    from training.paths import load_approval

    if path is None or not Path(path).is_file():
        raise ValueError("phone_import_val50 approval required")
    raw = Path(path).read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError("approval file SHA mismatch")
    doc = strict_json(raw)
    fields = {"subset_id", "complete_sha256", "approved_by", "approved_at", "ref",
              "scope", "selection_sha256"}
    if (not isinstance(doc, dict) or not fields <= doc.keys()
            or any(not isinstance(doc[k], str) or not doc[k].strip() for k in fields)):
        raise ValueError("incomplete phone approval")
    if (doc["scope"] != "phone_import_val50" or doc["subset_id"] != SUBSET_ID
            or doc["selection_sha256"] != SELECTION_SHA256
            or doc["complete_sha256"] != bundle["selection"]["identity"]["subset_complete_sha256"]):
        raise ValueError("phone approval scope/selection/subset mismatch")
    # 학습 로더가 공통 키 다섯 개를 이름으로 읽는다. 폰의 범위와 선택 해시는 위에서 대조한다.
    parsed = load_approval(path)
    if parsed.subset_id != SUBSET_ID or parsed.complete_sha256 != doc["complete_sha256"]:
        raise ValueError("training approval differs from phone approval")
    return doc


def prepare_inputs(subset: Path, out: Path, bundle: dict, cfg, approval_file: Path,
                   approval_sha: str, *, deadline: float):
    from training.data import data_inputs, load_index
    from training.importer import _check_member
    from training.paths import check_data_source

    approved = approval(approval_file, approval_sha, bundle)
    check_data_source(subset, approval_file)
    sums = source_file(subset, "SHA256SUMS").read_bytes()
    if (digest(sums) != approved["complete_sha256"]
            or source_file(subset, "COMPLETE").read_text().strip() != digest(sums)):
        raise ValueError("subset COMPLETE/SHA256SUMS mismatch")
    listed = {}
    for line in sums.decode().splitlines():
        checksum, name = line.split("  ", 1)
        safe_rel(name)
        if name in listed or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("invalid subset file inventory")
        listed[name] = checksum
    # 전체 shard 해시는 다른 분할의 payload까지 읽는다. 메타데이터와 선택된 멤버만 검증한다.
    required = {"subset_images.csv", "annotations.jsonl", "classes.yaml"}
    for name in META:
        if (name in required or (subset / name).exists()) and (
                name not in listed or sha256_file(source_file(subset, name)) != listed[name]):
            raise ValueError("subset metadata SHA mismatch")
    rows = read_assignments(subset, cfg.data.scheme)
    isolation = check_isolation(rows)
    index = load_index(subset, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude)
    if data_inputs(index) != bundle["selection"]["identity"]:
        raise ValueError("subset metadata identity differs from sealed selection")
    by_key = {it.image_key: it for it in index.items}
    source_rows = {r["image_key"]: r for r in rows if not r.get("quarantine")}
    items, wanted = [], {}
    for r in bundle["rows"]:
        it, original = by_key[r["image_key"]], source_rows[r["image_key"]]
        if (it.split != "val" or it.image_key in isolation.excluded_val_keys
                or alias(it) != r["alias"] or any(original[k] != r[k] for k in (
                    "image_sha256", "split", "bucket", "group_id", "tar_member", "tar_shard"))
                or r["tar_shard"] not in listed):
            raise ValueError("selected alias/SHA/split/member differs from subset")
        key = (r["tar_shard"], r["tar_member"])
        if key in wanted:
            raise ValueError("duplicate selected tar member")
        wanted[key] = r
        items.append(replace(it, rel_path=f"images/{r['alias']}"))
    out.mkdir(parents=True, exist_ok=False)
    extracted = set()
    for shard in sorted({k[0] for k in wanted}):
        check_deadline(deadline)
        with tarfile.open(source_file(subset, shard), "r:") as tf:
            members, seen = tf.getmembers(), set()
            for m in members:
                rel = _check_member(m)
                if rel is not None:
                    if rel in seen:
                        raise ValueError("duplicate tar member")
                    seen.add(rel)
            for m in members:
                key = (shard, m.name)
                if key not in wanted:
                    continue
                check_deadline(deadline)
                row = wanted[key]
                target = out / "images" / row["alias"]
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as inp, target.open("xb") as dest:
                    shutil.copyfileobj(inp, dest)
                if sha256_file(target) != row["image_sha256"]:
                    raise ValueError("selected image SHA mismatch")
                extracted.add(key)
    if extracted != set(wanted):
        raise ValueError("missing selected image in shards")
    return items


def make_references(root: Path, items, bundle: dict, eval_cfg, runners: dict, *, deadline: float):
    import torch
    from training.postprocess import PostCfg, postprocess_raw, to_original_boxes

    if (len(items) != 50 or len({it.image_key for it in items}) != 50
            or any(it.split != "val" for it in items) or set(runners) != set(PRECISIONS)
            or (eval_cfg.conf_deploy, eval_cfg.nms_iou, eval_cfg.max_det_deploy) != (.25, .7, 300)):
        raise ValueError("50 val images, FP16/INT8, frozen operating point required")
    common = {"frame": "exif_applied", "selection_sha256": SELECTION_SHA256}
    refs = {p: {"schema": "nova508.e01.phone_reference/v1", **common, "confidence": .25,
                "model_sha256": bundle["artifacts"][p]["sha256"], "images": {}} for p in PRECISIONS}
    labels = {"schema": "nova508.e01.phone_labels/v1", **common, "images": {}}
    selected = {r["image_key"]: r for r in bundle["rows"]}
    hashes = []
    for it, x, lb in input_stream(root, items):
        check_deadline(deadline)
        row = selected[it.image_key]
        if sha256_file(root / it.rel_path) != row["image_sha256"]:
            raise ValueError("selected image changed before inference")
        before = digest(x.tobytes())
        image = {"sha256": row["image_sha256"], "width": it.width, "height": it.height}
        labels["images"][row["alias"]] = {**image, "boxes": [
            [x0, y0, w, h, c] for c, x0, y0, w, h in it.boxes]}
        for precision in PRECISIONS:
            check_deadline(deadline)
            raw = checked_raw(runners[precision].run(x)[0]).copy()
            if digest(x.tobytes()) != before:
                raise ValueError("runner mutated the shared reference input")
            # E01 변환 때의 val 평가와 같은 좌표 복원과 후처리를 쓴다.
            raw[:, :4] *= np.array([640, 640, 640, 640], np.float32)[None, :, None]
            boxes, scores, classes = postprocess_raw(torch.from_numpy(raw), PostCfg.deploy_mode(eval_cfg))[0]
            original, keep = to_original_boxes(boxes, lb)
            dets = [[float(a), float(b), float(c - a), float(d - b), float(s), int(k)]
                    for (a, b, c, d), s, k in zip(original[keep], scores[keep], classes[keep], strict=True)]
            refs[precision]["images"][row["alias"]] = {**image, "n_det": len(dets), "dets": dets}
        hashes.append(before)
    for precision, doc in refs.items():
        new_json(root / f"reference_{precision}.json", doc)
    new_json(root / "labels.json", labels)
    return {"images": len(items), "inferences": len(items) * len(runners),
            "input_tensor_sha256": hashes, "test_holdout_images_decoded": 0,
            "train_images_decoded": 0, "extracted_images": len(items)}


def copy_models(bundle: dict, destination: Path) -> dict:
    paths = {}
    for precision, artifact in bundle["artifacts"].items():
        data = artifact["path"].read_bytes()
        if digest(data) != artifact["sha256"]:
            raise ValueError("model SHA changed before inference")
        path = destination / artifact["file"]
        new_bytes(path, data)
        paths[precision] = path
    return paths

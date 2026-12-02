"""E01 폰/호스트 도구의 게시 검증과 로컬 결과 기록. 기기 호출 없음."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path

from export.e01_checkpoint import TARGETS
from export.e01_common import strict_json, token
from export.e01_publish import verify

SUBSET_ID = "e01-frozen-subset"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return strict_json(Path(path).read_bytes())


def filename(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("unsafe file name")
    return value


def redact(value, serial=""):
    if isinstance(value, dict):
        return {k: redact(v, serial) for k, v in value.items()
                if k.lower() not in {"serial", "account", "email", "home", "hostname"}}
    if isinstance(value, (list, tuple)):
        return [redact(v, serial) for v in value]
    if isinstance(value, str):
        if serial:
            value = value.replace(serial, "<device>")
        value = value.replace(str(Path.home()), "<home>")
        value = re.sub(r"/(?:Users|home)/[^/\s\"']+", "<home>", value)
        return re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "<account>", value)
    return value


def write_json(path, value, *, serial=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(redact(value, serial), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def verified_model(root, publication_id, arm="fedavg", precisions=("fp16",)):
    root = Path(root)
    verify(root, token(publication_id))
    target = next((t for t in TARGETS if t.arm == arm), None)
    if target is None:
        raise ValueError("unknown frozen model")
    directory = root / target.run_id
    manifest = read_json(directory / "export_manifest.json")
    source = manifest["source"]
    if (manifest.get("schema") != "nova508.e01.export/v1"
            or source["run_id"] != target.run_id
            or source["checkpoint_sha256"] != target.file_sha256
            or source["model_state_sha256"] != target.state_sha256):
        raise ValueError("frozen model identity mismatch")
    selection_path = root / "private/selection_private.json"
    selection_sha = sha(selection_path)
    if manifest["data"]["selection_sha256"] != selection_sha:
        raise ValueError("selection binding mismatch")
    artifacts = {}
    for precision in precisions:
        matches = [a for a in manifest["artifacts"] if a["precision"] == precision]
        if len(matches) != 1:
            raise ValueError("precision missing or duplicated")
        item = matches[0]
        model, side = directory / filename(item["file"]), directory / filename(item["sidecar"])
        if (model.suffix != ".tflite" or side != model.with_suffix(".json")
                or sha(model) != item["sha256"] or sha(side) != item["sidecar_sha256"]):
            raise ValueError("artifact binding mismatch")
        sidecar = read_json(side)
        if (sidecar["artifact_sha256"] != item["sha256"]
                or sidecar["model_id"] != item["model_id"] or sidecar["precision"] != precision
                or any(sidecar["thresholds"][k] != v for k, v in
                       (("score", .25), ("iou", .7), ("max_det", 300)))):
            raise ValueError("sidecar identity mismatch")
        artifacts[precision] = {**item, "path": model, "sidecar_path": side}
    return {"target": target, "manifest": manifest, "directory": directory,
            "selection": read_json(selection_path), "selection_sha256": selection_sha,
            "artifacts": artifacts}


def approved_images(bundle, approval_file, images):
    # 승인 검사가 이미지 바이트 읽기와 모든 기기 명령보다 먼저다.
    if approval_file is None or not Path(approval_file).is_file():
        raise ValueError("real input requires a phone_import_val50 approval file")
    approval = read_json(approval_file)
    keys = {"subset_id", "complete_sha256", "approved_by", "approved_at", "ref", "scope",
            "selection_sha256"}
    if not keys <= approval.keys() or any(not isinstance(approval[k], str) or not approval[k].strip()
                                        for k in keys):
        raise ValueError("incomplete phone approval")
    selection = bundle["selection"]
    if (approval["scope"] != "phone_import_val50" or approval["subset_id"] != SUBSET_ID
            or approval["selection_sha256"] != bundle["selection_sha256"]
            or approval["complete_sha256"] != selection["identity"]["subset_complete_sha256"]):
        raise ValueError("phone approval scope/selection/subset mismatch")
    names = selection["selected"]["phone"]
    if len(names) != 50 or len(set(names)) != 50:
        raise ValueError("exactly 50 sealed phone candidates required")
    rows = {r["alias"]: r for r in selection["rows"]}
    if images is None:
        raise ValueError(
            "The E01 conversion publication contains no image bytes. Pass the approved local "
            "folder of 50 validation images with --images (see mobile/tools/README-e01-phone.md)."
        )
    folder = Path(images)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("real input folder must be a local regular directory")
    if {p.name for p in folder.iterdir()} != set(names):
        raise ValueError("real folder must contain exactly the sealed 50 aliases")
    files = []
    for name in names:
        filename(name)
        row, path = rows[name], folder / name
        if (row["split"] != "val" or path.is_symlink() or not path.is_file()
                or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
                or sha(path) != row["image_sha256"]):
            raise ValueError("real image selection/hash mismatch")
        files.append(path)
    return files


def image_manifest(files, kind, selection_sha):
    return {"schema": "nova508.e01.phone_inputs/v1", "kind": kind,
            "selection_sha256": selection_sha,
            "images": [{"file": filename(p.name), "sha256": sha(p), "bytes": p.stat().st_size}
                       for p in files]}


def synthetic_files(folder, n, *, create=False):
    """resume의 임의 이미지가 synthetic 표지만으로 승인 검사를 우회하지 못하게 한다."""
    import tempfile

    from mobile.tools import synth_media

    folder = Path(folder)
    if create:
        synth_media.write_images(folder, n, 1008, 454, seed=0)
    with tempfile.TemporaryDirectory(prefix="e01-synthetic-check-") as temp:
        expected = synth_media.write_images(temp, n, 1008, 454, seed=0)
    if (folder.is_symlink() or {p.name for p in folder.iterdir()} != {r["file"] for r in expected}
            or any((folder / r["file"]).is_symlink() or sha(folder / r["file"]) != r["sha256"]
                   for r in expected)):
        raise ValueError("synthetic bytes differ from the fixed generator")
    return [folder / row["file"] for row in expected]


def repetition_summary(sessions):
    groups = {}
    for entry in sessions:
        key = (entry["precision"], entry["accel"])
        groups.setdefault(key, []).append(entry)
    out = []
    for (precision, accel), entries in sorted(groups.items()):
        metrics = {}
        for name in ("p50", "p95", "mean"):
            values = [e["summary"]["model_ms"][name] for e in entries
                      if e.get("status") == "ok" and e["summary"]["model_ms"].get(name) is not None]
            if any(not math.isfinite(v) for v in values):
                raise ValueError("nonfinite latency")
            metrics[name] = {"values": values, "n": len(values),
                             "median": statistics.median(values) if values else None,
                             "range": [min(values), max(values)] if values else None}
        out.append({"precision": precision, "accel": accel, "attempted": len(entries),
                    "model_ms": metrics})
    return out

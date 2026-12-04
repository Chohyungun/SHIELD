"""Prepare a grouped pilot from synthetic or authorized AI Hub ZIPs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml

from data.archives import load_archive_rules, parse_archive_name
from data.audit import list_image_keys, run_label_audit
from data.b_adapter import adapt_for_b
from data.build_subset import build_subset
from data.export_yolo import export_yolo
from data.fixtures import FixtureSpec, make_synthetic_dataset
from data.importer import verify_subset
from data.manifest import write_manifest
from data.paths import (
    DataPaths,
    check_new_output_dir,
    load_data_paths,
    require_real_access,
    source_roots,
)
from data.split import DEFAULT_CONFIG_PATH, build_split, check_no_leakage, load_split_config
from data.subset import SubsetConfig, load_subset_config
from training.importer import import_subset

FIXTURE_SUBSET = SubsetConfig(
    det_classes=(302, 303), det_train_per_class=20,
    normal_train_count=8, normal_val_per_split=6, calib_n=10,
)


def _archives(root: Path, kind: str, rules) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"Missing {kind} archive directory")
    found = {}
    for path in sorted(root.rglob("*.zip")):
        info = parse_archive_name(path.name, rules)
        if not info.parsed or info.kind != kind:
            continue
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Invalid archive under the configured {kind} directory")
        key = info.prefix, info.group, info.sub
        if key in found:
            raise ValueError(f"Two archives represent the same delivery: {info.name}")
        found[key] = path
    if not found:
        raise ValueError(f"No recognized {kind} ZIPs under the configured root")
    return list(found.values())


def _check_subset(pilot: Path) -> dict:
    meta = verify_subset(pilot)
    counts = meta["counts"]
    if not counts.get("train") or not counts.get("val"):
        raise ValueError("Train or validation is empty after image and annotation checks")
    image_cells = {}
    with (pilot / "subset_images.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            cell = row["bucket"], row["split"]
            digest = row["image_sha256"]
            if image_cells.setdefault(digest, cell) != cell:
                raise ValueError("Identical image bytes cross retained silo/split boundaries")
    return meta


def prepare(out: Path, label_root: Path, image_root: Path, cfg: SubsetConfig, *,
            split_path: Path = DEFAULT_CONFIG_PATH, data_paths: DataPaths | None = None) -> dict:
    """Write audit, grouped manifest, image/box shards and an adapted training subset."""
    out = Path(out).expanduser().resolve()
    if data_paths is not None:
        require_real_access(data_paths)
        out = check_new_output_dir(out, data_paths.work_root)
    label_root, image_root = source_roots(label_root, image_root, data_paths)
    if any(out.is_relative_to(root) or root.is_relative_to(out)
           for root in (label_root, image_root)):
        raise ValueError("Input archive directories and output must be separate")
    if out.exists():
        raise FileExistsError(out)
    rules = replace(load_archive_rules(), provider_spelling=True)
    labels = _archives(label_root, "label", rules)
    images = _archives(image_root, "image", rules)
    listing = list_image_keys(images, reject_duplicates=True)
    if not listing:
        raise ValueError("No JPEG members found in the source archives")

    audit = run_label_audit(labels, rules=rules, image_keys=listing)
    out.mkdir(parents=True)
    try:
        audit.write(out / "audit")
        if audit.summary["archives"]["unreadable"]:
            raise ValueError("Unreadable label ZIPs. See audit/audit_summary.json")
        split = build_split(audit.images, load_split_config(split_path), audit_summary=audit.summary)
        (out / "split_decision.json").write_text(
            json.dumps({"status": split.status, "codes": split.codes}, ensure_ascii=False, indent=2)
            + "\n", encoding="utf-8",
        )
        if split.status != "OK" or check_no_leakage(split):
            raise ValueError("Grouped split failed. See split_decision.json and audit/")
        write_manifest(split, out / "manifest")
        pilot = build_subset(
            out / "manifest", label_root, image_root, out / "pilot", cfg,
            data_paths=data_paths, archive_paths=(labels, images), staging_root=out / "staging",
        )
        meta = _check_subset(pilot)
        subset = adapt_for_b(pilot, out / "subset",
                             data_paths=data_paths, synthetic=data_paths is None)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{exc}. Audit or partial output remains at {out}") from exc
    return {
        "subset": str(subset), "source_images": len(listing),
        "label_records": audit.summary["images"]["records"],
        "quarantined_labels": audit.summary["quarantine"]["total"],
        "counts": meta["counts"], "scheme": cfg.scheme,
        "classes": meta["task_classes"], "complete_sha256": (subset / "COMPLETE").read_text().strip(),
    }


def materialize(prepared: Path, output: Path, approval: Path | None = None, *,
                yolo: bool = False) -> dict:
    """Run the training importer, and optionally build a self-contained YOLO data folder."""
    output = Path(output).expanduser().resolve()
    prepared = Path(prepared).expanduser().resolve()
    src = prepared / "subset"
    if (output / "training").exists() or (yolo and (output / "yolo").exists()):
        raise FileExistsError("Choose a destination without training/ or yolo/")
    imported = import_subset(src, output / "training", approval)
    result = {"training": str(imported.root), "images": imported.n_images}
    if not yolo:
        return result

    pilot = prepared / "pilot"
    meta = json.loads((imported.root / "meta.json").read_text(encoding="utf-8"))
    if (pilot / "COMPLETE").read_text().strip() != meta["b_adapter"]["source_complete"]:
        raise ValueError("YOLO source pilot does not match the imported subset")
    verify_subset(pilot)
    dest = output / "yolo"
    report = export_yolo(pilot, dest)
    counts: Counter = Counter()
    with (imported.root / "subset_images.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            image = imported.root / row["tar_member"]
            image_out = dest / "images" / row["split"] / row["image_key"]
            image_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, image_out)
            counts[row["split"]] += 1
    config = dest / "data.yaml"
    view = yaml.safe_load(config.read_text(encoding="utf-8"))
    view.update(path=str(dest), train="images/train", val="images/val")
    config.write_text(yaml.safe_dump(view, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {**result, "yolo": str(config), "yolo_counts": dict(counts), **report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture", help="Generate and prepare local synthetic ZIPs")
    fixture.add_argument("--out", type=Path, required=True)
    approved = commands.add_parser("approved", help="Prepare from already approved AI Hub ZIPs")
    approved.add_argument("--paths", type=Path, required=True)
    approved.add_argument("--out", type=Path, required=True)
    approved.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG_PATH)
    approved.add_argument("--subset-config", type=Path, required=True)
    export = commands.add_parser("materialize", help="Import prepared shards for training")
    export.add_argument("--prepared", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--approval", type=Path)
    export.add_argument("--yolo", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "fixture":
            args.out.mkdir(parents=True)
            raw = args.out / "source"
            make_synthetic_dataset(raw, FixtureSpec(n_ships=32, sessions_per_ship=8,
                                                    make_images=True), seed=13)
            prepared = args.out / "prepared"
            data = prepare(prepared, raw / "labels", raw / "images", FIXTURE_SUBSET)
            report = {**data, **materialize(prepared, args.out, yolo=True)}
        elif args.command == "approved":
            paths = load_data_paths(args.paths)
            if paths is None:
                raise ValueError("An explicit local data paths configuration is required")
            report = prepare(args.out, paths.label_root, paths.image_root,
                             load_subset_config(args.subset_config),
                             split_path=args.split_config, data_paths=paths)
        else:
            report = materialize(args.prepared, args.out, args.approval, yolo=args.yolo)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"data.prepare: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

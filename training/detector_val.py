"""Score completed Local, Pooled and FedAvg checkpoints on the same validation images."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from training.data import select
from training.device import resolve_device
from training.evaluate import evaluate_items, scorer_info
from training.final_eval import _index, _model, verify_run
from training.hashing import pretty_json_bytes
from training.run import mean_score


def compare_validation(work, run_ids, data, *, approval=None, device_name="cpu"):
    if (
        not run_ids
        or len(set(run_ids)) != len(run_ids)
        or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) for name in run_ids)
    ):
        raise ValueError("Supply distinct, bare run IDs")
    device = resolve_device(device_name)
    baseline = None
    results = []
    for name in run_ids:
        run = verify_run(work, name)
        kind, index = _index(run, data, approval)
        cfg = run.cfg
        # These fields define the protocol that the training arms share.
        protocol = cfg.model_dump(mode="json", exclude={"arm", "local_silo"})
        init = run.result["inputs"]["init_state_sha256"]
        if baseline is None:
            baseline = (protocol, init)
        elif baseline != (protocol, init):
            raise ValueError(f"{name}: training settings or initial weights differ across arms")
        val_sets = {silo: select(index, "val", (silo,)) for silo in cfg.data.silos}
        if any(not items for items in val_sets.values()):
            raise ValueError("Each configured silo must supply validation images")
        model = _model(run, device)
        scores = {}
        for silo, items in val_sets.items():
            scores[silo], _ = evaluate_items(
                model,
                items,
                root=index.root,
                imgsz=cfg.model.imgsz,
                eval_cfg=cfg.eval,
                device=device,
                batch_size=cfg.budget.batch_size,
                nc=cfg.model.nc,
            )
        results.append(
            {
                **run.frozen_row(),
                "validation": {
                    "map50_95_mean_across_silos": mean_score(scores),
                    "per_silo": scores,
                },
            }
        )
        del model
    return {
        "schema": "shield.validation-comparison/v1",
        "scope": "validation-only",
        "data_source": kind,
        "data_identity": {
            key: run.result["inputs"][key]
            for key in ("subset_complete_sha256", "data_files_sha256", "assignments_sha256")
        },
        "device": str(device),
        "scorer": scorer_info(cfg.eval),
        "runs": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            parser.error("Choose a new --out path")
        report = compare_validation(
            args.work,
            args.run_id,
            args.data,
            approval=args.approval,
            device_name=args.device,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            stream.write(pretty_json_bytes(report))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(args.out)


if __name__ == "__main__":
    main()

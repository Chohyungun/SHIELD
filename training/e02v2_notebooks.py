"""Build fixed E02 v2 notebooks tied to an approved code snapshot."""

from __future__ import annotations

import argparse
import ast
import json
import re
from itertools import chain
from pathlib import Path
from pprint import pformat

from training.e02v2_benchmark import CANDIDATES, GPU_TYPES, approved_candidates
from training.e02v2_rounds import ARMS
from training.hashing import sha256_bytes


def build_notebooks(
    template, out, parameters, *, seed=0, include_pilots=True, gpu_type="A100", pilot_approval=None
):
    if seed not in (0, 1, 2):
        raise ValueError("Integrated run seed must be 0, 1 or 2")
    if gpu_type not in GPU_TYPES:
        raise ValueError("Unsupported notebook GPU type")
    for field, length in (("code_commit", 40), ("code_sha256", 64)):
        if not re.fullmatch(rf"[0-9a-f]{{{length}}}", parameters[field]):
            raise ValueError(f"Invalid notebook pin: {field}")
    for field in ("pilot_approval_sha256", "train_approval_sha256"):
        if field in parameters and not re.fullmatch(r"[0-9a-f]{64}", parameters[field]):
            raise ValueError(f"Invalid notebook pin: {field}")
    candidates = CANDIDATES
    if include_pilots and pilot_approval is not None:
        blob = pilot_approval.read_bytes()
        if sha256_bytes(blob) != parameters.get("pilot_approval_sha256"):
            raise PermissionError("Pilot approval differs from the notebook checksum")
        plan = json.loads(blob)
        if (plan.get("phase"), plan.get("code_commit")) != ("pilot", parameters["code_commit"]):
            raise PermissionError("Pilot approval names a different phase or code commit")
        candidates = approved_candidates(plan)
    source = json.loads(template.read_bytes())
    source["metadata"]["colab"]["gpuType"] = gpu_type
    training = (
        (f"train_{arm.replace('-', '_')}_seed{seed}", "train", arm, seed, None) for arm in ARMS
    )
    pilots = ((f"pilot_{candidate}", "pilot", "pooled", 0, candidate) for candidate in candidates)

    out.mkdir(parents=True, exist_ok=False)
    generated = []
    for name, phase, arm, run_seed, candidate in chain(pilots if include_pilots else (), training):
        doc = {**source, "cells": list(source["cells"])}
        fixed = {
            key: value
            for key, value in parameters.items()
            if key not in ("pilot_approval_sha256", "train_approval_sha256")
        } | {"phase": phase, "arm": arm, "seed": run_seed, "candidate": candidate}
        if f"{phase}_approval_sha256" in parameters:
            fixed["approval_sha256"] = parameters[f"{phase}_approval_sha256"]
        line = "PARAMETERS = " + pformat(fixed, sort_dicts=False, width=110) + "\n"
        doc["cells"][1] = {**source["cells"][1], "source": line.splitlines(keepends=True)}
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                if code.startswith("!pip install "):
                    code = f"get_ipython().system({code[1:].strip()!r})"
                ast.parse(code)
        path = out / f"E02v2_{name}.ipynb"
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
        generated.append(path)
    return generated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("template", "out", "parameters"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--skip-pilots", action="store_true")
    p.add_argument("--pilot-approval", type=Path)
    p.add_argument("--gpu-type", choices=GPU_TYPES, default="A100")
    a = p.parse_args()
    build_notebooks(
        a.template,
        a.out,
        json.loads(a.parameters.read_bytes()),
        seed=a.seed,
        include_pilots=not a.skip_pilots,
        gpu_type=a.gpu_type,
        pilot_approval=a.pilot_approval,
    )


if __name__ == "__main__":
    main()

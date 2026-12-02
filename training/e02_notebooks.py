"""Generate the seven fixed E02 Run All notebooks from the checked-in template."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from pprint import pformat

JOBS = (
    ("prep_pilot", "prep_pilot", "pooled", 0),
    *(
        (f"parallel_{arm}_seed{seed}", "parallel", arm, seed)
        for arm in ("pooled", "fedavg")
        for seed in range(3)
    ),
)


def build_notebooks(template, out, defaults):
    source = json.loads(template.read_bytes())
    assert source["metadata"]["accelerator"] == "GPU"
    assert source["metadata"]["colab"]["gpuType"] == "A100"
    out.mkdir(parents=True, exist_ok=False)
    generated = []
    for name, phase, arm, seed in JOBS:
        doc = {**source, "cells": list(source["cells"])}
        parameters = {**defaults, "phase": phase, "arm": arm, "seed": seed}
        cell = "PARAMETERS = " + pformat(parameters, sort_dicts=False, width=110) + "\n"
        doc["cells"][1] = {**source["cells"][1], "source": cell.splitlines(keepends=True)}
        for number, item in enumerate(doc["cells"], 1):
            if item["cell_type"] == "code":
                code = "".join(item["source"])
                if code.startswith("!pip install ") and len(code.splitlines()) == 1:
                    # Colab translates this IPython system escape before parsing Python.
                    code = f"get_ipython().system({code[1:].strip()!r})"
                ast.parse(code, filename=f"{name}:cell_{number}")
        target = out / f"E02_{name}.ipynb"
        with target.open("x", encoding="utf-8") as file:
            file.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
        generated.append(target)
    return generated


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--template", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--parameters", type=Path, required=True)
    inputs = args.parse_args()
    build_notebooks(inputs.template, inputs.out, json.loads(inputs.parameters.read_bytes()))


if __name__ == "__main__":
    main()

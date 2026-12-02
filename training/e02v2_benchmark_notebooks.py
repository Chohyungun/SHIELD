"""Build fixed H100, A100 and L4 benchmark notebooks from the shared template."""

from __future__ import annotations

import json
import re
from pprint import pformat

import yaml

from training.e02v2_benchmark import GPU_TYPES, PRECISIONS, approved_candidates


def build_benchmark_notebooks(template, out, parameters, *, precision, approval=None):
    if precision not in PRECISIONS:
        raise ValueError("Unknown benchmark notebook precision")
    for key, length in (("code_commit", 40), ("code_sha256", 64)):
        if not re.fullmatch(rf"[0-9a-f]{{{length}}}", parameters[key]):
            raise ValueError(f"Invalid notebook pin: {key}")
    candidates = approved_candidates(yaml.safe_load(approval.read_bytes()) if approval else {})

    source = json.loads(template.read_bytes())
    if source["metadata"]["colab"]["gpuType"] != "A100":
        raise ValueError("The shared benchmark template must target A100")
    out.mkdir(parents=True, exist_ok=False)
    notebooks = []
    for gpu in GPU_TYPES:
        suffix = "" if gpu == "A100" else f"_{gpu}"
        if precision == "amp_bf16":
            suffix += "_AMP_BF16"
        metadata = {**source["metadata"], "colab": {**source["metadata"]["colab"], "gpuType": gpu}}
        for candidate in candidates:
            cells = list(source["cells"])
            cells[0] = {
                **cells[0],
                "source": [line.replace("A100", gpu) for line in cells[0]["source"]],
            }
            if precision == "amp_bf16":
                cells[0]["source"].insert(1, "BF16 혼합 정밀도로 학습 속도를 측정합니다.\n")
            fixed = {**parameters, "candidate": candidate, "precision": precision}
            code = f"PARAMETERS = {pformat(fixed, sort_dicts=False)}\n"
            cells[1] = {**cells[1], "source": code.splitlines(keepends=True)}
            path = out / f"E02v2_benchmark_{candidate}{suffix}.ipynb"
            with path.open("x", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {**source, "cells": cells, "metadata": metadata},
                        ensure_ascii=False,
                        indent=1,
                    )
                    + "\n"
                )
            notebooks.append(path)
    return notebooks

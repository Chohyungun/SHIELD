"""Make a shared adapter-compatible Q4 base and export PEFT adapters with pinned llama.cpp."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

from llm.approval import GateError, file_sha256, write_new_json
from llm.quantize import conversion_commands


def file_record(path: Path) -> dict:
    return {"sha256": file_sha256(path), "bytes": path.stat().st_size}


def run_conversion(argv: list[str], output: Path, deadline: float) -> None:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise GateError("Ablation conversion exceeded the run budget")
    with output.open("xb") as stream:
        subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=min(1800, remaining))


def export_adapter(python: str, runtime: Path, adapter: Path, config: Path, output: Path,
                   deadline: float) -> None:
    if output.exists():
        raise FileExistsError(output)
    run_conversion([python, "-m", "llm.report6_ablation_gguf", "adapter", str(runtime), "--base", str(config),
                    "--outfile", str(output), "--outtype", "f16", str(adapter)],
                   output.with_suffix(".log"), deadline)


def check_targets(python: str, runtime: Path, base: Path, adapter: Path,
                  log: Path, deadline: float, *, targets: int = 186) -> None:
    run_conversion([python, "-m", "llm.report6_ablation_gguf", "check",
                    str(runtime), str(base), str(adapter), "--targets", str(targets)], log, deadline)


def prepare_base(cfg: dict, snapshot: Path, deadline: float, *, work_root: Path | None = None) -> Path:
    storage = Path(cfg["separate_base_cache"])
    if not storage.resolve().is_relative_to(work_root or Path("/content")):
        raise GateError("The separate base cache must be in the local work root")
    base = storage / "model-Q4_K_M.gguf"
    if storage.exists():
        receipt = json.loads((storage / "BASE.json").read_bytes())
        if (base.is_symlink() or receipt != {"file": file_record(base), "snapshot": cfg["snapshot"],
                                            "layout": "separate_qwen35_projections_v1"}):
            raise GateError("Cached separate Q4 base fingerprint mismatch")
        return base
    runtime, quantizer = Path(cfg["runtime_source"]), Path(cfg["quantizer"])
    with tempfile.TemporaryDirectory(prefix="q4-base-", dir=storage.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir()
        first, second = conversion_commands(runtime, snapshot, stage, quantizer)
        first = [cfg["converter_python"], "-m", "llm.report6_ablation_gguf", "unfused",
                 str(runtime), *first[2:], "--no-mtp"]
        run_conversion(first, stage / "stage-0.log", deadline)
        run_conversion(second, stage / "stage-1.log", deadline)
        f16 = stage / "model-F16.gguf"
        f16.unlink()
        write_new_json(stage / "BASE.json", {"file": file_record(stage / base.name), "snapshot": cfg["snapshot"],
                                              "layout": "separate_qwen35_projections_v1"})
        stage.rename(storage)
    return base


def export_separate_assets(cfg: dict, out: Path, snapshot: Path, deadline: float, *,
                           work_root: Path | None = None) -> dict:
    base = prepare_base(cfg, snapshot, deadline, work_root=work_root)
    runtime = Path(cfg["runtime_source"])
    python = cfg["converter_python"]
    separate = out / "separate"
    separate.mkdir()
    adapter = separate / "adapter-f16.gguf"
    export_adapter(python, runtime, out / "adapter", snapshot, adapter, deadline)
    check_targets(python, runtime, base, adapter, separate / "targets.log", deadline)
    target = separate / base.name
    os.link(base, target)
    write_new_json(separate / "BASE_LAYOUT.json", {"layout": "separate_qwen35_projections_v1",
                                                    "alpha": 32, "adapter_scale": 1.0,
                                                    "lora_targets": 186})
    return {str(path.relative_to(out)): file_record(path) for path in (adapter, target)}


def verify_targets(runtime: Path, base: Path, adapter: Path, targets: int) -> None:
    sys.path.insert(0, str(runtime / "gguf-py"))
    from gguf import GGUFReader

    from llm.qwen35_text import check_gguf_tokens

    check_gguf_tokens(base)

    def read(path):
        archive = GGUFReader(path)
        return archive.fields, {tensor.name: tuple(int(x) for x in tensor.shape) for tensor in archive.tensors}

    _, tensors = read(base)
    fields, weights = read(adapter)
    names = {name.removesuffix(".lora_a") for name in weights if name.endswith(".lora_a")}
    if (len(names) != targets or len(weights) != targets * 2 or names - tensors.keys()
            or {name + suffix for name in names for suffix in (".lora_a", ".lora_b")} != weights.keys()
            or fields["adapter.lora.alpha"].contents() != 32):
        raise GateError("GGUF adapter/base inventory or alpha mismatch")
    for name in sorted(names):
        a, b, master = weights[name + ".lora_a"], weights[name + ".lora_b"], tensors[name]
        if len(a) != 2 or len(b) != 2 or (a[1], b[0]) != (16, 16) or (a[0], b[1]) != master:
            raise GateError(f"Adapter/base shape or rank mismatch for {name}")
    print(f"L1G_ADAPTER_TARGETS {targets}", flush=True)


def convert(runtime: Path, argv: list[str], *, adapter: bool) -> None:
    sys.path.insert(0, str(runtime / "gguf-py"))
    sys.path.insert(0, str(runtime))
    from conversion.qwen import Qwen3_5TextModel

    if adapter:
        # The upstream adapter CLI has no --no-mtp switch. The approved snapshot is text-only.
        Qwen3_5TextModel.no_mtp = True
        script = runtime / "convert_lora_to_gguf.py"
    else:
        if len(Qwen3_5TextModel._SHARED_INPUT_MERGES) != 2:
            raise GateError("Qwen3.5 converter layout differs from the pinned revision")
        Qwen3_5TextModel._SHARED_INPUT_MERGES = ()
        script = runtime / "convert_hf_to_gguf.py"
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name="__main__")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("unfused", "adapter"):
        raw = commands.add_parser(name)
        raw.add_argument("runtime", type=Path)
        raw.add_argument("converter_args", nargs=argparse.REMAINDER)
    check = commands.add_parser("check")
    for name in ("runtime", "base", "adapter"):
        check.add_argument(name, type=Path)
    check.add_argument("--targets", type=int, default=186)
    args = parser.parse_args()
    if args.command != "check":
        convert(args.runtime, args.converter_args, adapter=args.command == "adapter")
    else:
        verify_targets(args.runtime, args.base, args.adapter, args.targets)


if __name__ == "__main__":
    main()

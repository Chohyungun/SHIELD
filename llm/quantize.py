"""Colab의 자체 SFT 병합 결과만 FP16 GGUF→Q4_K_M으로 변환한다."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from llm.android.build import checked_runtime
from llm.approval import GateError, file_sha256, require_colab_root, write_new_json


def verify_merged(smoke: Path, digest: str) -> tuple[dict, Path]:
    if file_sha256(smoke) != digest:
        raise GateError("SFT smoke 기록 해시 불일치")
    doc = json.loads(smoke.read_text())
    if (doc.get("schema_version") != "nova508.llm.synthetic-smoke.v1"
            or doc.get("optimizer_steps") != 2 or doc.get("selected") is not False):
        raise GateError("자체 기술 smoke 병합 기록이 아님")
    root = smoke.parent / "merged"
    if root.is_symlink():
        raise GateError("병합 폴더의 심볼릭 링크는 허용하지 않음")
    expected = doc.get("merged_files", {})
    actual = {p.name for p in root.iterdir() if p.is_file()}
    if not expected or actual != set(expected):
        raise GateError("병합 파일 목록 불일치")
    for name, sha in expected.items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise GateError("병합 파일의 경로 오류")
        if file_sha256(path) != sha:
            raise GateError("병합 파일 내용 변경")
    return doc, root


def conversion_commands(source: Path, merged: Path, out: Path, quantizer: Path) -> list[list[str]]:
    return [
        [sys.executable, str(source / "convert_hf_to_gguf.py"), str(merged),
         "--outfile", str(out / "model-F16.gguf"), "--outtype", "f16"],
        [str(quantizer), str(out / "model-F16.gguf"), str(out / "model-Q4_K_M.gguf"),
         "Q4_K_M"],
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="자체 병합 결과의 Colab 전용 GGUF 변환")
    for name in ("smoke", "runtime-approval", "source", "quantizer", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--smoke-sha256", required=True)
    ap.add_argument("--runtime-sha256", required=True)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    smoke, merged = verify_merged(args.smoke, args.smoke_sha256)
    runtime = checked_runtime(args.runtime_approval, args.runtime_sha256, args.source)
    commands = conversion_commands(args.source.resolve(), merged.resolve(), args.out.resolve(),
                                   args.quantizer.resolve())
    if not args.execute:
        print(json.dumps({"status": "plan_only", "commands": commands}, indent=2))
        return
    require_colab_root(args.smoke)
    out = require_colab_root(args.out)
    if not args.quantizer.is_file() or not os.access(args.quantizer, os.X_OK):
        raise GateError("같은 runtime 소스로 빌드한 llama-quantize가 필요함")
    out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1"}
    for i, command in enumerate(commands):
        with (out / f"stage-{i}.log").open("xb") as log:
            subprocess.run(command, check=True, timeout=900, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    files = {}
    for name in ("model-F16.gguf", "model-Q4_K_M.gguf"):
        path = out / name
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise GateError("GGUF 산출물 형식 오류")
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    write_new_json(out / "QUANTIZATION.json", {
        "schema_version": "nova508.llm.quantization.v1", "model_id": smoke["model_id"],
        "source_smoke_sha256": args.smoke_sha256, "runtime_revision": runtime["revision"],
        "quantizer_sha256": file_sha256(args.quantizer), "files": files,
        "quantization": "Q4_K_M", "vision_projector": "not_exported",
        "quality": "not_measured", "android": "not_run", "selected": False,
    })


if __name__ == "__main__":
    main()

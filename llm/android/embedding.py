"""승인된 Q4와 같은 합성 EOS 프롬프트를 Android CPU에서 비교한다."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from llm.android.run import check_transfer
from llm.android.session import emulator, native, push_checked, temporary_directory
from llm.approval import GateError, file_sha256, load_approval, write_new_json
from llm.embedding_probe import compare_vectors
from llm.runtime_io import embedding_arguments, embedding_array


def verify_inputs(model: Path, reference: Path, q4: Path, receipt: Path, build: Path,
                  binary: Path, approval: dict, hashes: dict) -> tuple[dict, dict]:
    for name, path in (("reference", reference), ("q4", q4), ("build", build)):
        if path.is_symlink() or file_sha256(path) != hashes[name]:
            raise GateError("Android 임베딩 provenance 해시 불일치: " + name)
    ref, quant, runtime = [json.loads(path.read_text()) for path in (reference, q4, build)]
    received = json.loads(receipt.read_text())
    if (approval.get("purpose") != "embedding"
            or ref.get("schema_version") != "nova508.llm.embedding-reference.v1"
            or ref.get("model_id") != approval["model_id"] or ref.get("revision") != approval["revision"]
            or ref.get("approval_sha256") != hashes["approval"]
            or ref.get("receipt_sha256") != file_sha256(receipt)
            or received.get("model_id") != ref["model_id"]
            or received.get("revision") != ref["revision"]
            or received.get("approval_sha256") != ref["approval_sha256"]
            or quant.get("reference_sha256") != hashes["reference"]
            or quant.get("model_sha256") != file_sha256(model)
            or runtime.get("runtime_revision") != hashes["runtime_revision"]
            or runtime.get("abi") != "arm64-v8a"
            or runtime.get("binaries", {}).get("llama-embedding") != file_sha256(binary)):
        raise GateError("Android 임베딩 모델/기준/승인/runtime 연결 불일치")
    if (ref.get("pooling") != "last_non_padding_token" or ref.get("normalize") != "L2"
            or len(ref.get("prompts_with_eos", [])) != 3):
        raise GateError("Android 임베딩 입력/pooling/정규화 불일치")
    compare_vectors(ref["vectors"], ref["vectors"])
    compare_vectors(quant["vectors"], quant["vectors"])
    return ref, quant


def main() -> None:
    ap = argparse.ArgumentParser(description="Android 임베딩 합성 smoke")
    for name in ("adb", "binary", "model", "reference", "q4", "receipt", "build", "approval", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    for name in ("reference", "q4", "build", "approval"):
        ap.add_argument("--" + name + "-sha256", required=True)
    ap.add_argument("--runtime-revision", required=True)
    ap.add_argument("--serial", required=True)
    args = ap.parse_args()
    check_transfer(args.model, Path.home() / "nova508_data/llm_artifacts")
    approval = load_approval(args.approval, args.approval_sha256)
    hashes = {name: getattr(args, name + "_sha256") for name in ("reference", "q4", "build", "approval")}
    hashes["runtime_revision"] = args.runtime_revision
    ref, quant = verify_inputs(args.model, args.reference, args.q4, args.receipt, args.build,
                               args.binary, approval, hashes)
    adb = emulator(args.adb, args.serial)
    args.out.mkdir(parents=True, exist_ok=False)
    vectors = []
    with temporary_directory(adb) as remote:
        push_checked(adb, args.binary, remote + "/llama-embedding")
        push_checked(adb, args.model, remote + "/model-Q4_K_M.gguf")
        subprocess.run([*adb, "shell", "chmod", "700", remote + "/llama-embedding"],
                       check=True, timeout=15)
        for i, text in enumerate(ref["prompts_with_eos"]):
            prompt = args.out / f"embedding-{i}.prompt.txt"
            with prompt.open("x") as stream:
                stream.write(text)
            remote_prompt = remote + "/" + prompt.name
            push_checked(adb, prompt, remote_prompt)
            argv = embedding_arguments(remote + "/llama-embedding", remote + "/model-Q4_K_M.gguf",
                                       remote_prompt, gpu_layers=0)
            argv.extend(["--flash-attn", "off"])
            stdout, _ = native(adb, argv, args.out / "logs", f"embedding-{i}")
            vectors.append(embedding_array(stdout))
    native_comparison = compare_vectors(quant["vectors"], vectors)
    reference_comparison = compare_vectors(ref["vectors"], vectors)
    write_new_json(args.out / "ANDROID_EMBEDDING.json", {
        "schema_version": "nova508.llm.android-embedding-smoke.v1",
        "scope": "emulator_synthetic_not_phone_or_retrieval_quality", "serial": args.serial,
        "model_id": approval["model_id"], "model_sha256": file_sha256(args.model),
        "binary_sha256": file_sha256(args.binary), "provenance_sha256": hashes,
        "colab_q4_comparison": native_comparison, "hf_reference_comparison": reference_comparison,
        "vectors": vectors, "pooling": "last", "normalize": "L2",
        "maximum_component_delta_from_colab_q4": max(abs(a - b) for left, right in
            zip(quant["vectors"], vectors, strict=True) for a, b in zip(left, right, strict=True)),
        "remote_temporary_files_removed": True, "selected": False, "formal_sft": False,
    })


if __name__ == "__main__":
    main()

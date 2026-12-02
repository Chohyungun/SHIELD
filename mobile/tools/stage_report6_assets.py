"""Stage approved Report6 assets and the Android arm64 runtime for a private demo APK."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

FILES = {
    "generation": "model-Q4_K_M.gguf", "embedding": "embedding-Q4_K_M.gguf",
    "entries": "entries.json", "vectors": "vectors.f32", "prompt": "PROMPT.json",
    "model_license": "QWEN-LICENSE.txt", "embedding_license": "EMBEDDING-LICENSE.txt",
    "runtime_license": "LLAMACPP-LICENSE.txt",
}
REHEARSAL_GENERATION = {role: FILES[role] for role in ("generation", "prompt", "model_license", "runtime_license")}
PROFILE = Path(__file__).resolve().parents[1] / "app/src/demo/assets/report6-profile.json"
CORPUS_RELEASE = PROFILE.with_name("report6-corpus-release.json")


def copy_checked(source: Path, dest: Path, expected: str, size: int | None = None) -> None:
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Missing or linked input: {source.name}")
    with source.open("rb") as inp, dest.open("xb") as out:
        digest = hashlib.sha256()
        while chunk := inp.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected or (size is not None and dest.stat().st_size != size):
        raise ValueError(f"SHA-256 mismatch: {source.name}")


def stage_corpus(source: Path, target: Path, release: dict) -> None:
    if source.is_symlink() or (source / "index").is_symlink():
        raise ValueError("Linked corpus directories")
    for name, record in release["files"].items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        copy_checked(source / name, path, record["sha256"], record["bytes"])
    extraction = json.loads((target / "MANIFEST.json").read_bytes())
    index = json.loads((target / "index/MANIFEST.json").read_bytes())
    expected = release["files"]
    if (extraction["files"] != {name: expected[name] for name in ("DOCUMENTS.json", "chunks.jsonl")}
            or index["files"] != {"vectors.f16le": expected["index/vectors.f16le"]}
            or index["extraction_manifest_sha256"] != expected["MANIFEST.json"]["sha256"]
            or index["chunks_sha256"] != expected["chunks.jsonl"]["sha256"]):
        raise ValueError("Corpus manifest linkage mismatch")


def check_elf(path: Path, *, executable: bool) -> None:
    with path.open("rb") as f:
        header = f.read(64)
        if (len(header) != 64 or header[:6] != b"\x7fELF\x02\x01"
                or int.from_bytes(header[16:18], "little") != 3
                or int.from_bytes(header[18:20], "little") != 183):
            raise ValueError(f"Expected arm64 ELF shared object or PIE: {path.name}")
        offset = int.from_bytes(header[32:40], "little")
        size = int.from_bytes(header[54:56], "little")
        count = int.from_bytes(header[56:58], "little")
        if size != 56 or not 0 < count <= 1024:
            raise ValueError("Invalid ELF program headers")
        f.seek(offset)
        entries = [f.read(size) for _ in range(count)]
        if any(len(row) != size for row in entries):
            raise ValueError("Incomplete ELF program headers")
        interp = [row for row in entries if int.from_bytes(row[:4], "little") == 3]
        if bool(interp) != executable or len(interp) > 1:
            raise ValueError(f"Wrong ELF role: {path.name}")
        if interp:
            f.seek(int.from_bytes(interp[0][8:16], "little"))
            if f.read(21) != b"/system/bin/linker64\0":
                raise ValueError("Expected Android arm64 linker")


def stage(args: argparse.Namespace) -> str:
    out = args.out.resolve()
    allowed = (Path.home() / "nova508_data").resolve()
    if not out.is_relative_to(allowed) or out == allowed or out.exists():
        raise ValueError("Use a new directory below ~/nova508_data")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report6-", dir=out.parent) as temp:
        pack = Path(temp) / "pack"
        data = pack / "assets" / "report6"
        libs = pack / "jniLibs" / "arm64-v8a"
        data.mkdir(parents=True)
        libs.mkdir(parents=True)
        rehearsal_sources = [args.rehearsal_manifest, args.model_license, args.runtime_license]
        generation_only = all(rehearsal_sources)
        if (any(rehearsal_sources) and not generation_only) or (generation_only and args.mode != "internal_rehearsal"):
            raise ValueError("Use all three generation-only inputs with internal_rehearsal")
        corpus_inputs = (args.corpus_embedding, args.corpus_embedding_license)
        if any(corpus_inputs) and (not all(corpus_inputs) or not args.corpus or not generation_only):
            raise ValueError("Separate embedding inputs require a generation-only rehearsal with corpus")
        if args.corpus and generation_only and not all(corpus_inputs):
            raise ValueError("Corpus requires the approved embedding GGUF and license")
        copy_checked(args.rehearsal_manifest or args.assets / "MANIFEST.json", data / "MANIFEST.json", args.manifest_sha256)
        manifest = json.loads((data / "MANIFEST.json").read_bytes())
        profile = json.loads(PROFILE.read_text())
        generation = manifest["generation"]
        run = generation.get("sft_run_id")
        if (manifest["schema"] != "nova508.llm.report6-assets.v1"
                or any(manifest[k] != profile[k] for k in ("contract_sha256", "runtime_revision", "generation_revision"))
                or generation["model_id"] != profile["model_id"] or manifest["mode"] != args.mode
                or not isinstance(run, str) or not run.strip()
                or run.startswith("rehearsal-") != (args.mode == "internal_rehearsal")
                or generation["gguf_sha256"] != manifest["asset_files"]["generation"]
                or set(manifest["asset_files"]) != set(REHEARSAL_GENERATION if generation_only else FILES)):
            raise ValueError("Report 6 asset manifest mismatch: check the app profile, requested mode, model digest, and required asset roles")
        extra_pins = {}
        if args.corpus:
            release_bytes = CORPUS_RELEASE.read_bytes()
            release = json.loads(release_bytes)
            extra_pins["corpus_release_sha256"] = hashlib.sha256(release_bytes).hexdigest()
            stage_corpus(args.corpus, data / "corpus", release)
            if generation_only:
                copy_checked(args.corpus_embedding, data / FILES["embedding"], release["embedding_sha256"])
                copy_checked(args.corpus_embedding_license, data / FILES["embedding_license"], release["embedding_license_sha256"])
            elif manifest["asset_files"]["embedding"] != release["embedding_sha256"]:
                raise ValueError("Report6 pack embedding differs from the corpus embedding")
        overrides = {"model_license": args.model_license, "runtime_license": args.runtime_license}
        for role, name in (REHEARSAL_GENERATION if generation_only else FILES).items():
            source = overrides.get(role) or args.assets / name
            copy_checked(source, data / name, manifest["asset_files"][role])
        for path, name, sha, executable in [
            (args.cli, "libnova508_report6_cli.so", args.cli_sha256, True),
            (args.native, "libnova508_report6.so", args.native_sha256, False),
        ]:
            staged = libs / name
            copy_checked(path, staged, sha)
            check_elf(staged, executable=executable)
        pins = {key: getattr(args, key) for key in ("manifest_sha256", "native_sha256", "cli_sha256")}
        pins.update(extra_pins)
        pins["mode"] = args.mode
        receipt = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
        (data.parent / "report6-pins.json").write_bytes(receipt)
        # Reserve the final name before publishing. Do not replace any existing directory.
        out.mkdir()
        try:
            os.replace(pack, out)
        except OSError:
            out.rmdir()
            raise
        return hashlib.sha256(receipt).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("production", "internal_rehearsal"), default="production")
    for name in ("assets", "cli", "native", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("rehearsal-manifest", "model-license", "runtime-license", "corpus", "corpus-embedding", "corpus-embedding-license"):
        parser.add_argument("--" + name, type=Path)
    for name in ("manifest-sha256", "cli-sha256", "native-sha256"):
        parser.add_argument("--" + name, required=True)
    print(stage(parser.parse_args()))

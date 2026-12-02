"""Build the private Report 6 source index from the pinned Drive PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from llm.approval import GateError, file_sha256
from llm.report6 import DIMENSION, EMBEDDING_MODEL_ID, EMBEDDING_REVISION, RUNTIME_REVISION, _norm
from llm.report6_phone import EMBEDDING_GGUF_SHA256, VECTOR

DOCUMENTS = Path(__file__).resolve().parents[1] / "configs/llm/report6_corpus_documents.json"
CHUNK_BYTES = 480
OVERLAP_BYTES = 80
SPARSE_CHARS = 20
FP16 = struct.Struct(f"<{DIMENSION}e")
EXPLICIT_PAGE = re.compile(r"(?:page\s+)?(\d{1,4})\s*(?:of|/)\s*\d{1,4}|page\s+(\d{1,4})", re.IGNORECASE)
PLAIN_PAGE = re.compile(r"[-–— ]*(\d{1,4})[-–— ]*")
HEADING = re.compile(r"(?:\d+(?:\.\d+){1,4}\.?\s+[^\d\W]|(?:ANNEX|APPENDIX|SECTION|CHAPTER)\b)", re.IGNORECASE)
CONTROLS = str.maketrans({i: " " for i in (*range(9), 11, *range(13, 32), 127)})


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    pdf_page: int
    printed_page: str | None
    section: str | None
    original: str
    extraction: str
    review_status: str = "unreviewed"


def normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).translate(CONTROLS).split())


def width(value: str) -> int:
    return len(value.encode("utf-8"))


def measured_run(argv: list[str], *, data: bytes | None = None, timeout: int = 90) -> bytes:
    result = subprocess.run(argv, input=data, capture_output=True, check=False, timeout=timeout)
    if result.returncode:
        raise GateError(f"{Path(argv[0]).name} failed with code {result.returncode}")
    return result.stdout


def pinned_files(root: Path, documents: Path) -> list[tuple[dict, Path]]:
    registry = json.loads(documents.read_text(encoding="utf-8"))
    if registry["schema"] != "nova508.report6-corpus-documents.v1":
        raise GateError("Unsupported corpus document ledger")
    files = {unicodedata.normalize("NFC", path.name): path for path in root.iterdir()
             if path.is_file() and path.suffix.lower() == ".pdf"}
    listed = registry["documents"]
    if len(listed) != 34 or len(files) != 34 or {row["file_name"] for row in listed} != files.keys():
        raise GateError("Drive PDF names differ from the 34 pinned documents")
    canonical = {}
    pairs = []
    for row in listed:
        path = files[row["file_name"]]
        if path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
            raise GateError(f"PDF SHA/size changed for {row['doc_id']}")
        key = row["sha256"]
        if key in canonical:
            first = canonical[key]
            if (row.get("duplicate_of") != first["file_name"] or row["doc_id"] != first["doc_id"]
                    or row["relevant"] != first["relevant"] or row["pdf_pages"] != first["pdf_pages"]):
                raise GateError("Inconsistent duplicate PDF ledger entry")
        elif row.get("duplicate_of") or any(item["doc_id"] == row["doc_id"] for item in canonical.values()):
            raise GateError("Unresolved PDF alias or duplicate document ID")
        else:
            canonical[key] = row
        pairs.append((row, path))
    return pairs


def pages_from(path: Path, count: int, *, layout: bool) -> list[str]:
    flags = ["-layout"] if layout else []
    pages = measured_run(["pdftotext", *flags, "-enc", "UTF-8", str(path), "-"]).decode("utf-8").split("\f")
    if len(pages) != count + 1 or pages[-1].strip():
        raise GateError(f"Poppler page count changed for {path.name}")
    return pages[:-1]


def blank_page(path: Path, page: int) -> bool:
    raw = measured_run(["pdftoppm", "-gray", "-singlefile", "-scale-to", "700",
                        "-f", str(page), "-l", str(page), str(path)])
    magic, size, white, pixels = raw.split(b"\n", 3)
    width, height = map(int, size.split())
    if magic != b"P5" or white != b"255" or len(pixels) != width * height:
        raise GateError("Unexpected Poppler grayscale raster format")
    return pixels.count(255) == len(pixels)


def printed_pages(pages: list[str]) -> dict[int, str]:
    explicit = {}
    candidates = {"top": {}, "bottom": {}}
    for i, page in enumerate(pages, 1):
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        edge = lines[:3] + lines[-3:]
        for cell in (cell for line in edge for cell in re.split(r"\s{2,}", line)):
            match = EXPLICIT_PAGE.fullmatch(cell)
            if match:
                explicit[i] = match[1] or match[2]
                break
        if len(lines) >= 4:
            for key, line in (("top", lines[0]), ("bottom", lines[-1])):
                match = PLAIN_PAGE.fullmatch(line)
                if match:
                    candidates[key][i] = int(match[1])
    result = dict(explicit)
    for group in candidates.values():
        for page, number in group.items():
            if group.get(page - 1) == number - 1 or group.get(page + 1) == number + 1:
                result.setdefault(page, str(number))
    return result


def paragraph_sections(page: str, section: str | None):
    for block in re.split(r"\n[ \t]*\n+", page):
        lines = [value for line in block.splitlines() if (value := normalized(line))]
        if not lines:
            continue
        heading = lines[0]
        if len(heading) <= 85 and (HEADING.match(heading) or (
                len(heading.split()) >= 2 and heading.isupper()
                and sum(c.isalpha() for c in heading) >= 8 and not heading.endswith("."))):
            section = heading
        yield section, " ".join(lines)


def paragraph_windows(paragraph: str):
    if width(paragraph) <= CHUNK_BYTES:
        yield paragraph
        return
    # Split exceptionally long single words on code point boundaries.
    words = []
    for word in paragraph.split():
        tail = word
        while width(tail) > CHUNK_BYTES:
            end = len(tail.encode("utf-8")[:CHUNK_BYTES].decode("utf-8", errors="ignore"))
            words.append(tail[:end])
            tail = tail[end:]
        words.append(tail)
    start = 0
    while start < len(words):
        size = 0
        end = start
        while end < len(words) and size + width(words[end]) + (end > start) <= CHUNK_BYTES:
            size += width(words[end]) + (end > start)
            end += 1
        yield " ".join(words[start:end])
        if end == len(words):
            break
        carry = 0
        next_start = end
        while next_start > start + 1 and carry + width(words[next_start - 1]) + (carry > 0) <= OVERLAP_BYTES:
            next_start -= 1
            carry += width(words[next_start]) + (carry > 0)
        start = next_start if carry + width(words[end]) + 1 <= CHUNK_BYTES else end


def page_windows(page: str, section: str | None):
    pending = ""
    for new_section, paragraph in paragraph_sections(page, section):
        combined = f"{pending} {paragraph}" if pending else paragraph
        if new_section == section and width(combined) <= CHUNK_BYTES:
            pending = combined
            continue
        if pending:
            yield section, pending
        section, pending = new_section, ""
        if width(paragraph) > CHUNK_BYTES:
            for window in paragraph_windows(paragraph):
                yield section, window
        else:
            pending = paragraph
    if pending:
        yield section, pending


def extract(pair: tuple[dict, Path], ocr: Path | None) -> tuple[dict, list[Chunk]]:
    row, path = pair
    row = dict(row, chunks=0, indexed_pages=0, printed_page_labels=0, ocr_pages=[], sparse_pages=[],
               blank_pages=[], ocr_error_pages=[], no_text_pages=[])
    if not row["relevant"] or row.get("duplicate_of"):
        return row, []
    count = row["pdf_pages"]
    pages = pages_from(path, count, layout=False)
    printed = printed_pages(pages_from(path, count, layout=True))
    row["printed_page_labels"] = len(printed)
    section = None
    chunks = []
    for page_no, content in enumerate(pages, 1):
        method = "poppler"
        if len(re.sub(r"\s", "", content)) < SPARSE_CHARS:
            row["sparse_pages"].append(page_no)
            if blank_page(path, page_no):
                row["blank_pages"].append(page_no)
                continue
            if ocr is not None:
                try:
                    value = measured_run([str(ocr), str(path), str(page_no)]).decode("utf-8")
                except (GateError, subprocess.TimeoutExpired):
                    row["ocr_error_pages"].append(page_no)
                else:
                    if len(normalized(value)) > len(normalized(content)):
                        content, method = value, "ocr"
                        row["ocr_pages"].append(page_no)
        if not normalized(content):
            row["no_text_pages"].append(page_no)
            continue
        row["indexed_pages"] += 1
        for ordinal, (current_section, window) in enumerate(page_windows(content, section), row.get("sequence_start", 1)):
            section = current_section
            chunk_id = f"{row['doc_id']}-p{page_no}-{ordinal:02d}"
            chunks.append(Chunk(chunk_id, row["doc_id"], page_no, printed.get(page_no), section, window, method))
    row["chunks"] = len(chunks)
    return row, chunks


def cosine(a: tuple, b: tuple) -> float:
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, dot / (_norm(a) * _norm(b))))


def embed_all(binary: Path, model: Path, chunks: list[Chunk]) -> tuple[bytes, dict]:
    if file_sha256(model) != EMBEDDING_GGUF_SHA256:
        raise GateError("Embedding GGUF SHA mismatch")
    payload = "\n".join(chunk.original for chunk in chunks).encode("utf-8") + b"\n"
    started = perf_counter()
    response = measured_run([str(binary), "embed-many", str(model), "-"], data=payload, timeout=5400)
    seconds = perf_counter() - started
    if len(response) != len(chunks) * VECTOR.size:
        raise GateError("Embedding row count mismatch")
    packed = bytearray()
    min_fp16 = 1.0
    probe_rows = {0, len(chunks) // 2, len(chunks) - 1}
    parity = []
    for i, vector in enumerate(VECTOR.iter_unpack(response)):
        _norm(vector)
        short = FP16.pack(*vector)
        packed.extend(short)
        if i in probe_rows:
            single = measured_run([str(binary), "embed", str(model), "-"], data=chunks[i].original.encode("utf-8"))
            parity.append({"row": i, "f32_cosine": cosine(vector, VECTOR.unpack(single)),
                           "exact_bytes": VECTOR.pack(*vector) == single})
            min_fp16 = min(min_fp16, cosine(vector, FP16.unpack(short)))
    if min(row["f32_cosine"] for row in parity) < 0.9999:
        raise GateError("Batch/query embedding parity below 0.9999")
    return bytes(packed), {"seconds": round(seconds, 3), "native_binary_sha256": file_sha256(binary),
                           "probe_parity_host": parity, "probe_fp16_min_cosine": min_fp16,
                           "vectors_sha256": hashlib.sha256(packed).hexdigest()}


def json_bytes(value: dict, *, indent: int | None = None) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n").encode("utf-8")


@contextmanager
def staged_directory(destination: Path):
    # Keep staging on the destination filesystem and restrict it to the operator.
    lock = destination.with_suffix(".lock")
    with lock.open("xb"):
        pass
    try:
        if destination.exists():
            raise GateError("Private corpus release already exists")
        with tempfile.TemporaryDirectory(prefix=".report6-corpus-", dir=destination.parent) as tmp:
            stage = Path(tmp) / destination.name
            stage.mkdir(mode=0o700)
            yield stage
            stage.rename(destination)
    finally:
        lock.unlink()


def write_manifest(stage: Path, manifest: dict) -> None:
    files = {path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size}
             for path in sorted(stage.iterdir())}
    (stage / "MANIFEST.json").write_bytes(json_bytes(dict(manifest, files=files), indent=2))


def publish(destination: Path, documents: list[dict], chunks: list[Chunk],
            vectors: bytes | None, manifest: dict):
    with staged_directory(destination) as stage:
        (stage / "DOCUMENTS.json").write_bytes(json_bytes({"documents": documents}, indent=2))
        with (stage / "chunks.jsonl").open("xb") as stream:
            for chunk in chunks:
                stream.write(json_bytes(asdict(chunk)))
        if vectors is not None:
            (stage / "vectors.f16le").write_bytes(vectors)
        write_manifest(stage, manifest)


def check_runtime(binary: Path) -> None:
    reply = measured_run([str(binary), "runtime"]).decode("ascii").strip()
    if reply != RUNTIME_REVISION:
        raise GateError("Native CLI does not report the pinned phone runtime revision")


def index_existing(root: Path, binary: Path, model: Path):
    binary, model = binary.resolve(strict=True), model.resolve(strict=True)
    check_runtime(binary)
    manifest_path = root / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest["schema"] != "nova508.report6-corpus-extraction.v1"
            or manifest["embedding_gguf_sha256"] != EMBEDDING_GGUF_SHA256
            or set(manifest["files"]) != {"DOCUMENTS.json", "chunks.jsonl"}
            or (root / "index").exists()):
        raise GateError("Fresh verified L1e extraction required")
    for name, record in manifest["files"].items():
        path = root / name
        if path.is_symlink() or path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise GateError(f"Extraction file size or SHA changed: {name}")
    with (root / "chunks.jsonl").open(encoding="utf-8") as stream:
        chunks = [Chunk(**json.loads(line)) for line in stream]
    if (len(chunks) != manifest["rows"] or len({chunk.chunk_id for chunk in chunks}) != len(chunks)
            or any(chunk.original != normalized(chunk.original) or not 1 <= width(chunk.original) <= CHUNK_BYTES
                   or chunk.review_status != "unreviewed" for chunk in chunks)):
        raise GateError("Extraction rows or UTF-8 chunk limits changed")
    vectors, metrics = embed_all(binary, model, chunks)
    with staged_directory(root / "index") as stage:
        (stage / "vectors.f16le").write_bytes(vectors)
        write_manifest(stage, dict(manifest, schema="nova508.report6-corpus-index.v1",
                                   embedding_run=metrics, runtime_revision=RUNTIME_REVISION,
                                   extraction_manifest_sha256=file_sha256(manifest_path),
                                   chunks_sha256=manifest["files"]["chunks.jsonl"]["sha256"]))
    print(json_bytes(metrics, indent=2).decode("utf-8"), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_root", type=Path, nargs="?")
    parser.add_argument("--documents", type=Path, default=DOCUMENTS, help="별도로 준비한 문헌 입력 목록")
    parser.add_argument("--ocr", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, help="로컬 작업 폴더")
    parser.add_argument("--index-existing", type=Path, help="완료한 로컬 조각 원장에서 벡터 생성")
    args = parser.parse_args()
    output_setting = os.environ.get("NOVA508_CORPUS_OUTPUT")
    operator_root = Path(output_setting).expanduser().absolute() if output_setting else None
    if (args.output or args.index_existing) and operator_root is None:
        parser.error("Writing or indexing requires NOVA508_CORPUS_OUTPUT")
    if args.index_existing:
        root = args.index_existing.expanduser().absolute()
        if (root != operator_root or root.resolve(strict=True) != root or args.pdf_root or args.output
                or args.ocr or not args.native or not args.model):
            parser.error("Index the existing operator directory with --native and --model")
        index_existing(root, args.native, args.model)
        return
    if args.pdf_root is None:
        parser.error("Provide the pinned Drive PDF directory")
    if not args.documents.is_file():
        parser.error("Provide the authorized document inventory with --documents")
    if bool(args.native) != bool(args.model) or (args.output and not args.ocr):
        parser.error("Use --native and --model together. Writing an extraction requires --ocr.")
    root = args.pdf_root.resolve(strict=True)
    destination = args.output.expanduser().absolute() if args.output else None
    expected_project = os.environ.get("NOVA508_DRIVE_PROJECT")
    if destination and (
            unicodedata.normalize("NFC", root.name) != "문헌자료"
            or not expected_project
            or root.parent != Path(expected_project).resolve(strict=True)
            or destination != operator_root
            or destination.parent.resolve(strict=True) != destination.parent
            or destination.exists()):
        raise GateError("Use the fresh operator output directory specified by NOVA508_CORPUS_OUTPUT")
    pairs = pinned_files(root, args.documents)
    with ThreadPoolExecutor(max_workers=4) as workers:
        extracted = list(workers.map(lambda pair: extract(pair, args.ocr), pairs))
    documents = [row for row, _ in extracted]
    chunks = [chunk for _, group in extracted for chunk in group]
    if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise GateError("Empty corpus or duplicate chunk IDs")
    ocr_failures = [(doc["doc_id"], doc["ocr_error_pages"]) for doc in documents if doc["ocr_error_pages"]]
    if destination and ocr_failures:
        raise GateError(f"OCR failed without writing a release: {ocr_failures}")
    manifest = {"schema": "nova508.report6-corpus-index.v1" if args.native else
                "nova508.report6-corpus-extraction.v1", "rows": len(chunks),
                "embedding_model_id": EMBEDDING_MODEL_ID, "embedding_revision": EMBEDDING_REVISION,
                "embedding_gguf_sha256": EMBEDDING_GGUF_SHA256, "embedding_quantization": "Q4_K_M",
                "pooling": "last", "eos": 151645, "normalization": "L2", "dimension": DIMENSION,
                "vector_format": "float16-le", "expected_vector_bytes": len(chunks) * FP16.size,
                "chunk_limit_utf8_bytes": CHUNK_BYTES, "max_overlap_utf8_bytes": OVERLAP_BYTES,
                "license_scope": "operator_local_staging_private_drive_team_usb_apk"}
    vectors = None
    if args.native:
        binary = args.native.resolve(strict=True)
        check_runtime(binary)
        vectors, metrics = embed_all(binary, args.model.resolve(strict=True), chunks)
        manifest["runtime_revision"] = RUNTIME_REVISION
        manifest["embedding_run"] = metrics
    if destination:
        publish(destination, documents, chunks, vectors, manifest)
    print(json_bytes(dict(manifest, documents=documents), indent=2).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
